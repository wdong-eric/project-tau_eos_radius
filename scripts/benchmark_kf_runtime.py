"""Benchmark the canonical synthetic SpinPulsar--Discovery--KF path."""

from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterable
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, distribution, version
from pathlib import Path
from typing import Any, Literal

import jax
import jax.numpy as jnp
import numpy as np

from psrspin.config import RunConfig
from psrspin.io import atomic_destination
from psrspin.observations import SpinPulsar
from psrspin.observations.measurement_noise import (
    build_discovery_measurement_adapter,
)
from psrspin.runtime import assemble_runtime

ROOT = Path(__file__).resolve().parents[1]
WORKER_PREFIX = "__PSRSPIN_BENCHMARK_RESULT__="
ARTIFACT_TYPE = "psrspin.canonical_runtime_benchmark"
SCHEMA_VERSION = 5
BENCHMARK_TARGETS = ("preprocessing", "likelihood", "value_and_grad")

DEFAULT_N_TOAS = (512, 2048, 8192)
DEFAULT_BLOCK_SIZES = (1, 4, 16)
DEFAULT_FOURIER_COEFFICIENTS = (16, 64, 256)
DEFAULT_BASELINE = {
    "n_toas": 2048,
    "block_size": 4,
    "fourier_coefficients": 64,
}

PULSAR_NAME = "J1234+5678"
BACKEND = "A"
TAU_S = 86400.0
BASELINE_IN_TAU = 10.0
NOMINAL_UNCERTAINTY_S = 1.0e-6
REFERENCE_F0_HZ = 100.0
FREQUENCIES_MHZ = (800.0, 1400.0)


def _case(
    case_id: str,
    *,
    varied_axis: str,
    n_toas: int,
    block_size: int,
    fourier_coefficients: int,
    state_coordinates: Literal["phic_omgc_omgs", "phic_omgc_xsdlag"] = "phic_omgc_omgs",
) -> dict[str, Any]:
    values = (n_toas, block_size, fourier_coefficients)
    if any(isinstance(value, bool) or not isinstance(value, int) for value in values):
        raise TypeError("benchmark dimensions must be integers")
    if n_toas <= 0 or block_size <= 0 or n_toas % block_size:
        raise ValueError("n_toas must be positive and exactly divisible by block_size")
    if n_toas // block_size < 2:
        raise ValueError("each benchmark case requires at least two measurement blocks")
    if fourier_coefficients < 0 or fourier_coefficients % 2:
        raise ValueError("fourier_coefficients must be a nonnegative even integer")
    if fourier_coefficients >= n_toas:
        raise ValueError("fourier_coefficients must be smaller than n_toas")
    return {
        "case_id": case_id,
        "varied_axis": varied_axis,
        "n_toas": n_toas,
        "block_size": block_size,
        "n_design_coeffs": fourier_coefficients,
        "n_dm_fourier_modes": fourier_coefficients // 2,
        "tau_s": TAU_S,
        "baseline_s": BASELINE_IN_TAU * TAU_S,
        "state_coordinates": state_coordinates,
    }


def build_case_specifications(
    *,
    base_n_toas: int = DEFAULT_BASELINE["n_toas"],
    base_block_size: int = DEFAULT_BASELINE["block_size"],
    base_fourier_coefficients: int = DEFAULT_BASELINE["fourier_coefficients"],
    n_toas_values: Iterable[int] = DEFAULT_N_TOAS,
    block_size_values: Iterable[int] = DEFAULT_BLOCK_SIZES,
    fourier_coefficient_values: Iterable[int] = DEFAULT_FOURIER_COEFFICIENTS,
    include_zero_k: bool = False,
    compare_state_coordinates: bool = False,
) -> list[dict[str, Any]]:
    """Return a dimension sweep with an optional scaled-coordinate baseline.

    The coordinate comparison adds one case with the baseline dimensions and
    identical physical priors. Only its state coordinates change.
    """
    baseline = (base_n_toas, base_block_size, base_fourier_coefficients)
    raw = [("baseline", "none", baseline)]
    raw.extend(
        (
            f"n_toas_{value}",
            "n_toas",
            (value, base_block_size, base_fourier_coefficients),
        )
        for value in n_toas_values
        if value != base_n_toas
    )
    raw.extend(
        (
            f"block_size_{value}",
            "block_size",
            (base_n_toas, value, base_fourier_coefficients),
        )
        for value in block_size_values
        if value != base_block_size
    )
    coefficient_values = list(fourier_coefficient_values)
    if include_zero_k and 0 not in coefficient_values:
        coefficient_values.append(0)
    raw.extend(
        (
            f"fourier_coefficients_{value}",
            "fourier_coefficients",
            (base_n_toas, base_block_size, value),
        )
        for value in coefficient_values
        if value != base_fourier_coefficients
    )

    cases = []
    seen = set()
    for case_id, varied_axis, dimensions in raw:
        if dimensions in seen:
            continue
        seen.add(dimensions)
        cases.append(
            _case(
                case_id,
                varied_axis=varied_axis,
                n_toas=dimensions[0],
                block_size=dimensions[1],
                fourier_coefficients=dimensions[2],
            )
        )
    if compare_state_coordinates:
        cases.append(
            _case(
                "baseline_phic_omgc_xsdlag",
                varied_axis="state_coordinates",
                n_toas=base_n_toas,
                block_size=base_block_size,
                fourier_coefficients=base_fourier_coefficients,
                state_coordinates="phic_omgc_xsdlag",
            )
        )
    return cases


def _synthetic_pulsar(case: dict[str, Any]) -> SpinPulsar:
    """Build equal-size simultaneous observing epochs over exactly ten tau."""
    from discovery.pulsar import Pulsar

    n_toas = case["n_toas"]
    block_size = case["block_size"]
    n_blocks = n_toas // block_size
    block_times_s = np.linspace(0.0, case["baseline_s"], n_blocks)
    times_s = np.repeat(block_times_s, block_size)
    frequencies = np.resize(np.asarray(FREQUENCIES_MHZ), n_toas)
    phase = 2.0 * np.pi * times_s / case["baseline_s"]
    frequency_sign = np.where(frequencies == FREQUENCIES_MHZ[0], -1.0, 1.0)
    residual_s = 1.0e-6 * (
        0.7 * np.sin(phase)
        + 0.2 * np.cos(2.0 * phase)
        + 0.05 * frequency_sign
        + 0.1 * times_s / case["baseline_s"]
    )
    pulsar = Pulsar()
    pulsar.name = PULSAR_NAME
    pulsar.residuals = residual_s
    pulsar.toas = times_s
    pulsar.toaerrs = np.full(n_toas, NOMINAL_UNCERTAINTY_S)
    pulsar.freqs = frequencies
    pulsar.pos = np.array([1.0, 0.0, 0.0])
    pulsar.Mmat = np.empty((n_toas, 0))
    pulsar.fitpars = ()
    pulsar.flags = {"be": np.full(n_toas, BACKEND)}
    return SpinPulsar(
        pulsar=pulsar,
        state_time_s=times_s,
        omega_ref_rad_s=2.0 * np.pi * REFERENCE_F0_HZ,
        timing_design_units=(),
    )


def _parameter(kind: str, **values: float) -> dict[str, Any]:
    return {"kind": kind, **values}


def _runtime_config(case: dict[str, Any]) -> RunConfig:
    """Declare physical/GP coordinates and measurement prior patterns."""
    parameters = {
        "tau": _parameter("log_uniform", low=0.5 * TAU_S, high=2.0 * TAU_S),
        "delta_omgc_dot": _parameter("uniform", low=-2.0e-12, high=0.0),
        "ratio": _parameter("log_uniform", low=0.1, high=0.4),
        "Q_xitot": _parameter("log_uniform", low=1.0e-26, high=1.0e-22),
        "Q_c": _parameter("log_uniform", low=5.76e-27, high=5.76e-23),
        "delta_phic_0": _parameter("uniform", low=-0.02, high=0.04),
        "delta_omgc_0": _parameter("uniform", low=-2.0e-7, high=4.0e-7),
        "delta_lag_0": _parameter("uniform", low=-4.0e-7, high=2.0e-7),
    }
    if case["state_coordinates"] == "phic_omgc_omgs":
        parameters["lag"] = _parameter("fixed", value=0.0)
    if case["n_design_coeffs"]:
        parameters.update(
            {
                f"{PULSAR_NAME}_dmGP_gamma": _parameter("uniform", low=2.0, high=6.0),
                f"{PULSAR_NAME}_dmGP_log10_A": _parameter(
                    "uniform", low=-16.0, high=-12.0
                ),
            }
        )
    return RunConfig.model_validate(
        {
            "schema_version": 3,
            "measurement": {
                "selection_flag": "be",
                "equad_convention": "t2equad",
                "ecorr_selection": [{"kind": "all_values", "flag": "be"}],
                "parameters": {
                    "*_efac": _parameter("log_uniform", low=0.5, high=2.0),
                    "*_log10_t2equad": _parameter("uniform", low=-8.0, high=-6.0),
                    "*_log10_ecorr": _parameter("uniform", low=-8.0, high=-6.0),
                },
            },
            "physical": {
                "kind": "two_component",
                "state_coordinates": case["state_coordinates"],
                "torque_noise": {
                    "covariance": [
                        ["Q_c / (1 + ratio)**2", "0"],
                        ["0", "Q_xitot - Q_c / (1 + ratio)**2"],
                    ],
                },
            },
            "linear_components": {
                "n_dm_fourier_modes": case["n_dm_fourier_modes"],
                "n_chromatic_fourier_modes": 0,
                "n_achromatic_robustness_fourier_modes": 0,
            },
            "parameters": parameters,
            "sampler": {
                "backend": "nuts",
                "seed": 0,
                "num_warmup": 1,
                "num_samples_per_chain": 1,
                "num_chains": 1,
                "chain_method": "sequential",
                "target_accept": 0.9,
                "checkpoint_every": 1,
            },
            "output": {"directory": "unused-benchmark-output"},
        }
    )


def _prior_center(specification: Any) -> float:
    if specification.kind == "fixed":
        return float(specification.value)
    if specification.kind == "log_uniform":
        return float(np.sqrt(specification.low * specification.high))
    return 0.5 * float(specification.low + specification.high)


def _value_function(runtime: Any) -> tuple[Any, Any, dict[str, float]]:
    sampled_names = runtime.registry.sampled_names
    sampled_index = {name: index for index, name in enumerate(sampled_names)}
    point = {
        entry.name: _prior_center(entry.specification)
        for entry in runtime.registry.entries
    }
    theta = jnp.asarray([point[name] for name in sampled_names], dtype=jnp.float64)

    def value(sampled_values: Any) -> Any:
        parameters = {
            entry.name: (
                sampled_values[sampled_index[entry.name]]
                if entry.name in sampled_index
                else jnp.asarray(point[entry.name], dtype=jnp.float64)
            )
            for entry in runtime.registry.entries
        }
        return runtime.hybrid_model.log_likelihood(parameters)

    return value, theta, point


def _block(tree: Any) -> None:
    for leaf in jax.tree_util.tree_leaves(tree):
        if hasattr(leaf, "block_until_ready"):
            leaf.block_until_ready()


def _walk_jaxprs(root: Any):
    stack = [root]
    seen = set()
    while stack:
        candidate = stack.pop()
        if hasattr(candidate, "jaxpr") and hasattr(candidate.jaxpr, "eqns"):
            candidate = candidate.jaxpr
        if not hasattr(candidate, "eqns") or id(candidate) in seen:
            continue
        seen.add(id(candidate))
        yield candidate
        containers = [equation.params for equation in candidate.eqns]
        while containers:
            value = containers.pop()
            if hasattr(value, "jaxpr") or hasattr(value, "eqns"):
                stack.append(value)
            elif isinstance(value, dict):
                containers.extend(value.values())
            elif isinstance(value, (tuple, list)):
                containers.extend(value)


def _jaxpr_inventory(function: Any, theta: Any, *, n_toas: int) -> dict[str, Any]:
    closed = jax.make_jaxpr(function)(theta)
    top_level_scan_count = sum(
        equation.primitive.name == "scan" for equation in closed.jaxpr.eqns
    )
    conditional_branch_scan_count = sum(
        child.primitive.name == "scan"
        for equation in closed.jaxpr.eqns
        if equation.primitive.name == "cond"
        for branch in equation.params["branches"]
        for child in branch.jaxpr.eqns
    )
    equation_count = 0
    recursive_scan_count = 0
    shapes = set()
    for jaxpr in _walk_jaxprs(closed):
        equation_count += len(jaxpr.eqns)
        recursive_scan_count += sum(
            equation.primitive.name == "scan" for equation in jaxpr.eqns
        )
        variables = [*jaxpr.constvars, *jaxpr.invars, *jaxpr.outvars]
        for equation in jaxpr.eqns:
            variables.extend(equation.invars)
            variables.extend(equation.outvars)
        for variable in variables:
            shape = getattr(getattr(variable, "aval", None), "shape", None)
            if shape is not None and all(isinstance(item, int) for item in shape):
                shapes.add(tuple(shape))
    forbidden = sorted(
        shape for shape in shapes if shape in {(n_toas, n_toas), (n_toas**2,)}
    )
    return {
        "top_level_scan_count": top_level_scan_count,
        "conditional_branch_scan_count": conditional_branch_scan_count,
        "recursive_scan_count": recursive_scan_count,
        "jaxpr_equation_count_recursive": equation_count,
        "aval_shape_count": len(shapes),
        "unique_aval_shapes": [list(shape) for shape in sorted(shapes)],
        "forbidden_n_toa_squared_aval_shapes": [list(shape) for shape in forbidden],
    }


def _primal_structure(value: Any, theta: Any, *, n_toas: int) -> dict[str, Any]:
    inventory = _jaxpr_inventory(value, theta, n_toas=n_toas)
    # Include the covariance-support branch, excluding nested polynomial scans.
    scan_count = (
        inventory["top_level_scan_count"] + inventory["conditional_branch_scan_count"]
    )
    forbidden = inventory["forbidden_n_toa_squared_aval_shapes"]
    report = {
        "primal_scan_count": scan_count,
        "primal_recursive_scan_count": inventory["recursive_scan_count"],
        "primal_jaxpr_equation_count_recursive": inventory[
            "jaxpr_equation_count_recursive"
        ],
        "primal_aval_shape_count": inventory["aval_shape_count"],
        "primal_unique_aval_shapes": inventory["unique_aval_shapes"],
        "forbidden_n_toa_squared_aval_shapes": forbidden,
        "materialized_whitening_matrix_detected": bool(forbidden),
    }
    if scan_count != 1:
        raise RuntimeError(
            f"canonical likelihood has {scan_count} primal scans, not one"
        )
    if forbidden:
        raise RuntimeError(
            f"canonical likelihood contains N_TOA-squared primal avals: {forbidden}"
        )
    return report


def _target_structure(
    function: Any, theta: Any, *, target: str, n_toas: int
) -> dict[str, Any]:
    inventory = _jaxpr_inventory(function, theta, n_toas=n_toas)
    forbidden = inventory["forbidden_n_toa_squared_aval_shapes"]
    if forbidden:
        raise RuntimeError(f"{target} contains N_TOA-squared avals: {forbidden}")
    return {
        "evaluated_target": target,
        "target_top_level_scan_count": inventory["top_level_scan_count"],
        "target_recursive_scan_count": inventory["recursive_scan_count"],
        "target_jaxpr_equation_count_recursive": inventory[
            "jaxpr_equation_count_recursive"
        ],
        "target_aval_shape_count": inventory["aval_shape_count"],
        "target_unique_aval_shapes": inventory["unique_aval_shapes"],
        "target_forbidden_n_toa_squared_aval_shapes": forbidden,
    }


def _array_group(values: Any) -> dict[str, Any]:
    arrays = list(values) if isinstance(values, (tuple, list)) else [values]
    arrays = [np.asarray(value) for value in arrays]
    return {
        "array_count": len(arrays),
        "logical_nbytes": int(sum(array.nbytes for array in arrays)),
        "shapes": sorted({str(tuple(array.shape)) for array in arrays}),
        "dtypes": sorted({str(array.dtype) for array in arrays}),
    }


def _retained_array_inventory(
    runtime: Any, evaluation_point: dict[str, float]
) -> dict[str, Any]:
    spin_pulsar = runtime.spin_pulsar
    hybrid_model = runtime.hybrid_model
    measurement_model = hybrid_model.measurement_model
    # Private access supports instrumentation of retained buffers and
    # preprocessing diagnostics; inference uses TimingObservationModel's API.
    measurement = measurement_model._measurement_adapter
    layout = measurement_model._block_layout
    flattened_ecorr_supports = tuple(
        support
        for block_supports in layout.ecorr_local_supports_by_block
        for support in block_supports
    )
    pulsar_arrays = ("residuals", "toas", "toaerrs", "freqs", "pos", "Mmat")
    layout_arrays = (
        ("layout.row_indices_by_block", "row_indices_by_block"),
        ("layout.state_time_s", "state_time_s"),
        ("layout.max_state_time_span_s", "max_state_time_span_s"),
        ("layout.max_unaveraged_ssb_span_s", "max_unaveraged_ssb_span_s"),
        ("layout.padded_row_index", "_padded_row_index"),
        ("layout.padded_row_mask", "_padded_row_mask"),
        ("layout.padded_residual_s", "_padded_residual_s"),
        ("layout.padded_phase_response_s_rad", "_padded_phase_response_s_rad"),
        ("layout.ecorr_covariance_flat_index", "_ecorr_covariance_flat_index"),
        (
            "layout.ecorr_covariance_coefficient_index",
            "_ecorr_covariance_coefficient_index",
        ),
        ("layout.obs_dim_by_epoch", "_obs_dim_by_epoch"),
    )
    array_sources = [
        ("spin_pulsar.state_time_s", spin_pulsar.state_time_s),
        *(
            ("spin_pulsar.pulsar." + name, getattr(spin_pulsar.pulsar, name))
            for name in pulsar_arrays
        ),
        *(
            (f"spin_pulsar.pulsar.flags[{name!r}]", values)
            for name, values in spin_pulsar.pulsar.flags.items()
        ),
        (
            "measurement.discovery_quantization_toa_s",
            measurement.discovery_quantization_toa_s,
        ),
        ("measurement.ecorr_support_rows", measurement.ecorr_support_rows),
        (
            "measurement.ecorr_selection_index_by_support",
            measurement.ecorr_selection_index_by_support,
        ),
        ("layout.ecorr_local_supports_by_block", flattened_ecorr_supports),
        *((key, getattr(layout, attribute)) for key, attribute in layout_arrays),
        (
            "layout.ecorr_coefficient_indices_by_block",
            layout.ecorr_coefficient_indices_by_block,
        ),
        ("physical.state_times_s", hybrid_model.physical_model.state_times_s),
        ("physical.dts", hybrid_model.physical_model.dts),
    ]
    groups = {name: _array_group(values) for name, values in array_sources}
    linear_design_parameters = {
        name: evaluation_point[name]
        for name in hybrid_model.linear_design_model.parameter_names
    }
    groups["linear_model.design_matrix_at_evaluation_point"] = _array_group(
        hybrid_model.linear_design_model.evaluate_design_matrix(
            linear_design_parameters
        )
    )
    return {
        "scope": (
            "Logical nbytes of explicitly named NumPy/JAX arrays exposed by the "
            "retained canonical runtime. Shared buffers may be counted once per "
            "field. The linear-model entry is the evaluated N-by-K design matrix "
            "represented by Discovery's retained callable. Python objects, opaque "
            "Discovery closure overhead, allocator slack, compiler state, and "
            "accelerator allocations are excluded."
        ),
        "groups": groups,
        "total_logical_nbytes": int(
            sum(group["logical_nbytes"] for group in groups.values())
        ),
    }


def _block_support_report(observation_model: Any, *, n_toas: int) -> dict[str, Any]:
    measurement = observation_model._measurement_adapter
    block_sizes = np.asarray(
        [rows.size for rows in observation_model.row_indices_by_block],
        dtype=np.int64,
    )
    support_sizes = np.asarray(
        [rows.size for rows in measurement.ecorr_support_rows], dtype=np.int64
    )
    return {
        "n_toas": n_toas,
        "n_measurement_blocks": len(observation_model.row_indices_by_block),
        "measurement_block_sizes": sorted(set(block_sizes.tolist())),
        "n_ecorr_supports": len(measurement.ecorr_support_rows),
        "ecorr_support_sizes": sorted(set(support_sizes.tolist())),
        "n_padded_rows": len(observation_model.row_indices_by_block)
        * int(block_sizes.max()),
    }


def _require_exact_benchmark_blocks(
    report: dict[str, Any], case: dict[str, Any], *, context: str
) -> None:
    expected_blocks = case["n_toas"] // case["block_size"]
    expected_sizes = [case["block_size"]]
    if report["n_measurement_blocks"] != expected_blocks:
        raise RuntimeError(f"{context} did not preserve the requested block count")
    if report["measurement_block_sizes"] != expected_sizes:
        raise RuntimeError(f"{context} did not preserve equal measurement blocks")
    if report["n_ecorr_supports"] != expected_blocks:
        raise RuntimeError(f"{context} did not preserve the requested ECORR count")
    if report["ecorr_support_sizes"] != expected_sizes:
        raise RuntimeError(f"{context} did not preserve equal ECORR supports")


def _actual_dimensions(runtime: Any, case: dict[str, Any]) -> dict[str, Any]:
    n_toas = runtime.spin_pulsar.n_rows
    hybrid_model = runtime.hybrid_model
    measurement_model = hybrid_model.measurement_model
    report = _block_support_report(measurement_model, n_toas=n_toas)
    report.update(
        {
            "n_design_coeffs": hybrid_model.linear_design_model.n_design_coeffs,
            "n_dm_fourier_modes": hybrid_model.linear_design_model.n_dm_fourier_modes,
        }
    )
    if n_toas != case["n_toas"]:
        raise RuntimeError("assembled TOA count differs from the case specification")
    _require_exact_benchmark_blocks(report, case, context="assembled runtime")
    if report["n_padded_rows"] != n_toas:
        raise RuntimeError("equal-size benchmark blocks unexpectedly add padded rows")
    if hybrid_model.linear_design_model.n_design_coeffs != case["n_design_coeffs"]:
        raise RuntimeError("Discovery returned a different latent coefficient count")
    if hybrid_model.linear_design_model.n_design_coeffs >= n_toas:
        raise RuntimeError("benchmark requires K < N_TOA")
    return report


def _wait_for_controller(ready_file: str | None, go_file: str | None) -> None:
    if ready_file is None and go_file is None:
        return
    if ready_file is None or go_file is None:
        raise ValueError("worker phase synchronization requires both marker paths")
    ready = Path(ready_file)
    go = Path(go_file)
    ready.write_text("ready\n", encoding="utf-8")
    deadline = time.monotonic() + 60.0
    while not go.exists():
        if time.monotonic() > deadline:
            raise TimeoutError("benchmark controller did not release the worker")
        time.sleep(0.005)


def _worker_preprocessing(
    case: dict[str, Any], *, ready_file: str | None = None, go_file: str | None = None
) -> dict[str, Any]:
    spin_pulsar = _synthetic_pulsar(case)
    measurement_config = _runtime_config(case).measurement
    from enterprise.signals import utils

    original_quantization = utils.create_quantization_matrix
    transient_support_matrix: dict[str, Any] = {}

    def capture_quantization(*args: Any, **kwargs: Any):
        result = original_quantization(*args, **kwargs)
        support_matrix, _ = result
        transient_support_matrix.update(
            {
                "shape": list(support_matrix.shape),
                "dtype": str(support_matrix.dtype),
                "nbytes": int(support_matrix.nbytes),
            }
        )
        return result

    _wait_for_controller(ready_file, go_file)
    utils.create_quantization_matrix = capture_quantization
    try:
        start = time.perf_counter_ns()
        measurement = build_discovery_measurement_adapter(
            spin_pulsar,
            config=measurement_config,
        )
        measurement_ms = (time.perf_counter_ns() - start) / 1.0e6
    finally:
        utils.create_quantization_matrix = original_quantization
    gc.collect()

    expected_blocks = case["n_toas"] // case["block_size"]
    if transient_support_matrix.get("shape") != [case["n_toas"], expected_blocks]:
        raise RuntimeError(
            "captured Enterprise ECORR support matrix has an unexpected shape"
        )
    support_sizes = {rows.size for rows in measurement.ecorr_support_rows}
    if len(measurement.ecorr_support_rows) != expected_blocks or support_sizes != {
        case["block_size"]
    }:
        raise RuntimeError("preprocessing did not preserve equal ECORR supports")

    support_bytes = int(sum(rows.nbytes for rows in measurement.ecorr_support_rows))
    selection_bytes = int(measurement.ecorr_selection_index_by_support.nbytes)
    return {
        "target": "preprocessing",
        "actual_dimensions": {
            "n_toas": spin_pulsar.n_rows,
            "n_ecorr_supports": len(measurement.ecorr_support_rows),
            "ecorr_support_sizes": sorted(support_sizes),
            "n_design_coeffs": case["n_design_coeffs"],
        },
        "timings_ms": {"build_discovery_measurement_adapter": measurement_ms},
        "transient_enterprise_ecorr_support_matrix": transient_support_matrix,
        "compact_retained_ecorr_supports": {
            "support_row_index_bytes": support_bytes,
            "selection_index_by_support_bytes": selection_bytes,
            "total_logical_bytes": support_bytes + selection_bytes,
        },
    }


_MEMORY_FIELDS = (
    "generated_code_size_in_bytes",
    "argument_size_in_bytes",
    "output_size_in_bytes",
    "alias_size_in_bytes",
    "temp_size_in_bytes",
    "host_generated_code_size_in_bytes",
    "host_argument_size_in_bytes",
    "host_output_size_in_bytes",
    "host_alias_size_in_bytes",
    "host_temp_size_in_bytes",
    "peak_memory_in_bytes",
)


def _compiled_memory_analysis(compiled: Any) -> dict[str, int | None] | None:
    analysis = compiled.memory_analysis()
    if analysis is None:
        return None
    memory = {}
    for name in _MEMORY_FIELDS:
        value = getattr(analysis, name, None)
        memory[name] = None if value is None else int(value)
    return memory


def _device_metadata() -> dict[str, Any]:
    devices = []
    for device in jax.devices():
        try:
            memory_stats = device.memory_stats()
        except (AttributeError, RuntimeError):
            memory_stats = None
        devices.append(
            {
                "string": str(device),
                "platform": getattr(device, "platform", None),
                "device_kind": getattr(device, "device_kind", None),
                "id": getattr(device, "id", None),
                "process_index": getattr(device, "process_index", None),
                "local_hardware_id": getattr(device, "local_hardware_id", None),
                "platform_version": getattr(
                    getattr(device, "client", None), "platform_version", None
                ),
                "memory_stats": (
                    None
                    if memory_stats is None
                    else {
                        str(name): (
                            int(value)
                            if isinstance(value, (int, np.integer))
                            else value
                        )
                        for name, value in memory_stats.items()
                    }
                ),
            }
        )
    return {
        "default_backend": jax.default_backend(),
        "device_count": jax.device_count(),
        "local_device_count": jax.local_device_count(),
        "devices": devices,
    }


def _worker_inference(
    case: dict[str, Any],
    *,
    target: str,
    repeat: int,
    warmups: int,
    ready_file: str | None = None,
    go_file: str | None = None,
) -> dict[str, Any]:
    spin_pulsar = _synthetic_pulsar(case)
    rss_before_assembly, rss_method = _read_rss_bytes(os.getpid())
    start = time.perf_counter_ns()
    runtime = assemble_runtime(_runtime_config(case), spin_pulsar)
    assembly_ms = (time.perf_counter_ns() - start) / 1.0e6
    rss_after_assembly, _ = _read_rss_bytes(os.getpid())
    value, theta, point = _value_function(runtime)
    dimensions = _actual_dimensions(runtime, case)
    retained_inventory = _retained_array_inventory(runtime, point)

    if target == "likelihood":
        traced_target = value
    elif target == "value_and_grad":
        traced_target = jax.value_and_grad(value)
    else:
        raise ValueError(f"unknown inference target {target!r}")
    structure = _primal_structure(value, theta, n_toas=case["n_toas"])
    structure.update(
        _target_structure(
            traced_target,
            theta,
            target=target,
            n_toas=case["n_toas"],
        )
    )
    structure["materialized_whitening_matrix_detected"] = bool(
        structure["forbidden_n_toa_squared_aval_shapes"]
        or structure["target_forbidden_n_toa_squared_aval_shapes"]
    )
    jax.clear_caches()
    gc.collect()
    _wait_for_controller(ready_file, go_file)

    target_function = jax.jit(traced_target)
    start = time.perf_counter_ns()
    lowered = target_function.lower(theta)
    lower_ms = (time.perf_counter_ns() - start) / 1.0e6
    start = time.perf_counter_ns()
    compiled = lowered.compile()
    compile_ms = (time.perf_counter_ns() - start) / 1.0e6
    compiled_memory = _compiled_memory_analysis(compiled)
    rss_after_compile, _ = _read_rss_bytes(os.getpid())

    start = time.perf_counter_ns()
    first_result = compiled(theta)
    _block(first_result)
    first_execution_ms = (time.perf_counter_ns() - start) / 1.0e6
    rss_after_first_execution, _ = _read_rss_bytes(os.getpid())
    for _ in range(warmups):
        _block(compiled(theta))
    warm_execution_ms = []
    final_result = first_result
    for _ in range(repeat):
        start = time.perf_counter_ns()
        final_result = compiled(theta)
        _block(final_result)
        warm_execution_ms.append((time.perf_counter_ns() - start) / 1.0e6)

    if target == "value_and_grad":
        value_result, gradient_result = final_result
        gradient = np.asarray(gradient_result, dtype=np.float64)
        gradient_finite = bool(np.all(np.isfinite(gradient)))
        gradient_summary = {
            "finite": gradient_finite,
            "size": int(gradient.size),
            "l2_norm": float(np.linalg.norm(gradient)),
            "max_abs": float(np.max(np.abs(gradient))),
        }
    else:
        value_result = final_result
        gradient_finite = None
        gradient_summary = None
    likelihood_value = float(np.asarray(value_result))
    if not np.isfinite(likelihood_value):
        raise RuntimeError("benchmark likelihood value is not finite")
    if gradient_finite is False:
        raise RuntimeError("benchmark constrained-coordinate gradient is not finite")

    return {
        "target": target,
        "coordinate_system": (
            "public_constrained_likelihood_coordinates_without_prior_transform"
        ),
        "actual_dimensions": dimensions,
        "parameter_names": list(runtime.registry.parameter_names),
        "sampled_coordinate_names": list(runtime.registry.sampled_names),
        "evaluation_point": point,
        "likelihood_value": likelihood_value,
        "gradient": gradient_summary,
        "host_rss_by_stage": {
            "method": rss_method,
            "before_runtime_assembly_bytes": rss_before_assembly,
            "after_runtime_assembly_bytes": rss_after_assembly,
            "after_executable_compile_bytes": rss_after_compile,
            "after_first_execution_bytes": rss_after_first_execution,
        },
        "timings_ms": {
            "runtime_assembly": assembly_ms,
            "lower": lower_ms,
            "compile": compile_ms,
            "first_execution": first_execution_ms,
            "untimed_warmup_count": warmups,
            "warm_execution_raw": warm_execution_ms,
            "warm_execution_median": statistics.median(warm_execution_ms),
            "warm_execution_min": min(warm_execution_ms),
            "warm_execution_max": max(warm_execution_ms),
            "warm_execution_p10": float(np.percentile(warm_execution_ms, 10.0)),
            "warm_execution_p90": float(np.percentile(warm_execution_ms, 90.0)),
        },
        "compiled_memory_analysis_raw": compiled_memory,
        "retained_runtime_array_inventory": retained_inventory,
        "structural_checks": structure,
        "device": _device_metadata(),
    }


def _read_rss_bytes(pid: int) -> tuple[int | None, str]:
    status = Path(f"/proc/{pid}/status")
    if status.is_file():
        try:
            for line in status.read_text(encoding="utf-8").splitlines():
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) * 1024, "proc_status_vmrss"
        except (FileNotFoundError, ProcessLookupError):
            pass
    try:
        result = subprocess.run(
            ["ps", "-o", "rss=", "-p", str(pid)],
            check=False,
            capture_output=True,
            text=True,
            timeout=2.0,
        )
        value = result.stdout.strip()
        return (int(value) * 1024 if value else None), "ps_rss"
    except (OSError, subprocess.TimeoutExpired):
        return None, "unavailable"


def _parse_worker_output(output: str) -> dict[str, Any]:
    payloads = [
        line[len(WORKER_PREFIX) :]
        for line in output.splitlines()
        if line.startswith(WORKER_PREFIX)
    ]
    if len(payloads) != 1:
        raise RuntimeError(
            "benchmark worker did not emit exactly one result line; output tail:\n"
            + "\n".join(output.splitlines()[-40:])
        )
    return json.loads(payloads[0])


def _run_worker_subprocess(
    case: dict[str, Any],
    target: str,
    *,
    repeat: int,
    warmups: int,
    rss_poll_interval_s: float,
) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="psrspin-benchmark-") as directory:
        temporary = Path(directory)
        ready = temporary / "ready"
        go = temporary / "go"
        command = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--_worker",
            target,
            "--case-json",
            json.dumps(case, separators=(",", ":")),
            "--repeat",
            str(repeat),
            "--warmups",
            str(warmups),
            "--ready-file",
            str(ready),
            "--go-file",
            str(go),
        ]
        start = time.perf_counter_ns()
        with tempfile.TemporaryFile(mode="w+b") as stream:
            environment = os.environ.copy()
            environment["JAX_COMPILATION_CACHE_DIR"] = str(
                temporary / "empty-jax-compilation-cache"
            )
            process = subprocess.Popen(
                command,
                cwd=ROOT,
                env=environment,
                stdout=stream,
                stderr=subprocess.STDOUT,
            )
            full_peak = 0
            target_peak = 0
            phase_started = False
            phase_start = None
            poll_count = 0
            rss_method = "unavailable"
            while process.poll() is None:
                rss, method = _read_rss_bytes(process.pid)
                rss_method = method
                if rss is not None:
                    poll_count += 1
                    full_peak = max(full_peak, rss)
                if ready.exists() and not phase_started:
                    phase_started = True
                    phase_start = rss
                    target_peak = rss or 0
                    go.write_text("go\n", encoding="utf-8")
                elif phase_started and rss is not None:
                    target_peak = max(target_peak, rss)
                time.sleep(rss_poll_interval_s)
            return_code = process.wait()
            elapsed_ms = (time.perf_counter_ns() - start) / 1.0e6
            stream.seek(0)
            output = stream.read().decode("utf-8", errors="replace")
        if return_code:
            raise RuntimeError(
                f"benchmark worker {target!r} for {case['case_id']!r} failed "
                f"with exit code {return_code}:\n"
                + "\n".join(output.splitlines()[-80:])
            )
        result = _parse_worker_output(output)
        if not phase_started:
            raise RuntimeError("benchmark worker never entered its measured phase")
        result["process_rss"] = {
            "method": rss_method,
            "poll_interval_ms": 1000.0 * rss_poll_interval_s,
            "sample_count": poll_count,
            "phase_start_rss_bytes": phase_start,
            "target_phase_peak_rss_bytes": target_peak or None,
            "full_process_peak_rss_bytes": full_peak or None,
            "target_peak_minus_phase_start_bytes": (
                None
                if not target_peak or phase_start is None
                else max(0, target_peak - phase_start)
            ),
            "subprocess_wall_ms": elapsed_ms,
        }
        return result


def _software_manifest() -> dict[str, str | None]:
    packages = (
        "discovery",
        "enterprise-pulsar",
        "jax",
        "jaxlib",
        "numpy",
        "numpyro",
        "pint-pulsar",
        "psrspin",
    )
    manifest: dict[str, str | None] = {}
    for package in packages:
        try:
            manifest[package] = version(package)
        except PackageNotFoundError:
            manifest[package] = None
    try:
        direct_url = json.loads(distribution("discovery").read_text("direct_url.json"))
        manifest["discovery_revision"] = direct_url.get("vcs_info", {}).get("commit_id")
    except (PackageNotFoundError, TypeError, json.JSONDecodeError):
        manifest["discovery_revision"] = None
    return manifest


def _cpu_model_metadata() -> dict[str, str | None]:
    system = platform.system()
    if system == "Darwin":
        try:
            result = subprocess.run(
                ["system_profiler", "SPHardwareDataType", "-detailLevel", "mini"],
                check=False,
                capture_output=True,
                text=True,
                timeout=10.0,
            )
            for line in result.stdout.splitlines():
                if line.strip().startswith("Chip:"):
                    return {
                        "value": line.split(":", 1)[1].strip(),
                        "source": "system_profiler SPHardwareDataType",
                    }
        except (OSError, subprocess.TimeoutExpired):
            pass
    elif system == "Linux":
        cpuinfo = Path("/proc/cpuinfo")
        if cpuinfo.is_file():
            for line in cpuinfo.read_text(encoding="utf-8").splitlines():
                if line.lower().startswith("model name"):
                    return {
                        "value": line.split(":", 1)[1].strip(),
                        "source": "/proc/cpuinfo model name",
                    }
    return {"value": platform.processor() or None, "source": "platform.processor"}


def _environment_metadata() -> dict[str, Any]:
    try:
        physical_memory_bytes = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    except (AttributeError, OSError, ValueError):
        physical_memory_bytes = None
    return {
        "python_version": platform.python_version(),
        "python_executable": sys.executable,
        "hostname": platform.node(),
        "platform": platform.platform(),
        "system": platform.system(),
        "release": platform.release(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_model": _cpu_model_metadata(),
        "logical_cpu_count": os.cpu_count(),
        "physical_memory_bytes": physical_memory_bytes,
        "jax_environment": {
            name: os.environ.get(name)
            for name in (
                "JAX_PLATFORM_NAME",
                "JAX_PLATFORMS",
                "JAX_COMPILATION_CACHE_DIR",
                "JAX_ENABLE_X64",
                "XLA_FLAGS",
                "XLA_PYTHON_CLIENT_ALLOCATOR",
                "XLA_PYTHON_CLIENT_MEM_FRACTION",
                "XLA_PYTHON_CLIENT_PREALLOCATE",
                "CUDA_VISIBLE_DEVICES",
            )
        },
    }


def run_benchmark(
    cases: list[dict[str, Any]],
    *,
    repeat: int,
    warmups: int,
    rss_poll_interval_s: float,
) -> dict[str, Any]:
    """Execute every case/target in a fresh child and return one artifact."""
    results = []
    for case in cases:
        targets = {}
        for target in BENCHMARK_TARGETS:
            targets[target] = _run_worker_subprocess(
                case,
                target,
                repeat=repeat,
                warmups=warmups,
                rss_poll_interval_s=rss_poll_interval_s,
            )
        results.append({"case": case, "targets": targets})
    return {
        "schema_version": SCHEMA_VERSION,
        "artifact_type": ARTIFACT_TYPE,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "software": _software_manifest(),
        "environment": _environment_metadata(),
        "synthetic_fixture": {
            "name": "canonical_benchmark_v1",
            "pulsar_name": PULSAR_NAME,
            "backend": BACKEND,
            "frequencies_mhz": FREQUENCIES_MHZ,
            "nominal_uncertainty_s": NOMINAL_UNCERTAINTY_S,
            "reference_f0_hz": REFERENCE_F0_HZ,
            "residual_formula": "deterministic_multifrequency_v1",
            "time_axes": "identity_tdb_ssb_equals_pulse_emission",
        },
        "measurement_contract": {
            "preprocessing": (
                "parent-polled process RSS while the measurement adapter builds "
                "EFAC/EQUAD and compacts Enterprise's transient dense ECORR "
                "quantization matrix for the selected TOAs"
            ),
            "inference": (
                "parent-polled post-assembly process RSS plus executable "
                "memory_analysis; no wall-time or RSS scaling slope is asserted"
            ),
            "rss_caveat": (
                "RSS includes interpreter and library resident pages, is sampled "
                "rather than allocator-instrumented, can retain preprocessing "
                "allocator pages, and does not measure accelerator device memory"
            ),
        },
        "settings": {
            "repeat": repeat,
            "untimed_warmups": warmups,
            "rss_poll_interval_ms": 1000.0 * rss_poll_interval_s,
            "targets": list(BENCHMARK_TARGETS),
            "worker_compilation_cache_policy": (
                "new_empty_private_directory_per_case_and_target"
            ),
        },
        "case_specifications": cases,
        "cases": results,
    }


def _write_new_json(path: Path, report: dict[str, Any]) -> None:
    destination = path.expanduser().resolve()
    if destination.exists():
        raise FileExistsError(
            f"refusing to overwrite benchmark artifact: {destination}"
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    rendered = json.dumps(report, indent=2, sort_keys=True) + "\n"
    with atomic_destination(destination) as temporary:
        temporary.write_text(rendered, encoding="utf-8")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Benchmark the canonical synthetic HybridModel path."
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--repeat", type=int, default=10)
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--rss-poll-ms", type=float, default=10.0)
    parser.add_argument("--base-n-toas", type=int, default=2048)
    parser.add_argument("--base-block-size", type=int, default=4)
    parser.add_argument("--base-fourier-coefficients", type=int, default=64)
    parser.add_argument("--n-toas", type=int, nargs="+", default=DEFAULT_N_TOAS)
    parser.add_argument(
        "--block-sizes", type=int, nargs="+", default=DEFAULT_BLOCK_SIZES
    )
    parser.add_argument(
        "--fourier-coefficients",
        type=int,
        nargs="+",
        default=DEFAULT_FOURIER_COEFFICIENTS,
    )
    parser.add_argument(
        "--include-zero-k",
        action="store_true",
        help="add a pure-KF K=0 control to the Fourier sweep",
    )
    parser.add_argument(
        "--compare-state-coordinates",
        action="store_true",
        help="add the scaled-departure counterpart of the baseline case",
    )
    parser.add_argument(
        "--_worker",
        choices=BENCHMARK_TARGETS,
        help=argparse.SUPPRESS,
    )
    parser.add_argument("--case-json", help=argparse.SUPPRESS)
    parser.add_argument("--ready-file", help=argparse.SUPPRESS)
    parser.add_argument("--go-file", help=argparse.SUPPRESS)
    return parser


def main() -> None:
    parser = _parser()
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    if args.warmups < 0:
        parser.error("--warmups cannot be negative")
    if args.rss_poll_ms <= 0.0:
        parser.error("--rss-poll-ms must be positive")

    if args._worker is not None:
        if args.case_json is None:
            parser.error("hidden worker mode requires --case-json")
        case = json.loads(args.case_json)
        if args._worker == "preprocessing":
            result = _worker_preprocessing(
                case, ready_file=args.ready_file, go_file=args.go_file
            )
        else:
            result = _worker_inference(
                case,
                target=args._worker,
                repeat=args.repeat,
                warmups=args.warmups,
                ready_file=args.ready_file,
                go_file=args.go_file,
            )
        print(WORKER_PREFIX + json.dumps(result, separators=(",", ":")))
        return

    if args.output is None:
        parser.error("--output is required")
    cases = build_case_specifications(
        base_n_toas=args.base_n_toas,
        base_block_size=args.base_block_size,
        base_fourier_coefficients=args.base_fourier_coefficients,
        n_toas_values=args.n_toas,
        block_size_values=args.block_sizes,
        fourier_coefficient_values=args.fourier_coefficients,
        include_zero_k=args.include_zero_k,
        compare_state_coordinates=args.compare_state_coordinates,
    )
    report = run_benchmark(
        cases,
        repeat=args.repeat,
        warmups=args.warmups,
        rss_poll_interval_s=args.rss_poll_ms / 1000.0,
    )
    _write_new_json(args.output, report)
    print(f"wrote {args.output.resolve()}")


if __name__ == "__main__":
    main()
