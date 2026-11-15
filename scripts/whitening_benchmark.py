"""Shared synthetic whitening workloads and timing summaries.

The complete JAX/callback/FFI comparison lives in benchmark_full_likelihood.py.
Native solver examples consume the same realized observation blocks.
"""

import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal

import jax.numpy as jnp
import numpy as np

from psrspin.statespace import PreparedKFInputs
from psrspin.statespace.models.models import TwoComponentTimingModel

ROOT = Path(__file__).resolve().parents[1]
RTOL = ATOL = 1.0e-10
REFERENCE_TAU = 86400.0
FIXED_PARAMETERS = {
    "delta_phic_0": 1.0e-4,
    "delta_omgc_0": 1.0e-9,
    "delta_omgc_dot": -1.0e-15,
    "lag": 0.0,
}


@dataclass(frozen=True)
class BenchmarkCase:
    name: str
    n_toas: int = 1024
    block_pattern: tuple[int, ...] = (4,)
    n_design_cols: int = 16
    state_coordinates: Literal["phic_omgc_omgs", "phic_omgc_xsdlag"] = (
        "phic_omgc_xsdlag"
    )
    process_noise_scale: float = 1.0

    def __post_init__(self):
        if not self.block_pattern or min(self.block_pattern) < 1:
            raise ValueError("block_pattern must contain positive block sizes")
        if self.n_toas <= 0 or self.n_toas % sum(self.block_pattern):
            raise ValueError(
                "n_toas must be a positive multiple of the block pattern sum"
            )
        if self.n_toas // sum(self.block_pattern) * len(self.block_pattern) < 2:
            raise ValueError("at least two measurement blocks are required")
        if self.n_design_cols < 0:
            raise ValueError("n_design_cols must be nonnegative")
        if not np.isfinite(self.process_noise_scale) or self.process_noise_scale <= 0:
            raise ValueError("process_noise_scale must be finite and positive")


BASELINE = BenchmarkCase("baseline")
DIMENSION_FIXTURE = ROOT / "benchmark" / "fixtures" / "pulsar_dimensions.json"
PULSAR_DIMENSIONS = json.loads(DIMENSION_FIXTURE.read_text())
CASES = (
    replace(BASELINE, name="tiny", n_toas=16, block_pattern=(1,), n_design_cols=0),
    replace(BASELINE, name="short", n_toas=128),
    BASELINE,
    replace(BASELINE, name="long", n_toas=8192),
    replace(BASELINE, name="scalar_blocks", block_pattern=(1,)),
    replace(BASELINE, name="wide_blocks", block_pattern=(16,)),
    replace(BASELINE, name="uneven_blocks", block_pattern=(1, 1, 2, 12)),
    replace(BASELINE, name="no_design", n_design_cols=0),
    replace(BASELINE, name="many_columns", n_design_cols=128),
    replace(BASELINE, name="original_coordinates", state_coordinates="phic_omgc_omgs"),
    replace(BASELINE, name="weak_process", process_noise_scale=1.0e-3),
    replace(BASELINE, name="strong_process", process_noise_scale=1.0e3),
    *(
        BenchmarkCase(
            row["case_name"],
            row["n_toas"],
            tuple(row["block_sizes"]),
            row["n_design_cols"],
        )
        for row in PULSAR_DIMENSIONS["pulsars"]
    ),
)


def epoch_times(case: BenchmarkCase) -> np.ndarray:
    """Fixed observing cadence; varying tau never changes the observed epochs."""
    n_blocks = case.n_toas // sum(case.block_pattern) * len(case.block_pattern)
    gaps = 1.0 + 0.4 * np.sin(np.arange(n_blocks - 1) * 0.73)
    times = np.concatenate(([0.0], np.cumsum(gaps)))
    times *= 10.0 * REFERENCE_TAU / times[-1]
    return times


def independent_torque_covariance(q_xitot, p_xic):
    """Preserve the benchmark's independent, total-inertia-normalized torques."""
    return jnp.diag(
        jnp.array(
            [q_xitot * p_xic, q_xitot * (1.0 - p_xic)],
            dtype=jnp.float64,
        )
    )


def prepare_case(case: BenchmarkCase) -> tuple[PreparedKFInputs, np.ndarray]:
    """Prepare phase observations in radians over ten tau with irregular cadence.

    R contains unequal white variances plus a common within-epoch component.
    Padded rows have zero response/data/design and independent unit variance,
    so they contribute neither information nor log determinant. Design columns
    are synthetic Fourier responses; no GP coefficient prior is applied here.
    """
    sizes = np.tile(case.block_pattern, case.n_toas // sum(case.block_pattern))
    n_blocks, width = sizes.size, int(sizes.max())
    times = epoch_times(case)
    model = TwoComponentTimingModel(
        times,
        initial_delta_lag="stationary_marginalized",
        state_coordinates=case.state_coordinates,
        torque_noise_covariance=(("Q_xitot", "p_xic"), independent_torque_covariance),
    )
    parameters = {
        "tau": REFERENCE_TAU,
        "ratio": 0.25,
        "Q_xitot": 1.0e-24 * case.process_noise_scale,
        "p_xic": 0.4,
        **FIXED_PARAMETERS,
    }
    F, Q, B, x0, P0 = map(np.asarray, model.prepare_dynamics(parameters))
    y = np.zeros((n_blocks, width))
    H = np.zeros((n_blocks, width, 3))
    R = np.tile(np.eye(width), (n_blocks, 1, 1))
    design = np.zeros((n_blocks, width, case.n_design_cols))
    sigma = 2.0 * np.pi * 100.0 * 1.0e-6  # 1 microsecond at 100 Hz, in radians.
    columns = np.arange(case.n_design_cols)
    for i, size in enumerate(sizes):
        phase = 2.0 * np.pi * times[i] / times[-1]
        row_scale = 1.0 + 0.05 * np.arange(size)
        y[i, :size] = sigma * (
            0.7 * np.sin(phase) + 0.2 * np.cos(2 * phase) * row_scale
        )
        H[i, :size, 0] = 1.0
        R[i, :size, :size] = sigma**2 * (np.diag(row_scale**2) + 0.2)
        basis = np.where(
            columns % 2 == 0,
            np.sin((columns // 2 + 1) * phase),
            np.cos((columns // 2 + 1) * phase),
        )
        design[i, :size] = row_scale[:, None] * basis
    return PreparedKFInputs(y, H, R, F, B, Q, x0, P0, sizes), design


def rust_arguments(kf: PreparedKFInputs, design: np.ndarray) -> tuple:
    """Pack realized rows for the native solver benchmark input file."""
    transitions = list(zip(kf.F, kf.Q, kf.B, strict=True))
    return kf.x0, kf.P0, transitions, rust_epochs(kf, design)


def rust_epochs(kf: PreparedKFInputs, design: np.ndarray) -> list:
    """Return views of the realized observation blocks, excluding padding."""
    return [
        (kf.y[i, :m], kf.H[i, :m], kf.R[i, :m, :m], design[i, :m])
        for i, m in enumerate(kf.obs_dim_by_epoch)
    ]


def summarize_samples(samples: dict[str, list[float]]) -> dict:
    return {
        name: {
            "median_ms": float(np.median(values)),
            "p10_ms": float(np.percentile(values, 10)),
            "p90_ms": float(np.percentile(values, 90)),
            "samples_ms": values,
        }
        for name, values in samples.items()
    }
