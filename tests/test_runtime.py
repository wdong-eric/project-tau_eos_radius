import json
import tomllib
from copy import copy
from dataclasses import FrozenInstanceError, fields, replace
from pathlib import Path

import arviz as az
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from psrspin.config import (
    FeatherConfig,
    RunConfig,
    SamplingBoundsConfig,
    load_run_config,
    resolved_config_toml,
)
from psrspin.inference import draw_from_nested_results, load_nested_results
from psrspin.observations import SpinPulsar
from psrspin.parameters import ParameterRegistry, UniformParameterSpec
from psrspin.runtime import (
    _select_unskipped_rows,
    _subset_spin_pulsar,
    assemble_runtime,
    build_runtime,
    load_spin_pulsar,
    run_configured_runtime,
)

PINT_DATA = Path(__file__).parent / "data" / "pint"


def _parameter(kind="fixed", **values):
    return {"kind": kind, **values}


def _config(*, feather_path=None, **overrides):
    parameters = {
        "tau": _parameter("log_uniform", low=1.0e3, high=1.0e7),
        "lag": _parameter(value=0.0),
        "delta_omgc_dot": _parameter(value=0.0),
        "ratio": _parameter(value=0.25),
        "Q_xitot": _parameter(value=1.0e-26),
        "Q_c": _parameter(value=1.0e-26 * 0.4 * 1.25**2),
        "delta_phic_0": _parameter(value=0.0),
        "delta_omgc_0": _parameter(value=0.0),
        "delta_lag_0": _parameter(value=0.0),
        "J1234+5678_dmGP_gamma": _parameter(value=4.0),
        "J1234+5678_dmGP_log10_A": _parameter(value=-14.0),
    }
    payload = {
        "schema_version": 3,
        "input": (
            {
                "kind": "partim",
                "timing_engine": "pint",
                "parfile": PINT_DATA / "binary_bt.par",
                "timfile": PINT_DATA / "binary_bt.tim",
                "feather_path": feather_path,
                "allow_reduced_precision": True,
            }
            if feather_path is not None
            else None
        ),
        "measurement": {
            "selection_flag": "be",
            "ecorr_selection": [{"kind": "all_values", "flag": "be"}],
            "equad_convention": "t2equad",
            "parameters": {
                "*_efac": _parameter(value=1.0),
                "*_log10_t2equad": _parameter(value=-7.0),
                "*_log10_ecorr": _parameter(value=-7.0),
            },
        },
        "physical": {
            "kind": "two_component",
            "torque_noise": {
                "covariance": [
                    ["Q_c / (1 + ratio)**2", "0"],
                    ["0", "Q_xitot - Q_c / (1 + ratio)**2"],
                ],
            },
        },
        "linear_components": {
            "n_dm_fourier_modes": 1,
            "n_chromatic_fourier_modes": 0,
            "n_achromatic_robustness_fourier_modes": 0,
            "timing": {
                "mode": "gaussian_marginalized",
                "labels": ["A1"],
                "units": ["1 / (Hz lsec)"],
                "covariance": [[1.0e-12]],
            },
        },
        "parameters": parameters,
        "sampler": {
            "backend": "nuts",
            "seed": 1,
            "num_warmup": 5,
            "num_samples_per_chain": 5,
            "num_chains": 1,
            "chain_method": "sequential",
            "target_accept": 0.9,
            "checkpoint_every": 2,
        },
        "output": {"directory": "unused"},
    }
    payload.update(overrides)
    return RunConfig.model_validate(payload)


@pytest.fixture(scope="module")
def runtime(tmp_path_factory):
    return build_runtime(
        _config(feather_path=tmp_path_factory.mktemp("runtime") / "binary_bt.feather")
    )


@pytest.mark.parametrize("engine", ["pint", "tempo2"])
def test_partim_loading_forwards_the_selected_engine(
    runtime, monkeypatch, tmp_path, engine
):
    config = _config(feather_path=tmp_path / "selected.feather")
    config = config.model_copy(
        update={"input": config.input.model_copy(update={"timing_engine": engine})}
    )
    calls = []

    def prepare(parfile, timfile, **kwargs):
        calls.append((parfile, timfile, kwargs))
        return runtime.spin_pulsar

    monkeypatch.setattr(SpinPulsar, "from_partim", prepare)
    assert load_spin_pulsar(config.input) is runtime.spin_pulsar
    assert calls == [
        (
            config.input.parfile,
            config.input.timfile,
            {
                "timing_engine": engine,
                "feather_path": tmp_path / "selected.feather",
                "allow_reduced_precision": True,
            },
        )
    ]


def test_feather_loading_does_not_preprocess(runtime, monkeypatch):
    config = _config(
        input=FeatherConfig(kind="feather", path=runtime.config.input.feather_path)
    )

    def unexpected_preprocessing(*args, **kwargs):
        pytest.fail("Feather input must not preprocess par/tim files")

    monkeypatch.setattr(SpinPulsar, "from_partim", unexpected_preprocessing)
    restored = load_spin_pulsar(config.input)
    np.testing.assert_array_equal(
        restored.state_time_s, runtime.spin_pulsar.state_time_s
    )
    np.testing.assert_array_equal(restored.pulsar.Mmat, runtime.spin_pulsar.pulsar.Mmat)


@pytest.fixture(scope="module")
def time_cut_runtime():
    from discovery.pulsar import Pulsar

    # The first two rows share a nonzero ECORR coefficient; later rows are
    # separate daily epochs. The SSB and physical clocks have distinct values.
    times = np.array([0.0, 0.2, 86400.0, 172800.0])
    pulsar = Pulsar()
    pulsar.name = "J1234+5678"
    pulsar.residuals = np.array([1.0, -2.0, 3.0, -4.0]) * 1.0e-6
    pulsar.toas = times + 100.0
    pulsar.toaerrs = np.full(times.size, 1.0e-6)
    pulsar.freqs = np.linspace(800.0, 1400.0, times.size)
    pulsar.pos = np.array([1.0, 0.0, 0.0])
    pulsar.Mmat = np.arange(times.size, dtype=float)[:, None]
    pulsar.fitpars = ("A1",)
    pulsar.flags = {"be": np.full(times.size, "A")}
    spin_pulsar = SpinPulsar(
        pulsar=pulsar,
        state_time_s=times,
        omega_ref_rad_s=100.0,
        timing_design_units=("1 / (Hz lsec)",),
    )
    return assemble_runtime(_config(input=None), spin_pulsar)


@pytest.fixture
def triangular_prior_runtime(time_cut_runtime, monkeypatch):
    """Unit likelihood with q,t ~ U(0,1) and C_xi = diag(q, t-q)."""
    payload = time_cut_runtime.config.model_dump()
    payload["physical"]["torque_noise"]["covariance"] = [
        ["q", "0"],
        ["0", "t - q"],
    ]
    specifications = payload["parameters"]
    specifications.pop("Q_c")
    specifications.pop("Q_xitot")
    specifications["tau"] = _parameter(value=1.0e5)
    for name in ("q", "t"):
        specifications[name] = _parameter("uniform", low=0.0, high=1.0)
    payload["sampler"]["reparameterization"] = {"parameter": "t", "lower": "q"}
    configured = assemble_runtime(
        RunConfig.model_validate(payload), time_cut_runtime.spin_pulsar
    )
    monkeypatch.setattr(
        configured.hybrid_model,
        "_log_likelihood_on_support",
        lambda parameters: jnp.asarray(0.0),
    )
    return configured


@pytest.fixture
def time_cut_config(tmp_path):
    payload = _config(feather_path=tmp_path / "binary_bt.feather").model_dump()
    payload["physical"]["initial_delta_lag"] = "scaled_stationary_marginalized"
    payload["parameters"].pop("delta_lag_0")
    payload["parameters"]["initial_lag_variance_multiplier"] = _parameter(value=100.0)
    # Make the GP contribution visible beside the microsecond measurement errors.
    payload["parameters"]["J1234+5678_dmGP_log10_A"] = _parameter(value=-10.0)
    return RunConfig.model_validate(payload)


@pytest.mark.parametrize(
    ("ignore_first_days", "expected_rows"),
    [
        (0.0, [0, 1, 2, 3]),
        (0.1 / 86400.0, [2, 3]),
        (2.0, [3]),
    ],
)
def test_time_cut_selects_complete_blocks_on_the_physical_clock(
    time_cut_runtime, ignore_first_days, expected_rows
):
    blocks = time_cut_runtime.hybrid_model.measurement_model.row_indices_by_block
    assert tuple(rows.tolist() for rows in blocks) == ([0, 1], [2], [3])

    selected = _select_unskipped_rows(
        time_cut_runtime, ignore_first_days=ignore_first_days
    )

    np.testing.assert_array_equal(selected, expected_rows)


def test_time_cut_subsets_aligned_rows_and_preserves_clock_offset(time_cut_runtime):
    pulsar = copy(time_cut_runtime.spin_pulsar.pulsar)
    pulsar.toaerrs = np.array([1.0, 2.0, 3.0, 4.0]) * 1.0e-6
    pulsar.flags = {
        **pulsar.flags,
        "row_id": np.array(["first", "second", "third", "fourth"]),
    }
    source = replace(time_cut_runtime.spin_pulsar, pulsar=pulsar)
    original_arrays = {
        name: getattr(pulsar, name).copy()
        for name in ("residuals", "toaerrs", "freqs", "Mmat", "toas")
    }
    original_flags = {name: values.copy() for name, values in pulsar.flags.items()}
    original_times = source.state_time_s.copy()
    rows = np.array([2, 3])

    retained = _subset_spin_pulsar(source, rows)

    assert isinstance(retained, SpinPulsar)
    assert retained is not source
    assert retained.pulsar is not source.pulsar
    assert retained.n_rows == 2
    for name in ("residuals", "toaerrs", "freqs", "Mmat"):
        np.testing.assert_array_equal(
            getattr(retained.pulsar, name), original_arrays[name][rows]
        )
    np.testing.assert_array_equal(retained.state_time_s, [0.0, 86400.0])
    np.testing.assert_array_equal(retained.pulsar.toas, [100.0, 86500.0])
    assert retained.pulsar.flags.keys() == original_flags.keys()
    for name, values in original_flags.items():
        np.testing.assert_array_equal(retained.pulsar.flags[name], values[rows])
        np.testing.assert_array_equal(source.pulsar.flags[name], values)
    assert retained.pulsar.name == source.pulsar.name
    assert retained.pulsar.fitpars == source.pulsar.fitpars
    assert retained.timing_design_units == source.timing_design_units
    assert retained.omega_ref_rad_s == source.omega_ref_rad_s
    np.testing.assert_array_equal(retained.pulsar.pos, source.pulsar.pos)
    for name, values in original_arrays.items():
        np.testing.assert_array_equal(getattr(source.pulsar, name), values)
    np.testing.assert_array_equal(source.state_time_s, original_times)


@pytest.mark.parametrize(
    ("ignore_first_days", "rows"),
    [(0.0, [0, 1, 2, 3]), (1.0, [2, 3])],
)
def test_build_runtime_time_cut_restarts_the_configured_initial_prior(
    time_cut_runtime, time_cut_config, monkeypatch, ignore_first_days, rows
):
    source = time_cut_runtime.spin_pulsar
    monkeypatch.setattr("psrspin.runtime.load_spin_pulsar", lambda input_config: source)
    payload = time_cut_config.model_dump()
    payload["input"]["ignore_first_days"] = ignore_first_days
    retained = build_runtime(RunConfig.model_validate(payload))

    np.testing.assert_array_equal(
        retained.spin_pulsar.pulsar.residuals, source.pulsar.residuals[rows]
    )
    origin_s = source.state_time_s[rows[0]]
    np.testing.assert_array_equal(
        retained.spin_pulsar.state_time_s, source.state_time_s[rows] - origin_s
    )
    np.testing.assert_array_equal(
        retained.spin_pulsar.pulsar.toas, source.pulsar.toas[rows] - origin_s
    )

    hybrid = retained.hybrid_model
    parameters = {**retained.registry.fixed_values, "tau": 1.0e5}
    dynamics = hybrid.physical_model.prepare_dynamics(
        {name: parameters[name] for name in hybrid.physical_parameter_names}
    )
    x_c = 1.0 / (1.0 + parameters["ratio"])
    x_s = 1.0 - x_c
    stationary_variance = (
        0.5
        * parameters["tau"]
        * (
            parameters["Q_c"]
            + (parameters["Q_xitot"] - parameters["Q_c"] * x_c**2) / x_s**2
        )
    )
    np.testing.assert_allclose(
        dynamics.P0,
        np.diag([0.0, 0.0, 100.0 * stationary_variance]),
        rtol=1.0e-14,
        atol=0.0,
    )
    assert retained.config.input.ignore_first_days == ignore_first_days


def test_build_runtime_time_cut_rebuilds_gp_on_the_retained_span(
    time_cut_runtime, time_cut_config, monkeypatch
):
    from discovery import const

    source = time_cut_runtime.spin_pulsar
    monkeypatch.setattr("psrspin.runtime.load_spin_pulsar", lambda input_config: source)
    payload = time_cut_config.model_dump()
    payload["input"]["ignore_first_days"] = 1.0
    config = RunConfig.model_validate(payload)
    retained = build_runtime(config)
    retained_linear = retained.hybrid_model.linear_design_model
    pulsar = retained.spin_pulsar.pulsar
    parameters = retained.registry.fixed_values

    # Discovery uses f_k = k / span, sin/cos order, and the 1400-MHz DM scale.
    span_s = np.ptp(pulsar.toas)
    assert span_s == 86400.0
    frequency_hz = 1.0 / span_s
    phase = 2.0 * np.pi * frequency_hz * pulsar.toas
    dm_scale = (1400.0 / pulsar.freqs) ** 2
    expected_design = np.column_stack(
        [dm_scale * np.sin(phase), dm_scale * np.cos(phase), pulsar.Mmat]
    )
    gamma = parameters["J1234+5678_dmGP_gamma"]
    log10_amplitude = parameters["J1234+5678_dmGP_log10_A"]
    # The first Fourier bin has df = f; each sine/cosine coefficient gets PSD*df.
    dm_variance = (
        10.0 ** (2.0 * log10_amplitude)
        / (12.0 * np.pi**2)
        * const.fyr ** (gamma - 3.0)
        * frequency_hz ** (-gamma)
        * frequency_hz
    )
    expected_covariance = np.diag([dm_variance, dm_variance, 1.0e-12])
    np.testing.assert_allclose(
        retained_linear.evaluate_design_matrix(parameters),
        expected_design,
        rtol=1.0e-14,
        atol=0.0,
    )
    np.testing.assert_allclose(
        retained_linear.evaluate_coefficient_covariance(parameters),
        expected_covariance,
        rtol=1.0e-14,
        atol=0.0,
    )
    assert retained_linear.gaussian_design_labels == ("A1",)
    assert retained_linear.gaussian_design_units == ("1 / (Hz lsec)",)


def test_build_runtime_time_cut_sampler_uses_the_final_hybrid_model(
    time_cut_runtime, time_cut_config, monkeypatch
):
    import numpyro.handlers as handlers

    source = time_cut_runtime.spin_pulsar
    monkeypatch.setattr("psrspin.runtime.load_spin_pulsar", lambda input_config: source)
    payload = time_cut_config.model_dump()
    payload["input"]["ignore_first_days"] = 1.0
    config = RunConfig.model_validate(payload)
    retained = build_runtime(config)
    full = assemble_runtime(config, source)
    sampled_values = {"tau": 1.0e5}
    parameters = {**retained.registry.fixed_values, **sampled_values}
    expected = retained.hybrid_model.log_likelihood(parameters)
    assert np.isfinite(expected)
    # This difference ensures a stale full-data closure would be detected below.
    assert abs(expected - full.hybrid_model.log_likelihood(parameters)) > 1.0e-3

    trace = handlers.trace(
        handlers.seed(
            handlers.substitute(
                retained.registry.make_numpyro_model(retained.hybrid_model),
                data=sampled_values,
            ),
            rng_seed=0,
        )
    ).get_trace()

    assert set(retained.registry.sampled_names) == set(sampled_values)
    np.testing.assert_allclose(
        trace["log_likelihood"]["fn"].log_factor,
        expected,
        rtol=1.0e-13,
        atol=1.0e-10,
    )


def test_runtime_assembles_the_exact_pint_discovery_hybrid_path(runtime):
    assert runtime.spin_pulsar.pulsar.name == "J1234+5678"
    assert runtime.hybrid_model.physical_model.N_STATES == 3
    assert runtime.hybrid_model.linear_design_model.gaussian_design_labels == ("A1",)
    assert runtime.registry.parameter_names == runtime.hybrid_model.parameter_names
    assert runtime.registry.sampled_names == ("tau",)
    assert runtime.hybrid_model.required_fixed_parameter_names == ("lag",)
    assert set(runtime.registry.owner_by_name.values()) == {
        "physical",
        "measurement",
        "linear_design",
    }


@pytest.mark.parametrize("backend", ["jax", "rust_callback", "rust_ffi"])
def test_runtime_selects_configured_whitening_backend(
    time_cut_runtime, monkeypatch, backend
):
    if backend != "jax":
        native = pytest.importorskip("psrspin_core")
        if backend == "rust_ffi" and not hasattr(native, "ffi_registrations"):
            pytest.skip("requires the native ffi feature")
    config = _config(input=None, backend={"whitening": backend})
    with jax.default_device(jax.devices("cpu")[0]):
        assembled = assemble_runtime(config, time_cut_runtime.spin_pulsar)
        parameters = {**assembled.registry.fixed_values, "tau": 1.0e5}
        expected = time_cut_runtime.hybrid_model.log_likelihood(parameters)

        if backend == "jax":
            import psrspin.hybrid as module

            target = "innovation_whiten"
        else:
            import psrspin.statespace.filtering.rust_whitening as module

            target = {
                "rust_callback": "make_whitener_callback",
                "rust_ffi": "make_whitener_ffi",
            }[backend]
        selected = getattr(module, target)
        calls = []

        def record_call(*args, **kwargs):
            calls.append(target)
            return selected(*args, **kwargs)

        monkeypatch.setattr(module, target, record_call)
        actual = jax.jit(assembled.hybrid_model.log_likelihood)(parameters)
        np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-10)

    assert assembled.hybrid_model.whitening_backend == backend
    assert calls
    assert assembled.registry.parameter_names == time_cut_runtime.registry.parameter_names


@pytest.mark.parametrize(
    "external_name, exchange_name",
    [("external_power", "exchange_power"), ("E", "I")],
)
def test_runtime_compiles_correlated_covariance_with_declared_names(
    runtime, external_name, exchange_name
):
    payload = runtime.config.model_dump()
    payload["input"] = None
    payload["parameters"].pop("Q_c")
    payload["parameters"].pop("Q_xitot")
    payload["parameters"][external_name] = _parameter(
        "log_uniform", low=1.0e-29, high=1.0e-25
    )
    payload["parameters"][exchange_name] = _parameter(value=1.0e-27)
    payload["physical"]["torque_noise"]["covariance"] = [
        [f"{external_name} + {exchange_name}", f"-{exchange_name}"],
        [f"0 - {exchange_name}", exchange_name],
    ]
    config = RunConfig.model_validate(payload)
    round_trip = RunConfig.model_validate(tomllib.loads(resolved_config_toml(config)))
    assert round_trip == config
    configured = assemble_runtime(round_trip, runtime.spin_pulsar)
    physical_model = configured.hybrid_model.physical_model
    parameters = configured.registry.fixed_values | {
        "tau": 1.0e5,
        external_name: 3.0e-27,
    }

    assert physical_model.torque_noise_param_names == tuple(
        sorted((external_name, exchange_name))
    )
    assert set(configured.registry.sampled_names) == {"tau", external_name}
    for name in (external_name, exchange_name):
        assert configured.registry.owner_by_name[name] == "physical"
    np.testing.assert_allclose(
        physical_model.eval_torque_cov(
            *(parameters[name] for name in physical_model.torque_noise_param_names)
        ),
        1.0e-27 * np.array([[4.0, -1.0], [-1.0, 1.0]]),
        rtol=1.0e-14,
        atol=0.0,
    )
    assert physical_model.torque_covariance_is_valid(parameters)
    assert np.isfinite(configured.hybrid_model.log_likelihood(parameters))


def test_measurement_patterns_preserve_exact_registry_and_likelihood(runtime):
    payload = runtime.config.model_dump()
    payload["input"] = None
    payload["measurement"]["parameters"]["*_efac"] = _parameter(
        "log_uniform", low=0.5, high=2.0
    )
    config = RunConfig.model_validate(payload)
    original = config.model_dump()
    patterned = assemble_runtime(config, runtime.spin_pulsar)
    assert config.model_dump() == original
    repeated = assemble_runtime(config, runtime.spin_pulsar)
    assert repeated.registry.entries == patterned.registry.entries
    assert config.model_dump() == original
    payload["measurement"]["parameters"] = {
        f"J1234+5678_{backend}_{suffix}": declaration
        for backend in ("A", "B")
        for suffix, declaration in (
            ("efac", _parameter("log_uniform", low=0.5, high=2.0)),
            ("log10_t2equad", _parameter(value=-7.0)),
        )
    }
    payload["measurement"]["parameters"].update(
        {
            f"J1234+5678_be_{backend}_log10_ecorr": _parameter(value=-7.0)
            for backend in ("A", "B")
        }
    )
    exact = assemble_runtime(RunConfig.model_validate(payload), runtime.spin_pulsar)

    assert patterned.registry.entries == exact.registry.entries
    assert patterned.registry.parameter_names == patterned.hybrid_model.parameter_names
    assert set(patterned.registry.sampled_names) == {
        "tau",
        "J1234+5678_A_efac",
        "J1234+5678_B_efac",
    }
    assert set(patterned.config.measurement.parameters) == {
        "*_efac",
        "*_log10_t2equad",
        "*_log10_ecorr",
    }
    parameters = {
        **patterned.registry.fixed_values,
        "tau": 1.0e5,
        "J1234+5678_A_efac": 1.2,
        "J1234+5678_B_efac": 0.8,
    }
    expected = exact.hybrid_model.log_likelihood(parameters)
    assert np.isfinite(expected)
    for value in (
        patterned.hybrid_model.log_likelihood(parameters),
        jax.jit(patterned.hybrid_model.log_likelihood)(parameters),
    ):
        np.testing.assert_allclose(value, expected, rtol=1.0e-12, atol=1.0e-12)


def test_runtime_rejects_duplicate_top_level_measurement_declaration(runtime):
    payload = runtime.config.model_dump()
    name = "J1234+5678_A_efac"
    payload["parameters"][name] = _parameter(value=1.0)

    with pytest.raises(ValueError, match="overlap.*top-level and measurement") as error:
        assemble_runtime(RunConfig.model_validate(payload), runtime.spin_pulsar)

    assert name in str(error.value)


@pytest.mark.parametrize("name", ["Q_xitot", "J1234+5678_dmGP_gamma"])
def test_runtime_never_expands_measurement_patterns_to_other_owners(runtime, name):
    payload = runtime.config.model_dump()
    payload["parameters"].pop(name)
    # A catch-all covers every measurement coordinate, but must not fill a
    # missing physical or linear-GP declaration.
    payload["measurement"]["parameters"] = {"*": _parameter(value=1.0)}

    with pytest.raises(ValueError, match="missing") as error:
        assemble_runtime(RunConfig.model_validate(payload), runtime.spin_pulsar)

    assert name in str(error.value)


@pytest.mark.parametrize(
    ("equad_convention", "expected_diagonal_us2"),
    [
        ("t2equad", [8.0, 26.0, 13.0]),
        ("tnequad", [5.0, 101.0, 10.0]),
    ],
)
def test_runtime_uses_configured_equad_convention_in_measurement_blocks(
    runtime, equad_convention, expected_diagonal_us2
):
    payload = runtime.config.model_dump()
    payload["input"] = None
    payload["measurement"]["equad_convention"] = equad_convention
    declarations = payload["measurement"]["parameters"]
    declarations.pop("*_efac")
    declarations.pop("*_log10_t2equad")
    for backend, efac, log10_equad in (("A", 2.0, -6.0), ("B", 0.5, -5.0)):
        prefix = f"J1234+5678_{backend}"
        declarations[f"{prefix}_efac"] = _parameter(value=efac)
        declarations[f"{prefix}_log10_{equad_convention}"] = _parameter(
            value=log10_equad
        )
    config = RunConfig.model_validate(payload)
    assembled = assemble_runtime(config, runtime.spin_pulsar)
    measurement = assembled.hybrid_model.measurement_model
    parameters = {
        name: assembled.registry.fixed_values[name]
        for name in measurement.parameter_names
    }

    assert tuple(rows.tolist() for rows in measurement.row_indices_by_block) == (
        [0],
        [1],
        [2],
    )
    assert all(
        assembled.registry.owner_by_name[name] == "measurement"
        for name in measurement.parameter_names
    )
    # Sorted nominal errors are [1, 2, 1.5] us with backends [A, B, A].
    # Every row is a singleton ECORR epoch, adding (0.1 us)^2 to the variance.
    expected_variance_s2 = (np.asarray(expected_diagonal_us2) + 0.01) * 1.0e-12
    eager = measurement.evaluate(parameters, n_states=3).R_padded
    compiled = jax.jit(lambda theta: measurement.evaluate(theta, n_states=3).R_padded)(
        parameters
    )
    for covariance in (eager, compiled):
        np.testing.assert_allclose(
            covariance[:, 0, 0], expected_variance_s2, rtol=1.0e-14, atol=0.0
        )


@pytest.mark.parametrize("coordinates", ["phic_omgc_omgs", "phic_omgc_xsdlag"])
def test_runtime_assembles_marginalized_physical_modes(runtime, coordinates):
    parameters = dict(runtime.config.parameters)
    marginalized_names = {
        "delta_phic_0",
        "delta_omgc_0",
        "delta_omgc_dot",
        "delta_lag_0",
    }
    for name in marginalized_names:
        parameters.pop(name)
    if coordinates == "phic_omgc_xsdlag":
        parameters.pop("lag")
    config = _config(
        input=None,
        physical={
            "kind": "two_component",
            "torque_noise": runtime.config.physical.torque_noise,
            "state_coordinates": coordinates,
            "initial_delta_lag": "stationary_marginalized",
            "phase_spin_spindown": "improper_flat_marginalized",
        },
        parameters=parameters,
    )

    assembled = assemble_runtime(config, runtime.spin_pulsar)
    physical_model = assembled.hybrid_model.physical_model

    assert physical_model.state_coordinates == coordinates
    assert physical_model.marginalize_initial_delta_lag
    assert physical_model.marginalize_phase_spin_spindown
    assert marginalized_names.isdisjoint(assembled.hybrid_model.parameter_names)
    assert marginalized_names.isdisjoint(assembled.registry.parameter_names)
    assert assembled.registry.parameter_names == assembled.hybrid_model.parameter_names


def test_runtime_rejects_lag_in_scaled_departure_coordinates(runtime):
    payload = runtime.config.model_dump()
    payload["physical"]["state_coordinates"] = "phic_omgc_xsdlag"
    with pytest.raises(ValueError, match=r"unknown=\['lag'\]"):
        assemble_runtime(RunConfig.model_validate(payload), runtime.spin_pulsar)


@pytest.mark.parametrize("flat_timing", [False, True])
@pytest.mark.parametrize(
    "initial_lag",
    ["explicit_parameter", "stationary_marginalized", "scaled_stationary_marginalized"],
)
def test_runtime_coordinates_preserve_hybrid_likelihood_and_gradient(
    runtime, flat_timing, initial_lag
):
    results = []
    for coordinates in ("phic_omgc_omgs", "phic_omgc_xsdlag"):
        payload = runtime.config.model_dump()
        payload["physical"]["state_coordinates"] = coordinates
        payload["physical"]["initial_delta_lag"] = initial_lag
        if coordinates == "phic_omgc_xsdlag":
            payload["parameters"].pop("lag")
        if initial_lag != "explicit_parameter":
            payload["parameters"].pop("delta_lag_0")
        else:
            payload["parameters"]["delta_lag_0"] = _parameter(value=1.0e-9)
        if initial_lag == "scaled_stationary_marginalized":
            payload["parameters"]["initial_lag_variance_multiplier"] = _parameter(
                value=100.0
            )
        if flat_timing:
            payload["physical"]["phase_spin_spindown"] = "improper_flat_marginalized"
            for name in ("delta_phic_0", "delta_omgc_0", "delta_omgc_dot"):
                payload["parameters"].pop(name)
        assembled = assemble_runtime(
            RunConfig.model_validate(payload), runtime.spin_pulsar
        )
        parameters = {**assembled.registry.fixed_values, "tau": 1.0e5}

        def loglike(theta):
            # Log coordinates compare derivatives of the four positive physical
            # scales without allowing their different units to hide discrepancies.
            return assembled.hybrid_model.log_likelihood(
                {
                    **parameters,
                    "tau": jnp.exp(theta[0]),
                    "ratio": jnp.exp(theta[1]),
                    "Q_xitot": jnp.exp(theta[2]),
                    "Q_c": jnp.exp(theta[3]),
                }
            )

        theta = jnp.array(
            [
                np.log(parameters["tau"]),
                np.log(parameters["ratio"]),
                np.log(parameters["Q_xitot"]),
                np.log(parameters["Q_c"]),
            ]
        )
        value, gradient = jax.jit(jax.value_and_grad(loglike))(theta)
        assert np.isfinite(value)
        assert np.all(np.isfinite(gradient))
        results.append((value, gradient))

    np.testing.assert_allclose(results[1][0], results[0][0], rtol=0.0, atol=2.0e-9)
    np.testing.assert_allclose(results[1][1], results[0][1], rtol=1.0e-7, atol=1.0e-8)


def test_runtime_assembles_one_component_flat_marginalization(runtime):
    parameters = dict(runtime.config.parameters)
    for name in (
        "tau",
        "lag",
        "ratio",
        "Q_xitot",
        "Q_c",
        "delta_phic_0",
        "delta_omgc_0",
        "delta_omgc_dot",
        "delta_lag_0",
    ):
        parameters.pop(name)
    parameters["Qc"] = _parameter(value=1.0e-26)
    config = _config(
        input=None,
        physical={
            "kind": "one_component",
            "phase_spin_spindown": "improper_flat_marginalized",
        },
        parameters=parameters,
    )

    assembled = assemble_runtime(config, runtime.spin_pulsar)
    physical_model = assembled.hybrid_model.physical_model

    assert physical_model.N_STATES == 2
    assert physical_model.marginalize_phase_spin_spindown
    assert physical_model.flat_parameter_names == (
        "delta_phic_0",
        "delta_omgc_0",
        "delta_omgc_dot",
    )
    assert assembled.hybrid_model.physical_parameter_names == ("Qc",)
    assert assembled.registry.parameter_names == assembled.hybrid_model.parameter_names


def test_runtime_components_are_shallow_frozen_identity_objects(runtime):
    assert tuple(field.name for field in fields(runtime)) == (
        "config",
        "spin_pulsar",
        "hybrid_model",
        "registry",
    )
    assert runtime != replace(runtime)
    with pytest.raises(FrozenInstanceError):
        runtime.spin_pulsar = runtime.spin_pulsar


def test_inputless_config_assembles_an_explicit_in_memory_dataset(runtime):
    config = runtime.config.model_copy(update={"input": None})

    assembled = assemble_runtime(config, runtime.spin_pulsar)

    assert assembled.config.input is None
    assert assembled.spin_pulsar is runtime.spin_pulsar


def test_building_runtime_requires_configured_input():
    with pytest.raises(ValueError, match=r"config\.input.*assemble_runtime"):
        build_runtime(_config(input=None))


@pytest.mark.parametrize(
    ("initial_delta_lag", "multiplier"),
    [
        ("explicit_parameter", None),
        ("stationary_marginalized", None),
        ("scaled_stationary_marginalized", _parameter(value=1.0)),
        ("scaled_stationary_marginalized", _parameter(value=100.0)),
        (
            "scaled_stationary_marginalized",
            _parameter("log_uniform", low=1.0, high=1.0e4),
        ),
    ],
    ids=("explicit", "stationary", "scaled-one", "scaled-hundred", "scaled-sampled"),
)
@pytest.mark.parametrize("coordinates", ["phic_omgc_omgs", "phic_omgc_xsdlag"])
def test_runtime_hybrid_model_and_shared_sampler_model_are_finite(
    runtime, initial_delta_lag, multiplier, coordinates
):
    name = "initial_lag_variance_multiplier"
    payload = runtime.config.model_dump()
    payload["input"] = None
    payload["physical"]["initial_delta_lag"] = initial_delta_lag
    payload["physical"]["state_coordinates"] = coordinates
    expected_physical_names = set(runtime.hybrid_model.physical_parameter_names)
    if coordinates == "phic_omgc_xsdlag":
        payload["parameters"].pop("lag")
        expected_physical_names.remove("lag")
    if initial_delta_lag != "explicit_parameter":
        payload["parameters"].pop("delta_lag_0")
        expected_physical_names.remove("delta_lag_0")
    if multiplier is not None:
        payload["parameters"][name] = multiplier
        expected_physical_names.add(name)
    assembled = assemble_runtime(RunConfig.model_validate(payload), runtime.spin_pulsar)
    hybrid = assembled.hybrid_model

    assert hybrid.physical_model.initial_delta_lag == initial_delta_lag
    assert hybrid.physical_model.state_coordinates == coordinates
    assert set(hybrid.physical_parameter_names) == expected_physical_names
    assert assembled.registry.parameter_names == hybrid.parameter_names
    assert (name in hybrid.parameter_domains) == (multiplier is not None)
    for parameter, domain in hybrid.measurement_model.parameter_domains.items():
        assert hybrid.parameter_domains[parameter] == domain
    if multiplier is not None:
        assert assembled.registry.owner_by_name[name] == "physical"

    sampled_values = {"tau": 1.0e5}
    if multiplier is not None:
        if multiplier["kind"] == "fixed":
            assert assembled.registry.fixed_values[name] == multiplier["value"]
        else:
            sampled_values[name] = 100.0
            assert name not in assembled.registry.fixed_values
    assert set(assembled.registry.sampled_names) == set(sampled_values)
    parameters = {**assembled.registry.fixed_values, **sampled_values}
    eager = hybrid.log_likelihood(parameters)
    compiled = jax.jit(hybrid.log_likelihood)(parameters)
    np.testing.assert_allclose(compiled, eager)
    assert np.isfinite(np.asarray(eager))

    import numpyro.handlers as handlers

    trace = handlers.trace(
        handlers.seed(
            handlers.substitute(
                assembled.registry.make_numpyro_model(assembled.hybrid_model),
                data=sampled_values,
            ),
            rng_seed=0,
        )
    ).get_trace()
    assert {key for key, site in trace.items() if site["type"] == "sample"} == {
        *sampled_values,
        "log_likelihood",
    }
    np.testing.assert_allclose(trace["log_likelihood"]["fn"].log_factor, eager)

    if name in sampled_values:
        value, derivative = jax.value_and_grad(
            lambda scale: hybrid.log_likelihood({**parameters, name: scale})
        )(sampled_values[name])
        np.testing.assert_allclose(value, eager)
        assert np.isfinite(derivative)
        assert derivative != 0.0


@pytest.mark.parametrize(
    "specification",
    [
        _parameter(value=-1.0),
        _parameter("uniform", low=-1.0, high=100.0),
    ],
    ids=("fixed", "sampled"),
)
def test_runtime_rejects_negative_initial_lag_variance_support(runtime, specification):
    payload = runtime.config.model_dump()
    payload["physical"]["initial_delta_lag"] = "scaled_stationary_marginalized"
    payload["parameters"].pop("delta_lag_0")
    payload["parameters"]["initial_lag_variance_multiplier"] = specification
    config = RunConfig.model_validate(payload)

    with pytest.raises(
        ValueError,
        match=r"initial_lag_variance_multiplier requires its prior support to be >= 0\.0",
    ):
        assemble_runtime(config, runtime.spin_pulsar)


def test_runtime_reports_exact_missing_configuration_parameter(tmp_path):
    config = _config(feather_path=tmp_path / "binary_bt.feather")
    parameters = dict(config.parameters)
    parameters.pop("delta_lag_0")
    with pytest.raises(ValueError, match="missing=.*delta_lag_0"):
        build_runtime(config.model_copy(update={"parameters": parameters}))


def test_runtime_rejects_sampling_the_unidentifiable_equilibrium_lag(tmp_path):
    config = _config(feather_path=tmp_path / "binary_bt.feather")
    parameters = dict(config.parameters)
    parameters["lag"] = UniformParameterSpec(low=-1.0e-3, high=1.0e-3)

    with pytest.raises(ValueError, match=r"unidentifiable.*lag.*fixed"):
        build_runtime(config.model_copy(update={"parameters": parameters}))


def test_sampling_bounds_preserve_triangular_joint_prior(triangular_prior_runtime):
    utils = pytest.importorskip("numpyro.infer.util")
    runtime = triangular_prior_runtime
    registry = runtime.registry
    original_entries = registry.entries
    model = registry.make_numpyro_model(
        runtime.hybrid_model,
        reparameterization=runtime.config.sampler.reparameterization,
    )

    def log_density(point):
        return utils.log_density(model, (), {}, {"q": point[0], "t": point[1]})[0]

    points = jnp.array([[0.0, 0.0], [0.25, 0.75], [0.5, 0.8], [0.99, 0.995]])
    np.testing.assert_allclose(jax.jit(jax.vmap(log_density))(points), 0.0, atol=1e-14)
    np.testing.assert_allclose(
        jax.jit(jax.vmap(jax.grad(log_density)))(points), 0.0, atol=1e-13
    )
    _, trace = utils.log_density(model, (), {}, {"q": 0.25, "t": 0.75})
    assert trace["__psrspin_sampling_bounds"]["fn"].log_factor == pytest.approx(
        np.log(0.75), abs=1e-14
    )
    assert registry.entries == original_entries
    assert model._psrspin_sampled_param_names == registry.sampled_names

    # Integrate in t = q + (1-q)u coordinates, including the Jacobian 1-q.
    nodes, weights = np.polynomial.legendre.leggauss(8)
    nodes, weights = (nodes + 1.0) / 2.0, weights / 2.0
    q, u = np.meshgrid(nodes, nodes, indexing="ij")
    points = jnp.asarray(np.stack((q, q + (1.0 - q) * u), axis=-1).reshape(-1, 2))
    density = np.exp(np.asarray(jax.jit(jax.vmap(log_density))(points))).reshape(q.shape)
    mass = weights[:, None] * weights[None, :] * density * (1.0 - q)
    assert mass.sum() == pytest.approx(0.5, abs=1e-14)
    assert (mass * q).sum() / mass.sum() == pytest.approx(1.0 / 3.0, abs=1e-14)


def test_sampling_bounds_numpyro_transform_has_correct_jacobian(
    triangular_prior_runtime,
):
    utils = pytest.importorskip("numpyro.infer.util")
    runtime = triangular_prior_runtime
    model = runtime.registry.make_numpyro_model(
        runtime.hybrid_model,
        reparameterization=runtime.config.sampler.reparameterization,
    )

    def potential(point):
        return utils.potential_energy(model, (), {}, {"q": point[0], "t": point[1]})

    def expected_potential(point):
        # q = sigmoid(z_q), t = q + (1-q)sigmoid(z_t); unnormalized density is 1.
        q, u = jax.nn.sigmoid(point)
        return -jnp.log(q * (1.0 - q) ** 2 * u * (1.0 - u))

    point = jnp.array([-1.0, 0.7])
    np.testing.assert_allclose(
        jax.jit(potential)(point), expected_potential(point), atol=1e-14
    )
    np.testing.assert_allclose(
        jax.grad(potential)(point), jax.grad(expected_potential)(point), atol=1e-14
    )


@pytest.mark.parametrize("lower", ["q", "0"], ids=("exact-bound", "loose-bound"))
def test_sampling_bounds_reject_empty_intervals_and_keep_covariance_guard(
    triangular_prior_runtime, lower
):
    utils = pytest.importorskip("numpyro.infer.util")
    runtime = triangular_prior_runtime
    specifications = {
        entry.name: entry.specification for entry in runtime.registry.entries
    }
    specifications["q"] = UniformParameterSpec(low=0.0, high=2.0)
    registry = ParameterRegistry.from_hybrid_model(runtime.hybrid_model, specifications)
    model = registry.make_numpyro_model(
        runtime.hybrid_model,
        reparameterization=SamplingBoundsConfig(parameter="t", lower=lower),
    )

    def log_density(point):
        return utils.log_density(model, (), {}, {"q": point[0], "t": point[1]})[0]

    points = jnp.array([[0.25, 0.75], [1.0, 0.5], [1.2, 0.5]])
    values = jax.jit(jax.vmap(log_density))(points)
    assert values[0] == pytest.approx(-np.log(2.0), abs=1e-14)
    assert np.isneginf(values[1:]).all()
    assert np.isfinite(jax.jit(jax.vmap(jax.grad(log_density)))(points)).all()

    _, trace = utils.log_density(model, (), {}, {"q": 1.2, "t": 0.5})
    expected_factor = -np.inf if lower == "q" else 0.0
    assert trace["__psrspin_sampling_bounds"]["fn"].log_factor == expected_factor


@pytest.mark.parametrize(
    "bounds",
    [
        {"parameter": "Q_xitot", "lower": "Q_c / (1 + ratio)**2"},
        {"parameter": "Q_c", "upper": "Q_xitot * (1 + ratio)**2"},
    ],
    ids=("total-lower-bound", "crust-upper-bound"),
)
def test_sampling_bounds_preserve_ratio_dependent_timing_density(
    time_cut_runtime, bounds
):
    utils = pytest.importorskip("numpyro.infer.util")
    payload = time_cut_runtime.config.model_dump()
    specifications = payload["parameters"]
    specifications["tau"] = _parameter(value=1.0e5)
    for name in ("Q_c", "Q_xitot"):
        specifications[name] = _parameter("log_uniform", low=1.0e-30, high=1.0e-25)
    specifications["ratio"] = _parameter("log_uniform", low=0.01, high=100.0)
    payload["sampler"]["reparameterization"] = bounds
    runtime = assemble_runtime(
        RunConfig.model_validate(payload), time_cut_runtime.spin_pulsar
    )
    raw_model = runtime.registry.make_numpyro_model(runtime.hybrid_model)
    bounded_model = runtime.registry.make_numpyro_model(
        runtime.hybrid_model,
        reparameterization=runtime.config.sampler.reparameterization,
    )

    def difference(log_parameters):
        crust, ratio, total = jnp.exp(log_parameters)
        parameters = {"Q_c": crust, "ratio": ratio, "Q_xitot": total}
        raw, _ = utils.log_density(raw_model, (), {}, parameters)
        bounded, _ = utils.log_density(bounded_model, (), {}, parameters)
        return bounded - raw

    # Include both active expression bounds and intervals limited by the base prior.
    points = jnp.log(jnp.array([
        [1.0e-27, 1.0, 5.0e-27],
        [1.0e-30, 10.0, 5.0e-29],
        [9.0e-26, 0.02, 9.5e-26],
    ]))
    np.testing.assert_allclose(jax.jit(jax.vmap(difference))(points), 0.0, atol=2e-12)
    np.testing.assert_allclose(
        jax.jit(jax.vmap(jax.grad(difference)))(points), 0.0, atol=2e-12
    )
    _, trace = utils.log_density(
        bounded_model, (), {}, {"Q_c": 1.0e-27, "ratio": 1.0, "Q_xitot": 5.0e-27}
    )
    sampled_names = [
        name
        for name, site in trace.items()
        if site["type"] == "sample" and not site["is_observed"]
    ]
    assert sampled_names[-1] == bounds["parameter"]
    assert bounded_model._psrspin_sampled_param_names == runtime.registry.sampled_names


@pytest.mark.parametrize(
    "bounds, error, message",
    [
        ({"parameter": "tau", "lower": "q"}, ValueError, "fixed parameter tau"),
        ({"parameter": "missing", "lower": "q"}, KeyError, "missing"),
        ({"parameter": "t", "lower": "unknown"}, ValueError, "undeclared parameters"),
        ({"parameter": "t", "lower": "t / 2"}, ValueError, "cannot depend on itself"),
    ],
    ids=("fixed", "unknown-target", "unknown-parent", "self-dependent"),
)
def test_sampling_bounds_invalid_declarations_fail_during_setup(
    triangular_prior_runtime, bounds, error, message
):
    runtime = triangular_prior_runtime
    with pytest.raises(error, match=message):
        runtime.registry.make_numpyro_model(
            runtime.hybrid_model,
            reparameterization=SamplingBoundsConfig(**bounds),
        )


def test_sampling_bounds_runtime_uses_and_persists_configured_interval(
    triangular_prior_runtime, monkeypatch, tmp_path
):
    utils = pytest.importorskip("numpyro.infer.util")
    runtime = triangular_prior_runtime

    def fake_nuts(model, **kwargs):
        density, trace = utils.log_density(model, (), {}, {"q": 0.25, "t": 0.75})
        assert trace["t"]["fn"].low == 0.25
        assert trace["__psrspin_sampling_bounds"]["fn"].log_factor == pytest.approx(
            np.log(0.75)
        )
        assert density == pytest.approx(0.0, abs=1e-14)
        idata = az.from_dict(
            posterior={"q": np.array([[0.25, 0.5]]), "t": np.array([[0.75, 0.8]])}
        )
        idata.attrs.update(chain_method="sequential", num_chains=1, local_device_count=1)
        return idata

    monkeypatch.setattr("psrspin.runtime.run_numpyro_model_nuts", fake_nuts)
    config = runtime.config.model_copy(
        update={
            "output": runtime.config.output.model_copy(update={"directory": tmp_path})
        }
    )
    run_configured_runtime(replace(runtime, config=config), progress_bar=False)

    saved = load_run_config(tmp_path / "resolved_config.toml")
    assert saved.sampler.reparameterization == config.sampler.reparameterization
    assert saved.parameters == config.parameters
    assert set(az.from_netcdf(tmp_path / "samples.nc").posterior.data_vars) == {"q", "t"}


@pytest.mark.sampler_slow
def test_sampling_bounds_nuts_recovers_triangular_joint_prior(
    triangular_prior_runtime, tmp_path
):
    runtime = triangular_prior_runtime
    sampler = runtime.config.sampler.model_copy(
        update={
            "seed": 918,
            "num_warmup": 400,
            "num_samples_per_chain": 800,
            "num_chains": 2,
            "chain_method": "sequential",
            "target_accept": 0.95,
            "checkpoint_every": 800,
        }
    )
    config = runtime.config.model_copy(
        update={
            "sampler": sampler,
            "output": runtime.config.output.model_copy(update={"directory": tmp_path}),
        }
    )
    idata = run_configured_runtime(replace(runtime, config=config), progress_bar=False)

    assert set(idata.posterior.data_vars) == {"q", "t"}
    q, t = np.asarray(idata.posterior["q"]), np.asarray(idata.posterior["t"])
    assert q.shape == t.shape == (2, 800)
    assert np.all((0.0 <= q) & (q <= t) & (t <= 1.0))
    assert np.mean(q) == pytest.approx(1.0 / 3.0, abs=0.04)
    assert np.mean(t) == pytest.approx(2.0 / 3.0, abs=0.04)
    assert not np.asarray(idata.sample_stats["diverging"]).any()
    assert np.isfinite(np.asarray(idata.sample_stats["lp"])).all()
    diagnostics = json.loads((tmp_path / "sampler_diagnostics.json").read_text())
    assert diagnostics["r_hat_max"] < 1.05


def _fake_nuts(model_fn, **kwargs):
    assert model_fn._psrspin_sampled_param_names == ("tau",)
    assert "init_values" not in kwargs
    assert "init_params" not in kwargs
    idata = az.from_dict(
        posterior={"tau": np.array([[8.0e4, 1.2e5]])},
        sample_stats={
            "lp": np.array([[-2.0, -1.0]]),
            "acceptance_rate": np.array([[0.8, 0.9]]),
            "diverging": np.array([[0, 0]]),
            "n_steps": np.array([[3, 4]]),
        },
    )
    idata.attrs.update(
        {"chain_method": "sequential", "num_chains": 1, "local_device_count": 1}
    )
    return idata


def test_multichain_runtime_uses_chain_specific_default_initialization(
    monkeypatch, tmp_path
):
    calls = {}

    def fake_nuts(_model, **kwargs):
        calls.update(kwargs)
        idata = az.from_dict(
            posterior={"tau": np.array([[1.0e5, 1.1e5], [2.0e5, 2.1e5]])},
            sample_stats={
                "lp": np.array([[-1.0, -1.0], [-1.0, -1.0]]),
                "acceptance_rate": np.array([[0.9, 0.9], [0.9, 0.9]]),
                "diverging": np.array([[0, 0], [0, 0]]),
                "n_steps": np.array([[3, 3], [3, 3]]),
            },
        )
        idata.attrs.update(
            {
                "chain_method": "sequential",
                "num_chains": 2,
                "local_device_count": 1,
            }
        )
        return idata

    monkeypatch.setattr("psrspin.runtime.run_numpyro_model_nuts", fake_nuts)
    config = _config(
        feather_path=tmp_path / "binary_bt.feather",
        output={"directory": tmp_path / "multichain"},
        sampler={
            "backend": "nuts",
            "seed": 5,
            "num_warmup": 2,
            "num_samples_per_chain": 2,
            "num_chains": 2,
            "chain_method": "sequential",
            "target_accept": 0.9,
            "checkpoint_every": 1,
        },
    )
    run_configured_runtime(build_runtime(config), progress_bar=False)

    assert "init_values" not in calls
    assert "init_params" not in calls
    assert calls["checkpoint_path"] == (config.output.directory / "nuts_checkpoint.pkl")
    assert calls["checkpoint_every"] == config.sampler.checkpoint_every


@pytest.mark.parametrize("input_kind", ["partim", "feather"])
@pytest.mark.parametrize("ignore_first_days", [0.0, 0.05])
def test_nuts_runtime_persists_full_feather_and_replays_cut_once(
    monkeypatch, tmp_path, caplog, input_kind, ignore_first_days
):
    monkeypatch.setattr("psrspin.runtime.run_numpyro_model_nuts", _fake_nuts)
    monkeypatch.chdir(tmp_path)
    config = _config(
        feather_path=tmp_path / "binary_bt.feather",
        output={"directory": tmp_path / "run"},
    )
    if input_kind == "feather":
        load_spin_pulsar(config.input)
        source = FeatherConfig(kind="feather", path=config.input.feather_path)
    else:
        source = config.input
    config = config.model_copy(
        update={
            "input": source.model_copy(update={"ignore_first_days": ignore_first_days})
        }
    )
    runtime = build_runtime(config)
    source_bytes = (tmp_path / "binary_bt.feather").read_bytes()

    with caplog.at_level("INFO", logger="psrspin.runtime"):
        idata = run_configured_runtime(runtime, progress_bar=False)
    output = runtime.config.output.directory

    assert set(path.name for path in output.iterdir()) == {
        "inputs",
        "resolved_config.toml",
        "sampler_diagnostics.json",
        "samples.nc",
    }
    expected_inputs = {"binary_bt.feather"}
    if input_kind == "partim":
        expected_inputs.update({"binary_bt.par", "binary_bt.tim"})
    assert set(path.name for path in (output / "inputs").iterdir()) == expected_inputs
    assert "Discovery revision=e981c0c607f6d8563e8801f3ccf83cb14e557d12" in (
        caplog.text
    )
    assert f"TOAs={runtime.spin_pulsar.n_rows}" in caplog.text
    assert "measurement blocks=" in caplog.text
    assert "maximum block spans:" in caplog.text
    persisted_config = tomllib.loads((output / "resolved_config.toml").read_text())
    assert persisted_config["schema_version"] == 3
    assert persisted_config["input"] == {
        "kind": "feather",
        "path": "inputs/binary_bt.feather",
        "ignore_first_days": ignore_first_days,
    }
    assert persisted_config["output"]["directory"] == "."

    replay_config = load_run_config(output / "resolved_config.toml")
    assert isinstance(replay_config.input, FeatherConfig)
    assert replay_config.input.path == (output / "inputs/binary_bt.feather").resolve()
    assert replay_config.output.directory == output.resolve()
    assert replay_config.model_dump(exclude={"input", "output"}) == (
        runtime.config.model_dump(exclude={"input", "output"})
    )
    assert replay_config.input.path.read_bytes() == source_bytes
    if input_kind == "partim":
        for suffix in ("par", "tim"):
            assert (output / f"inputs/binary_bt.{suffix}").read_bytes() == (
                PINT_DATA / f"binary_bt.{suffix}"
            ).read_bytes()

    def unexpected_preprocessing(*args, **kwargs):
        pytest.fail("Saved Feather replay must not invoke a timing engine")

    monkeypatch.setattr(SpinPulsar, "from_partim", unexpected_preprocessing)
    replay = build_runtime(replay_config)
    assert SpinPulsar.from_feather(replay_config.input.path).n_rows == 3
    assert replay.spin_pulsar.n_rows == (3 if ignore_first_days == 0.0 else 2)
    np.testing.assert_array_equal(
        replay.spin_pulsar.state_time_s, runtime.spin_pulsar.state_time_s
    )
    for name in ("toas", "residuals", "toaerrs", "freqs", "Mmat"):
        np.testing.assert_array_equal(
            getattr(replay.spin_pulsar.pulsar, name),
            getattr(runtime.spin_pulsar.pulsar, name),
        )
    assert not any(name.startswith("psrspin_") for name in idata.attrs)
    reloaded = az.from_netcdf(output / "samples.nc")
    assert not any(name.startswith("psrspin_") for name in reloaded.attrs)

    diagnostics = json.loads((output / "sampler_diagnostics.json").read_text())
    assert diagnostics["backend"] == "nuts"
    assert diagnostics["chain_method"] == "sequential"
    assert diagnostics["num_chains"] == 1
    assert diagnostics["divergence_count"] == 0

    with pytest.raises(FileExistsError, match="NUTS samples already exist"):
        run_configured_runtime(runtime, progress_bar=False)


def test_inputless_runtime_has_no_input_snapshot(monkeypatch, tmp_path, runtime):
    monkeypatch.setattr("psrspin.runtime.run_numpyro_model_nuts", _fake_nuts)
    config = _config(input=None, output={"directory": tmp_path / "synthetic"})

    run_configured_runtime(
        assemble_runtime(config, runtime.spin_pulsar), progress_bar=False
    )

    output = config.output.directory
    persisted_config = tomllib.loads((output / "resolved_config.toml").read_text())
    assert "input" not in persisted_config
    assert persisted_config["output"]["directory"] == "."
    assert not (output / "inputs").exists()


def test_runtime_enforces_the_pinned_discovery_revision(monkeypatch, tmp_path, runtime):
    class WrongDiscoveryDistribution:
        @staticmethod
        def read_text(name):
            assert name == "direct_url.json"
            return json.dumps({"vcs_info": {"commit_id": "wrong-revision"}})

    output = tmp_path / "wrong-discovery"
    configured = assemble_runtime(
        _config(input=None, output={"directory": output}), runtime.spin_pulsar
    )
    monkeypatch.setattr(
        "psrspin.runtime.distribution", lambda name: WrongDiscoveryDistribution()
    )

    with pytest.raises(RuntimeError, match="Discovery must be installed at"):
        run_configured_runtime(configured, progress_bar=False)

    assert list(output.iterdir()) == []


def test_runtime_trusts_configured_partim_files_when_snapshotting(
    monkeypatch, tmp_path
):
    parfile = tmp_path / "source.par"
    timfile = tmp_path / "source.tim"
    parfile.write_bytes((PINT_DATA / "binary_bt.par").read_bytes())
    timfile.write_bytes((PINT_DATA / "binary_bt.tim").read_bytes())
    source = _config(feather_path=tmp_path / "binary_bt.feather").input.model_copy(
        update={"parfile": parfile, "timfile": timfile}
    )
    output = tmp_path / "changed-source"
    runtime = build_runtime(_config(input=source, output={"directory": output}))
    timfile.write_bytes(timfile.read_bytes() + b"\n")
    monkeypatch.setattr("psrspin.runtime.run_numpyro_model_nuts", _fake_nuts)

    run_configured_runtime(runtime, progress_bar=False)

    assert (output / "inputs/source.tim").read_bytes() == timfile.read_bytes()


def test_failed_input_snapshot_does_not_publish_replay_config(
    runtime, monkeypatch, tmp_path
):
    output = tmp_path / "failed-snapshot"
    source = FeatherConfig(kind="feather", path=runtime.config.input.feather_path)
    configured = assemble_runtime(
        _config(input=source, output={"directory": output}), runtime.spin_pulsar
    )

    def failed_copy(source_path, destination):
        Path(destination).write_bytes(b"partial feather")
        raise OSError("snapshot write failed")

    def unexpected_sampling(*args, **kwargs):
        pytest.fail("sampling must wait for a complete replay snapshot")

    monkeypatch.setattr("psrspin.runtime.shutil.copyfile", failed_copy)
    monkeypatch.setattr("psrspin.runtime.run_numpyro_model_nuts", unexpected_sampling)
    with pytest.raises(OSError, match="snapshot write failed"):
        run_configured_runtime(configured, progress_bar=False)

    assert not (output / "resolved_config.toml").exists()
    assert list((output / "inputs").iterdir()) == []


def _jaxns_config(output):
    return _config(
        feather_path=output.parent / "binary_bt.feather",
        output={"directory": output},
        sampler={
            "backend": "jaxns",
            "seed": 2,
            "posterior_samples": 4,
            "root_alloc_degree_per_dim": 16,
            "dlogz": 0.5,
            "logz_uncertainty": 0.3,
            "checkpoint_every_s": 10.0,
            "prior_mass_est_draws": 16,
        },
    )


def _fake_jaxns(model, posterior_samples, **kwargs):
    values = model.transform_to_X(model.sample_U(jax.random.PRNGKey(0))).to_dict()
    assert set(values) == {"tau"}
    assert posterior_samples == 4
    output = kwargs["output_dir"]
    (output / "ns_results.pkl").write_text("raw")
    checkpoint = output / "nested_checkpoint"
    checkpoint.mkdir(exist_ok=True)
    (checkpoint / "CHECKPOINT").write_text("checkpoint")
    idata = az.from_dict(posterior={"tau": np.array([[9.0e4, 1.1e5]])})
    idata.attrs.update(
        {
            "backend": "jaxns",
            "ess": 12.0,
            "information": 1.5,
            "log_z_mean": -8.0,
            "log_z_uncert": 0.2,
            "termination_reason": 0,
            "converged": 1,
            "total_num_samples": 40,
            "total_num_likelihood_evaluations": 80,
        }
    )
    return idata


@pytest.mark.parametrize("saved_days", [0.0, 0.05])
def test_time_cut_is_saved_and_matching_nested_runs_can_resume(
    monkeypatch, tmp_path, saved_days
):
    output = tmp_path / "time-cut-resume"
    calls = []

    def fake_jaxns(model, posterior_samples, **kwargs):
        calls.append(kwargs)
        return _fake_jaxns(model, posterior_samples, **kwargs)

    monkeypatch.setattr("psrspin.runtime.run_jaxns_model", fake_jaxns)
    payload = _jaxns_config(output).model_dump()
    payload["input"]["ignore_first_days"] = saved_days
    runtime = build_runtime(RunConfig.model_validate(payload))
    run_configured_runtime(runtime, progress_bar=False)

    saved_path = output / "resolved_config.toml"
    assert load_run_config(saved_path).input.ignore_first_days == saved_days
    if saved_days == 0.0:
        # Omitting the cutoff means an uncut dataset.
        saved_path.write_text(
            saved_path.read_text().replace("ignore_first_days = 0.0\n", "")
        )
        assert "ignore_first_days" not in tomllib.loads(saved_path.read_text())["input"]
        assert load_run_config(saved_path).input.ignore_first_days == 0.0
    saved_bytes = saved_path.read_bytes()

    replay = build_runtime(load_run_config(saved_path))
    run_configured_runtime(replay, progress_bar=False)

    assert len(calls) == 2
    assert saved_path.read_bytes() == saved_bytes
    np.testing.assert_array_equal(
        replay.spin_pulsar.state_time_s, runtime.spin_pulsar.state_time_s
    )
    if saved_days == 0.0:
        before = {
            path.relative_to(output): path.read_bytes()
            for path in output.rglob("*")
            if path.is_file()
        }
        payload["input"]["ignore_first_days"] = 0.025
        changed = build_runtime(RunConfig.model_validate(payload))
        with pytest.raises(
            RuntimeError, match=r"ignore_first_days=0\.0.*ignore_first_days=0\.025"
        ):
            run_configured_runtime(changed, progress_bar=False)
        assert len(calls) == 2
        assert {
            path.relative_to(output): path.read_bytes()
            for path in output.rglob("*")
            if path.is_file()
        } == before


@pytest.mark.parametrize("backend", ["nuts", "jaxns"])
def test_time_cut_change_is_rejected_before_resuming_either_sampler(
    monkeypatch, tmp_path, time_cut_runtime, backend
):
    output = tmp_path / backend
    output.mkdir()
    source = (
        _config(
            feather_path=tmp_path / "binary_bt.feather", output={"directory": output}
        )
        if backend == "nuts"
        else _jaxns_config(output)
    )
    payload = source.model_dump()
    payload["input"]["ignore_first_days"] = 1.0
    saved = RunConfig.model_validate(payload)
    (output / "resolved_config.toml").write_text(resolved_config_toml(saved))
    checkpoint = (
        "nuts_checkpoint.pkl" if backend == "nuts" else "nested_checkpoint/CHECKPOINT"
    )
    (output / checkpoint).parent.mkdir(parents=True, exist_ok=True)
    (output / checkpoint).write_bytes(b"existing checkpoint\n")
    (output / "inputs").mkdir()
    (output / "inputs" / "source.tim").write_bytes(b"existing input snapshot\n")
    before = {
        path.relative_to(output): path.read_bytes()
        for path in output.rglob("*")
        if path.is_file()
    }
    monkeypatch.setattr(
        "psrspin.runtime.load_spin_pulsar",
        lambda input_config: time_cut_runtime.spin_pulsar,
    )

    def unexpected_sampler(*args, **kwargs):
        pytest.fail("A changed cutoff reached the sampler")

    monkeypatch.setattr("psrspin.runtime.run_numpyro_model_nuts", unexpected_sampler)
    monkeypatch.setattr("psrspin.runtime.run_jaxns_model", unexpected_sampler)
    payload["input"]["ignore_first_days"] = 0.5
    changed = build_runtime(RunConfig.model_validate(payload))

    with pytest.raises(
        RuntimeError, match=r"ignore_first_days=1\.0.*ignore_first_days=0\.5"
    ):
        run_configured_runtime(changed, progress_bar=False)

    assert {
        path.relative_to(output): path.read_bytes()
        for path in output.rglob("*")
        if path.is_file()
    } == before


def test_jaxns_runtime_preserves_evidence_and_trusts_its_run_directory(
    monkeypatch, tmp_path, caplog
):
    def unexpected_numpyro_model(*args, **kwargs):
        pytest.fail("JAXNS must not construct a NumPyro model")

    monkeypatch.setattr(
        "psrspin.runtime.ParameterRegistry.make_numpyro_model",
        unexpected_numpyro_model,
    )
    monkeypatch.setattr("psrspin.runtime.run_jaxns_model", _fake_jaxns)
    output = tmp_path / "nested"
    runtime = build_runtime(_jaxns_config(output))
    run_configured_runtime(runtime, progress_bar=False)

    assert "improper-prior normalization" not in caplog.text
    evidence = json.loads((output / "evidence.json").read_text())
    assert evidence == {
        "converged": 1,
        "information": 1.5,
        "log_z_mean": -8.0,
        "log_z_uncert": 0.2,
        "termination_reason": 0,
        "prior_mass": {
            "method": "monte_carlo",
            "alpha": 1.0,
            "num_valid": 16,
            "num_draws": 16,
            "seed": 4,
        },
        "log_z_phys": -8.0,
    }
    assert (output / "ns_results.pkl").exists()
    assert (output / "nested_checkpoint/CHECKPOINT").exists()
    resolved_config = (output / "resolved_config.toml").read_text()

    parameters = dict(runtime.config.parameters)
    parameters["tau"] = runtime.config.parameters["tau"].model_copy(
        update={"high": 2.0e7}
    )
    changed = build_runtime(
        runtime.config.model_copy(update={"parameters": parameters})
    )
    run_configured_runtime(changed, progress_bar=False)

    assert (output / "resolved_config.toml").read_text() == resolved_config


def test_one_component_evidence_has_unit_physical_prior_mass(
    runtime, monkeypatch, tmp_path
):
    payload = _jaxns_config(tmp_path / "one-component").model_dump()
    payload["input"] = None
    payload["physical"] = {"kind": "one_component"}
    for name in ("tau", "lag", "ratio", "Q_c", "Q_xitot", "delta_lag_0"):
        payload["parameters"].pop(name)
    payload["parameters"]["Qc"] = _parameter("log_uniform", low=1e-28, high=1e-24)
    configured = assemble_runtime(
        RunConfig.model_validate(payload), runtime.spin_pulsar
    )
    expected = az.from_dict(posterior={"Qc": np.array([[1e-26, 2e-26]])})
    expected.attrs.update(
        converged=1,
        termination_reason=0,
        ess=2.0,
        total_num_samples=4,
        total_num_likelihood_evaluations=8,
        log_z_mean=-3.0,
        log_z_uncert=0.2,
        information=1.5,
    )
    posterior_before = expected.posterior.copy(deep=True)

    def unexpected_covariance_draws(*args, **kwargs):
        pytest.fail("the one-component base prior already has physical support")

    monkeypatch.setattr(
        "psrspin.runtime.run_jaxns_model", lambda *args, **kwargs: expected
    )
    monkeypatch.setattr(
        ParameterRegistry, "count_valid_covariance_draws", unexpected_covariance_draws
    )
    result = run_configured_runtime(configured, progress_bar=False)
    evidence = json.loads(
        (configured.config.output.directory / "evidence.json").read_text()
    )

    assert evidence["prior_mass"] == {"method": "analytic", "alpha": 1.0}
    assert evidence["log_z_phys"] == evidence["log_z_mean"] == -3.0
    assert evidence["log_z_uncert"] == 0.2
    assert result.posterior.identical(posterior_before)


def test_zero_accepted_prior_draws_leave_evidence_correction_unresolved(
    runtime, monkeypatch, tmp_path, caplog
):
    output = tmp_path / "unresolved-prior-mass"
    payload = _jaxns_config(output).model_dump()
    payload["input"] = None
    payload["parameters"].pop("Q_c")
    payload["parameters"].pop("Q_xitot")
    payload["physical"]["torque_noise"]["covariance"] = [
        ["1e-26", "0"],
        ["0", "1e-26 * (1001 - tau)"],
    ]
    configured = assemble_runtime(
        RunConfig.model_validate(payload), runtime.spin_pulsar
    )
    # The base prior admits 1000 < tau <= 1001, although these 16 draws miss it.
    assert configured.hybrid_model.physical_model.torque_covariance_is_valid(
        configured.registry.fixed_values | {"tau": 1000.5}
    )

    def fake_jaxns(model, posterior_samples, **kwargs):
        idata = _fake_jaxns(model, posterior_samples, **kwargs)
        idata.posterior["tau"].values[:] = [[1000.25, 1000.75]]
        return idata

    monkeypatch.setattr("psrspin.runtime.run_jaxns_model", fake_jaxns)
    with caplog.at_level("WARNING", logger="psrspin.runtime"):
        idata = run_configured_runtime(configured, progress_bar=False)

    evidence = json.loads((output / "evidence.json").read_text())
    assert evidence["prior_mass"] == {
        "method": "monte_carlo",
        "alpha": 0.0,
        "num_valid": 0,
        "num_draws": 16,
        "seed": 4,
    }
    assert evidence["log_z_phys"] is None
    assert evidence["log_z_mean"] == idata.attrs["log_z_mean"] == -8.0
    assert evidence["log_z_uncert"] == idata.attrs["log_z_uncert"] == 0.2
    np.testing.assert_array_equal(idata.posterior["tau"], [[1000.25, 1000.75]])
    assert "No covariance-valid base-prior draws were found" in caplog.text
    assert "correction remains unresolved" in caplog.text


def test_joint_prior_evidence_normalization(runtime, monkeypatch, tmp_path):
    """Unit likelihood on 0 <= q <= t <= 1 gives alpha=Z_base=1/2 and Z_phys=1."""
    output = tmp_path / "joint-prior"
    payload = _jaxns_config(output).model_dump()
    payload["input"] = None
    payload["physical"]["torque_noise"]["covariance"] = [
        ["q", "0"],
        ["0", "t - q"],
    ]
    specifications = payload["parameters"]
    specifications.pop("Q_c")
    specifications.pop("Q_xitot")
    specifications["tau"] = _parameter(value=1.0e5)
    for name in ("q", "t"):
        specifications[name] = _parameter("uniform", low=0.0, high=1.0)
    payload["sampler"].update(
        posterior_samples=1024,
        root_alloc_degree_per_dim=256,
        allocation_target="uniform",
        dlogz=0.001,
        logz_uncertainty=0.05,
        prior_mass_est_draws=65_536,
    )
    configured = assemble_runtime(
        RunConfig.model_validate(payload), runtime.spin_pulsar
    )
    assert set(configured.registry.sampled_names) == {"q", "t"}

    # Keep the actual covariance guard; only the on-support likelihood is constant.
    monkeypatch.setattr(
        configured.hybrid_model,
        "_log_likelihood_on_support",
        lambda parameters: jnp.asarray(0.0),
    )
    fixed_values = configured.registry.fixed_values
    for q, t in ((0.25, 0.75), (0.5, 0.5), (0.0, 0.0)):
        assert (
            float(
                configured.hybrid_model.log_likelihood(fixed_values | {"q": q, "t": t})
            )
            == 0.0
        )
    assert np.isneginf(
        configured.hybrid_model.log_likelihood(fixed_values | {"q": 0.75, "t": 0.25})
    )

    idata = run_configured_runtime(configured, progress_bar=False)
    evidence = json.loads((output / "evidence.json").read_text())
    results = load_nested_results(output / "ns_results.pkl")
    sampler = configured.config.sampler
    prior_mass = evidence["prior_mass"]
    assert prior_mass["method"] == "monte_carlo"
    assert prior_mass["num_draws"] == sampler.prior_mass_est_draws
    assert prior_mass["seed"] == sampler.seed + 2
    assert prior_mass["alpha"] == prior_mass["num_valid"] / prior_mass["num_draws"]
    assert prior_mass["alpha"] == pytest.approx(0.5, abs=0.01)
    assert evidence["converged"] == 1
    assert evidence["log_z_uncert"] <= sampler.logz_uncertainty
    assert (
        evidence["log_z_mean"] == idata.attrs["log_z_mean"] == float(results.log_Z_mean)
    )
    assert (
        evidence["log_z_uncert"]
        == idata.attrs["log_z_uncert"]
        == float(results.log_Z_uncert)
    )
    log_z_tolerance = max(0.08, 4.0 * evidence["log_z_uncert"])
    assert abs(evidence["log_z_mean"] - np.log(0.5)) < log_z_tolerance
    assert evidence["log_z_phys"] == pytest.approx(
        evidence["log_z_mean"] - np.log(prior_mass["alpha"]), abs=1.0e-14
    )
    # The allowed 0.01 alpha error contributes at most 0.021 in log evidence.
    assert abs(evidence["log_z_phys"]) < log_z_tolerance + 0.021

    raw_posterior = draw_from_nested_results(
        results, num_samples=sampler.posterior_samples, seed=sampler.seed + 1
    )
    for name in ("q", "t"):
        np.testing.assert_array_equal(idata.posterior[name], raw_posterior[name])
    q = np.asarray(idata.posterior["q"])
    t = np.asarray(idata.posterior["t"])
    assert np.all((0.0 <= q) & (q <= t) & (t <= 1.0))
    # Joint conditioning changes both uniform base-prior marginals.
    assert float(q.mean()) == pytest.approx(1.0 / 3.0, abs=0.08)
    assert float(t.mean()) == pytest.approx(2.0 / 3.0, abs=0.08)


@pytest.mark.parametrize("flat_source", ["physical", "timing"])
def test_jaxns_warns_and_persists_evidence_with_improper_flat_components(
    monkeypatch, tmp_path, caplog, runtime, flat_source
):
    monkeypatch.setattr("psrspin.runtime.run_jaxns_model", _fake_jaxns)
    output = tmp_path / flat_source
    payload = _jaxns_config(output).model_dump()
    payload["input"] = None
    if flat_source == "physical":
        payload["physical"]["phase_spin_spindown"] = "improper_flat_marginalized"
        for name in ("delta_phic_0", "delta_omgc_0", "delta_omgc_dot"):
            payload["parameters"].pop(name)
    else:
        payload["linear_components"]["timing"] = {"mode": "improper_flat_marginalized"}
    configured = assemble_runtime(
        RunConfig.model_validate(payload), runtime.spin_pulsar
    )

    with caplog.at_level("WARNING", logger="psrspin.runtime"):
        idata = run_configured_runtime(configured, progress_bar=False)

    assert "Absolute evidence is not uniquely defined" in caplog.text
    assert "improper-prior normalization" in caplog.text
    assert "matching component names alone is insufficient" in caplog.text
    for name in configured.hybrid_model.improper_flat_component_names:
        assert name in caplog.text
    evidence = json.loads((output / "evidence.json").read_text())
    assert evidence["log_z_mean"] == idata.attrs["log_z_mean"] == -8.0
    assert evidence["log_z_uncert"] == idata.attrs["log_z_uncert"] == 0.2
    assert (output / "samples.nc").exists()
    assert (output / "ns_results.pkl").read_text() == "raw"


def test_existing_feather_snapshot_is_trusted_not_overwritten(monkeypatch, tmp_path):
    monkeypatch.setattr("psrspin.runtime.run_jaxns_model", _fake_jaxns)
    output = tmp_path / "snapshot-reuse"
    runtime = build_runtime(_jaxns_config(output))
    run_configured_runtime(runtime, progress_bar=False)
    snapshot = output / "inputs/binary_bt.feather"
    snapshot.write_bytes(b"locally changed\n")

    run_configured_runtime(runtime, progress_bar=False)

    assert snapshot.read_bytes() == b"locally changed\n"


def test_sampling_failure_leaves_only_first_run_inputs(monkeypatch, tmp_path):
    output = tmp_path / "failed-sampling"

    def fail_nuts(*args, **kwargs):
        raise RuntimeError("sampler failed")

    monkeypatch.setattr("psrspin.runtime.run_numpyro_model_nuts", fail_nuts)
    runtime = build_runtime(
        _config(
            feather_path=tmp_path / "binary_bt.feather", output={"directory": output}
        )
    )

    with pytest.raises(RuntimeError, match="sampler failed"):
        run_configured_runtime(runtime, progress_bar=False)

    assert set(path.name for path in output.iterdir()) == {
        "inputs",
        "resolved_config.toml",
    }
    assert not any(".tmp" in path.name for path in output.iterdir())


def test_jaxns_nonconvergence_is_persisted_and_fails_clearly(monkeypatch, tmp_path):
    def nonconverged_jaxns(model, posterior_samples, **kwargs):
        idata = _fake_jaxns(model, posterior_samples, **kwargs)
        # No hard stop does not establish that the precision goal was met.
        idata.attrs["log_z_uncert"] = 0.5
        idata.attrs["converged"] = 0
        return idata

    monkeypatch.setattr("psrspin.runtime.run_jaxns_model", nonconverged_jaxns)
    output = tmp_path / "nonconverged"
    runtime = build_runtime(_jaxns_config(output))

    with pytest.raises(
        RuntimeError, match="without satisfying.*log-evidence uncertainty"
    ):
        run_configured_runtime(runtime, progress_bar=False)

    diagnostics = json.loads((output / "sampler_diagnostics.json").read_text())
    evidence = json.loads((output / "evidence.json").read_text())
    assert diagnostics["termination_reason"] == 0
    assert diagnostics["converged"] == 0
    assert evidence["termination_reason"] == 0
    assert evidence["converged"] == 0
    assert (output / "samples.nc").exists()
