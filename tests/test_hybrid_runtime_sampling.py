from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

from psrspin.config import (
    EcorrAllValuesSelectionConfig,
    FlatTimingConfig,
    MeasurementConfig,
    NUTSSamplerConfig,
)
from psrspin.hybrid import HybridModel
from psrspin.inference import (
    load_nested_results,
    run_jaxns_model,
    run_numpyro_model_nuts,
    summarize_nuts_diagnostics,
)
from psrspin.observations import SpinPulsar, build_timing_observation_model
from psrspin.observations.design import (
    build_discovery_linear_model,
)
from psrspin.parameters import (
    FixedParameterSpec,
    LogUniformParameterSpec,
    ParameterDomain,
    ParameterRegistry,
    UniformParameterSpec,
)
from psrspin.runtime import _run_nuts
from psrspin.statespace import TwoComponentTimingModel

pytestmark = pytest.mark.sampler_slow

PHASE_TRUTH_RAD = 0.02
PHASE_RECOVERY_TOLERANCE_RAD = 0.003


class _LogUniformHybridModel:
    physical_parameter_names = ("scale",)
    measurement_parameter_names = ()
    linear_design_parameter_names = ()
    parameter_names = ("scale",)
    required_fixed_parameter_names = ()
    parameter_domains = {"scale": ParameterDomain(low=0.0, low_inclusive=False)}

    def log_likelihood(self, parameters):
        offset = (jnp.log(parameters["scale"]) - jnp.log(1.0e5)) / 0.25
        return -0.5 * offset**2


def _spin_pulsar(residual_s=None) -> SpinPulsar:
    from discovery.pulsar import Pulsar

    n_rows = 10
    times = 1.0e3 * np.arange(n_rows, dtype=np.float64)
    uncertainty_s = 2.0e-5
    if residual_s is None:
        residual_s = np.zeros(n_rows, dtype=np.float64)
    pulsar = Pulsar()
    pulsar.name = "J1234+5678"
    pulsar.residuals = np.asarray(residual_s, dtype=np.float64)
    pulsar.toas = times
    pulsar.toaerrs = np.full(n_rows, uncertainty_s)
    pulsar.freqs = np.linspace(800.0, 1400.0, n_rows)
    pulsar.pos = np.array([1.0, 0.0, 0.0])
    pulsar.Mmat = np.empty((n_rows, 0), dtype=np.float64)
    pulsar.fitpars = ()
    pulsar.flags = {"be": np.full(n_rows, "A")}
    return SpinPulsar(
        pulsar=pulsar,
        state_time_s=times,
        omega_ref_rad_s=100.0,
        timing_design_units=(),
    )


def _independent_torque_covariance(Q_c, Q_xitot, ratio):
    crust_power = Q_c / (1.0 + ratio) ** 2
    return jnp.diag(jnp.array([crust_power, Q_xitot - crust_power]))


def _hybrid_model(
    spin_pulsar,
    *,
    torque_noise_covariance=(
        ("Q_c", "Q_xitot", "ratio"),
        _independent_torque_covariance,
    ),
):
    measurement_model = build_timing_observation_model(
        spin_pulsar,
        config=MeasurementConfig(
            selection_flag="be",
            equad_convention="t2equad",
            ecorr_selection=(
                EcorrAllValuesSelectionConfig(kind="all_values", flag="be"),
            ),
        ),
    )
    linear_design_model = build_discovery_linear_model(
        spin_pulsar.to_discovery_det_timing_design_view(),
        spin_pulsar.to_discovery_fourier_view(),
        n_dm_fourier_modes=0,
        n_chromatic_fourier_modes=0,
        n_achromatic_robustness_fourier_modes=0,
        timing=FlatTimingConfig(),
    )
    hybrid_model = HybridModel(
        TwoComponentTimingModel(
            measurement_model.state_time_s,
            torque_noise_covariance=torque_noise_covariance,
        ),
        measurement_model,
        linear_design_model,
    )
    return hybrid_model, measurement_model


@pytest.fixture(scope="module")
def sampler_case():
    truth_hybrid_model, truth_measurement_model = _hybrid_model(_spin_pulsar())
    truth = {
        "tau": 2.0e4,
        "lag": 4.0e-6,
        "delta_omgc_dot": 0.0,
        "ratio": 0.25,
        "Q_xitot": 0.0,
        "Q_c": 0.0,
        "delta_phic_0": PHASE_TRUTH_RAD,
        "delta_omgc_0": 0.0,
        "delta_lag_0": 2.0e-6,
    }
    for name in truth_measurement_model.parameter_names:
        if name.endswith("_efac"):
            truth[name] = 1.0
        elif name.endswith(("_log10_t2equad", "_log10_ecorr")):
            truth[name] = -8.0
        else:  # pragma: no cover - declared measurement parameter contract
            raise AssertionError(f"unexpected measurement parameter {name!r}")
    simulated = truth_hybrid_model.simulate_hybrid_residuals(truth, seed=20260815)
    hybrid_model, measurement_model = _hybrid_model(_spin_pulsar(simulated.residual_s))

    specifications = {
        name: (
            UniformParameterSpec(low=0.0, high=0.04)
            if name == "delta_phic_0"
            else FixedParameterSpec(value=value)
        )
        for name, value in truth.items()
    }
    for name in measurement_model.parameter_names:
        if name.endswith("_efac"):
            specifications[name] = UniformParameterSpec(low=0.5, high=1.5)
    registry = ParameterRegistry.from_hybrid_model(hybrid_model, specifications)
    model = registry.make_numpyro_model(hybrid_model)
    return hybrid_model, registry, model


def _assert_phase_recovery(samples):
    values = np.asarray(samples, dtype=np.float64)
    assert np.isfinite(values).all()
    assert abs(float(np.mean(values)) - PHASE_TRUTH_RAD) < (
        PHASE_RECOVERY_TOLERANCE_RAD
    )


@pytest.mark.parametrize("backend", ["nuts", "jaxns"])
def test_joint_covariance_support_sampler_and_exact_evidence(
    backend, monkeypatch, tmp_path
):
    """rho ~ U(-2, 2), |rho| <= 1 and L=(rho+2)/3 give Z_base=1/3."""
    hybrid, _ = _hybrid_model(
        _spin_pulsar(),
        torque_noise_covariance=(
            ("torque_correlation",),
            lambda rho: 1.0e-24 * jnp.array([[1.0, rho], [rho, 1.0]]),
        ),
    )
    # Keep the real covariance guard around this analytically integrable likelihood.
    monkeypatch.setattr(
        hybrid,
        "_log_likelihood_on_support",
        lambda p: jnp.log((p["torque_correlation"] + 2.0) / 3.0),
    )
    specifications = {
        name: FixedParameterSpec(value=0.0) for name in hybrid.parameter_names
    }
    for name in hybrid.measurement_parameter_names:
        specifications[name] = FixedParameterSpec(
            value=1.0 if name.endswith("_efac") else -8.0
        )
    specifications.update(
        tau=FixedParameterSpec(value=1.0),
        ratio=FixedParameterSpec(value=1.0),
        torque_correlation=UniformParameterSpec(low=-2.0, high=2.0),
    )
    registry = ParameterRegistry.from_hybrid_model(hybrid, specifications)
    model = registry.make_numpyro_model(hybrid)
    if backend == "nuts":
        idata = run_numpyro_model_nuts(
            model,
            num_warmup=400,
            num_samples_per_chain=800,
            num_chains=2,
            chain_method="sequential",
            seed=918,
            acceptance_prob=0.9,
            progress_bar=False,
        )
        diagnostics = summarize_nuts_diagnostics(idata)
        # Hard support boundaries can cause divergences. This checks the target
        # distribution and continued sampling, not production NUTS convergence.
        assert diagnostics["r_hat_max"] < 1.03
    else:
        idata = run_jaxns_model(
            registry.make_jaxns_model(hybrid),
            2000,
            seed=918,
            root_alloc_degree_per_dim=128,
            allocation_target="uniform",
            dlogz=0.001,
            logz_uncertainty=0.03,
            output_dir=tmp_path,
            checkpoint_every_s=60.0,
            progress_bar=False,
        )
        exact_log_z = -np.log(3.0)
        assert idata.attrs["converged"] == 1
        assert abs(idata.attrs["log_z_mean"] - exact_log_z) < max(
            0.08, 4.0 * idata.attrs["log_z_uncert"]
        )
    assert set(idata.posterior.data_vars) == set(registry.sampled_names)
    correlation = np.asarray(idata.posterior["torque_correlation"]).ravel()
    assert np.isfinite(correlation).all()
    assert np.all(np.abs(correlation) <= 1.0)
    # The normalized posterior is (rho + 2) / 4 on [-1, 1].
    assert abs(np.mean(correlation) - 1.0 / 6.0) < 0.08
    assert abs(np.var(correlation) - 11.0 / 36.0) < 0.06


def _likelihood_at_posterior_mean(hybrid_model, registry, posterior):
    parameters = dict(registry.fixed_values)
    parameters.update(
        {name: float(np.mean(posterior[name])) for name in registry.sampled_names}
    )
    return float(hybrid_model.log_likelihood(parameters))


def test_registry_model_recovers_phase_with_nuts(sampler_case):
    hybrid_model, registry, model = sampler_case
    efac_name = next(name for name in registry.sampled_names if name.endswith("_efac"))
    assert registry.sampled_names == ("delta_phic_0", efac_name)
    assert model._psrspin_sampled_param_names == registry.sampled_names

    idata = run_numpyro_model_nuts(
        model,
        init_values={"delta_phic_0": PHASE_TRUTH_RAD, efac_name: 1.0},
        num_warmup=100,
        num_samples_per_chain=120,
        num_chains=1,
        chain_method="sequential",
        seed=731,
        acceptance_prob=0.85,
        progress_bar=False,
    )

    assert set(idata.posterior.data_vars) == set(registry.sampled_names)
    phase = np.asarray(idata.posterior["delta_phic_0"])
    _assert_phase_recovery(phase)
    efac = np.asarray(idata.posterior[efac_name])
    assert np.isfinite(efac).all()
    assert np.all((0.5 < efac) & (efac < 1.5))
    assert np.isfinite(np.asarray(idata.sample_stats["lp"])).all()
    assert np.isfinite(
        _likelihood_at_posterior_mean(hybrid_model, registry, idata.posterior)
    )

    diagnostics = summarize_nuts_diagnostics(idata)
    assert diagnostics["divergence_count"] == 0
    assert 0.5 < diagnostics["acceptance_rate_mean"] <= 1.0
    assert 1 <= diagnostics["n_steps_median"] <= diagnostics["n_steps_max"]


def test_runtime_two_chain_log_uniform_initialization_is_in_model_space(tmp_path):
    hybrid_model = _LogUniformHybridModel()
    registry = ParameterRegistry.from_hybrid_model(
        hybrid_model,
        {"scale": LogUniformParameterSpec(low=1.0e3, high=1.0e7)},
    )
    sampler = NUTSSamplerConfig(
        backend="nuts",
        seed=419,
        num_warmup=80,
        num_samples_per_chain=80,
        num_chains=2,
        chain_method="sequential",
        target_accept=0.85,
        checkpoint_every=80,
    )
    idata = _run_nuts(
        registry.make_numpyro_model(hybrid_model), sampler, tmp_path, progress_bar=False
    )

    scale = np.asarray(idata.posterior["scale"], dtype=np.float64)
    assert scale.shape == (2, sampler.num_samples_per_chain)
    assert np.isfinite(scale).all()
    assert np.all((1.0e3 < scale) & (scale < 1.0e7))
    assert np.all(np.std(scale, axis=1) > 0.0)
    assert abs(float(np.mean(np.log(scale))) - np.log(1.0e5)) < 0.2
    assert not np.asarray(idata.sample_stats["diverging"]).any()


def test_same_registry_model_recovers_phase_with_local_jaxns(sampler_case, tmp_path):
    hybrid_model, registry, _ = sampler_case
    model = registry.make_jaxns_model(hybrid_model)
    results_path = tmp_path / "ns_results.pkl"
    checkpoint_path = tmp_path / "nested_checkpoint" / "CHECKPOINT"
    sampler_options = {
        "seed": 947,
        "root_alloc_degree_per_dim": 16,
        "allocation_target": "posterior_improving",
        "dlogz": 0.001,
        "logz_uncertainty": 0.15,
        "output_dir": tmp_path,
        "checkpoint_every_s": 60.0,
        "progress_bar": False,
    }
    idata = run_jaxns_model(model, 120, **sampler_options)

    assert set(idata.posterior.data_vars) == set(registry.sampled_names)
    phase = np.asarray(idata.posterior["delta_phic_0"])
    _assert_phase_recovery(phase)
    assert np.isfinite(
        _likelihood_at_posterior_mean(hybrid_model, registry, idata.posterior)
    )
    for name in ("log_z_mean", "log_z_uncert", "ess", "information"):
        assert np.isfinite(idata.attrs[name])
    assert idata.attrs["ess"] > 1.0
    assert idata.attrs["information"] > 0.0
    assert idata.attrs["total_num_likelihood_evaluations"] > 0
    assert results_path.exists()
    assert checkpoint_path.exists()

    raw = load_nested_results(str(results_path))
    assert np.isfinite(np.asarray(raw.log_L)).all()
    assert np.isfinite(np.asarray(raw.log_dp)).all()
    assert set(raw.X_samples.to_dict()) == set(registry.sampled_names)
    assert idata.attrs["converged"] == 1

    original_results = results_path.read_bytes(), results_path.stat().st_mtime_ns
    replay = run_jaxns_model(model, 120, **sampler_options)
    assert (
        results_path.read_bytes(),
        results_path.stat().st_mtime_ns,
    ) == original_results
    assert replay.attrs["log_z_mean"] == idata.attrs["log_z_mean"]
    for name in registry.sampled_names:
        np.testing.assert_array_equal(replay.posterior[name], idata.posterior[name])
