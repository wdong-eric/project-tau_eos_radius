from dataclasses import replace
from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest

from psrspin.adapters.discovery_linear_model import (
    TimingPrior,
    build_discovery_linear_model,
)
from psrspin.adapters.discovery_measurement import build_discovery_measurement_adapter
from psrspin.likelihood import HybridLikelihood
from psrspin.observations.timing_blocks import build_timing_measurement_block_layout
from psrspin.simulation import simulate_hybrid_residuals
from psrspin.statespace import PreparedKFInputs, TwoComponentTimingModel
from psrspin.timing_dataset import TimingDataset


def _dataset() -> TimingDataset:
    # Preserve the original row identities while satisfying TimingDataset's
    # canonical chronological state-time order.
    row_order = np.array([1, 2, 3, 0], dtype=np.int64)
    times = np.array([20.0, 0.0, 0.2, 10.0], dtype=np.float64)[row_order]
    uncertainty_s = np.array([1.0, 1.5, 2.0, 1.2]) * 1.0e-5
    frequency_mhz = np.array([1400.0, 700.0, 900.0, 1200.0])
    timing_design_matrix = np.array([[0.4], [-1.0], [0.5], [0.2]])
    return TimingDataset(
        pulsar_name="J1234+5678",
        residual_s=np.zeros(times.size),
        site_toa_mjd=np.longdouble("60000")
        + times.astype(np.longdouble) / np.longdouble("86400"),
        site_time_scale=np.repeat("tdb", times.size),
        ssb_toa_s=times,
        state_time_s=times,
        time_origin_mjd_tdb=np.longdouble("60000"),
        nominal_uncertainty_s=uncertainty_s[row_order],
        frequency_mhz=frequency_mhz[row_order],
        backend_flags=np.full(times.size, "A"),
        omega_ref_rad_s=np.full(times.size, 100.0),
        sky_position_icrs=np.array([1.0, 0.0, 0.0]),
        timing_design_matrix=timing_design_matrix[row_order],
        timing_design_labels=("PX",),
        timing_design_units=("mas",),
        removed_owned_labels=("Offset", "F0", "F1"),
        row_id=row_order,
        input_hashes=(("input.par", "a" * 64), ("input.tim", "b" * 64)),
        software_versions=(("discovery", "pinned-test"),),
        provenance=(("adapter", "unit-test"),),
    )


def _likelihood_and_parameters():
    dataset = _dataset()
    measurement_noise_model = build_discovery_measurement_adapter(dataset)
    measurement_block_layout = build_timing_measurement_block_layout(
        dataset, measurement_noise_model
    )
    linear_model = build_discovery_linear_model(
        dataset,
        n_dm_fourier_modes=0,
        n_chromatic_fourier_modes=0,
        n_achromatic_robustness_fourier_modes=0,
        timing_prior=TimingPrior(
            labels=dataset.timing_design_labels,
            units=dataset.timing_design_units,
            covariance=np.array([[4.0e-10]]),
        ),
    )
    likelihood = HybridLikelihood(
        TwoComponentTimingModel.for_hybrid(measurement_block_layout.state_time_s),
        measurement_noise_model,
        measurement_block_layout,
        linear_model,
    )
    parameters = {
        "tau": 30.0,
        "lag": 3.0e-3,
        "delta_omgc_dot": 0.0,
        "ratio": 0.25,
        "Q_xitot": 0.0,
        "p_xic": 0.4,
        "delta_phic_0": 0.02,
        "delta_omgc_0": 0.0,
        "delta_lag_0": 1.0e-3,
    }
    for name in measurement_noise_model.parameter_names:
        if name.endswith("_efac"):
            parameters[name] = 1.0
        elif name.endswith(("_log10_t2equad", "_log10_ecorr")):
            parameters[name] = -8.0
        else:  # pragma: no cover - pinned Discovery factory contract
            raise AssertionError(name)
    return likelihood, parameters


def test_canonical_simulator_uses_hybrid_components_and_original_row_order():
    likelihood, parameters = _likelihood_and_parameters()
    simulation = simulate_hybrid_residuals(likelihood, parameters, seed=314)
    kf_inputs, design_matrix = likelihood.prepare(parameters)

    np.testing.assert_array_equal(
        simulation.row_id, likelihood.measurement_block_layout.row_id
    )
    assert simulation.residual_s.shape == (4,)
    assert simulation.physical_state_by_block.shape == (3, 3)
    assert simulation.latent_coefficients.shape == (1,)
    np.testing.assert_array_equal(simulation.physical_state_by_block[0], kf_inputs.x0)
    for block in range(1, simulation.physical_state_by_block.shape[0]):
        expected = (
            np.asarray(kf_inputs.F[block - 1])
            @ simulation.physical_state_by_block[block - 1]
            + np.asarray(kf_inputs.B[block - 1])
        )
        np.testing.assert_allclose(
            simulation.physical_state_by_block[block], expected
        )

    for block, rows in enumerate(
        likelihood.measurement_block_layout.row_indices_by_block
    ):
        size = rows.size
        np.testing.assert_allclose(
            simulation.physical_residual_s[rows],
            np.asarray(kf_inputs.H[block, :size])
            @ simulation.physical_state_by_block[block],
        )
        np.testing.assert_allclose(
            simulation.linear_component_residual_s[rows],
            np.asarray(design_matrix[block, :size]) @ simulation.latent_coefficients,
        )
    np.testing.assert_allclose(
        simulation.residual_s,
        simulation.physical_residual_s
        + simulation.linear_component_residual_s
        + simulation.measurement_noise_s,
    )

    first_rows = likelihood.measurement_block_layout.row_indices_by_block[0]
    first_phase = simulation.physical_state_by_block[0, 0]
    np.testing.assert_allclose(
        simulation.physical_residual_s[first_rows], -first_phase / 100.0
    )


def test_canonical_simulator_is_seed_reproducible():
    likelihood, parameters = _likelihood_and_parameters()
    first = simulate_hybrid_residuals(likelihood, parameters, seed=2718)
    replay = simulate_hybrid_residuals(likelihood, parameters, seed=2718)
    other = simulate_hybrid_residuals(likelihood, parameters, seed=2719)

    for name in (
        "residual_s",
        "physical_state_by_block",
        "physical_residual_s",
        "linear_component_residual_s",
        "measurement_noise_s",
        "latent_coefficients",
    ):
        np.testing.assert_array_equal(getattr(first, name), getattr(replay, name))
    assert not np.array_equal(first.residual_s, other.residual_s)


class _EmptyLinearModel:
    def evaluate_coefficient_covariance(self, parameters):
        assert parameters == {}
        return np.empty((0, 0), dtype=np.float64)


class _FakeLikelihood:
    linear_model_parameter_names = ()
    linear_model = _EmptyLinearModel()
    measurement_block_layout = SimpleNamespace(
        row_id=np.array([0, 1], dtype=np.int64),
        row_indices_by_block=(np.array([0]), np.array([1])),
        n_rows=2,
    )

    def __init__(self, kf_inputs):
        self.kf_inputs = kf_inputs

    def prepare(self, parameters):
        assert parameters == {}
        return self.kf_inputs, np.empty((2, 1, 0), dtype=np.float64)


def _fake_kf_inputs():
    return PreparedKFInputs(
        y=jnp.zeros((2, 1)),
        H=jnp.array([[[-1.0, 0.0]], [[-1.0, 0.0]]]),
        R=jnp.ones((2, 1, 1)),
        F=jnp.eye(2)[None, :, :],
        B=jnp.zeros((1, 2)),
        Q=jnp.eye(2)[None, :, :],
        x0=jnp.zeros(2),
        P0=jnp.zeros((2, 2)),
        obs_dim_by_epoch=np.ones(2, dtype=np.int32),
    )


@pytest.mark.parametrize(
    ("replacement", "message"),
    [
        ({"P0": jnp.diag(jnp.array([1.0, 0.0]))}, "exact P0=0"),
        (
            {"Q": jnp.array([[[1.0, 1.0e-4], [0.0, 1.0]]])},
            "must be symmetric",
        ),
        (
            {"Q": jnp.array([[[-1.0, 0.0], [0.0, 1.0]]])},
            "must be positive semidefinite",
        ),
        ({"R": jnp.array([[[np.nan]], [[1.0]]])}, "must be finite"),
    ],
)
def test_canonical_simulator_rejects_invalid_covariances(replacement, message):
    kf_inputs = replace(_fake_kf_inputs(), **replacement)
    with pytest.raises(ValueError, match=message):
        simulate_hybrid_residuals(_FakeLikelihood(kf_inputs), {}, seed=1)


def test_canonical_simulator_allows_only_roundoff_sized_negative_eigenvalue():
    kf_inputs = replace(
        _fake_kf_inputs(),
        Q=jnp.array([[[-1.0e-15, 0.0], [0.0, 1.0]]]),
    )
    simulation = simulate_hybrid_residuals(_FakeLikelihood(kf_inputs), {}, seed=2)
    assert np.all(np.isfinite(simulation.residual_s))
