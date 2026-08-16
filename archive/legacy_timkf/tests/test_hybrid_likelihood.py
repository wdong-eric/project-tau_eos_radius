from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from timkf.adapters.discovery import build_discovery_measurement_adapter
from timkf.adapters.discovery_lowrank import (
    TimingPrior,
    build_discovery_low_rank_adapter,
)
from timkf.kalman.gp_likelihood import (
    LowRankGPInputs,
    dense_low_rank_gp_loglike,
    innovation_whiten,
)
from timkf.likelihood import HybridLikelihood
from timkf.models import TwoComponentTimingModel
from timkf.observations.timing_blocks import build_timing_measurement_block_layout


def _dataset():
    ssb_time = np.array(
        [0.0, 0.2, 0.35, 1.0e6, 1.0e6 + 0.2, 2.0e6],
        dtype=np.float64,
    )
    return SimpleNamespace(
        pulsar_name="J1234+5678",
        residual_s=np.array([1.0, -2.0, 1.5, -0.7, 0.5, -1.0]) * 1.0e-6,
        ssb_toa_s=ssb_time,
        state_time_s=ssb_time + np.array([0.01, 0.02, 0.03, 0.01, 0.02, 0.01]),
        nominal_uncertainty_s=np.array([1.0, 1.5, 2.0, 1.2, 1.8, 1.4])
        * 1.0e-6,
        frequency_mhz=np.array([700.0, 900.0, 1200.0, 800.0, 1400.0, 1000.0]),
        backend_flags=np.array(["A", "A", "B", "A", "B", "B"]),
        omega_ref_rad_s=np.full(6, 100.0),
        sky_position_icrs=np.array([1.0, 0.0, 0.0]),
        timing_design_matrix=np.column_stack(
            (
                np.linspace(-1.0, 1.0, 6),
                np.array([0.3, -0.2, 0.1, 0.4, -0.1, 0.2]),
            )
        ),
        timing_design_labels=("PX", "DMX_0001"),
        timing_design_units=("mas", "pc / cm3"),
        row_order_hash="hybrid-row-order",
    )


def _measurement_parameters(adapter):
    parameters = {}
    for name in adapter.parameter_names:
        if name.endswith("_efac"):
            parameters[name] = 1.1
        elif name.endswith("_log10_t2equad"):
            parameters[name] = -6.2
        elif name.endswith("_log10_ecorr"):
            parameters[name] = -6.4
        else:  # pragma: no cover - fixed by the pinned Discovery factories
            raise AssertionError(name)
    return parameters


def _low_rank_parameters(adapter):
    parameters = {}
    for name in adapter.parameter_names:
        if name.endswith("_log10_A"):
            parameters[name] = -14.0
        elif name.endswith("_gamma"):
            parameters[name] = 4.0
        elif name.endswith("_alpha"):
            parameters[name] = 3.0
        else:  # pragma: no cover - fixed by the pinned Discovery factories
            raise AssertionError(name)
    return parameters


def _physical_parameters():
    return {
        "tau": 8.0e5,
        "lag": 0.0,
        "delta_omgc_dot": 0.0,
        "ratio": 0.25,
        "Q_xitot": 1.0e-26,
        "p_xic": 0.4,
        "delta_phic_0": 0.0,
        "delta_omgc_0": 0.0,
        "delta_lag_0": 0.0,
    }


@pytest.fixture
def hybrid_case():
    dataset = _dataset()
    measurement = build_discovery_measurement_adapter(dataset)
    layout = build_timing_measurement_block_layout(dataset, measurement)
    low_rank = build_discovery_low_rank_adapter(
        dataset,
        dm_components=1,
        chromatic_components=1,
        achromatic_components=1,
        timing_prior=TimingPrior(
            labels=dataset.timing_design_labels,
            units=dataset.timing_design_units,
            covariance=np.array(
                [[4.0e-12, 1.0e-12], [1.0e-12, 9.0e-12]]
            ),
        ),
    )
    physical = TwoComponentTimingModel(
        layout.state_time_s,
        np.zeros(len(layout.row_indices_by_block)),
        np.ones(len(layout.row_indices_by_block)),
        np.full(len(layout.row_indices_by_block), 100.0),
    )
    likelihood = HybridLikelihood(physical, measurement, layout, low_rank)
    parameters = {
        **_physical_parameters(),
        **_measurement_parameters(measurement),
        **_low_rank_parameters(low_rank),
    }
    return likelihood, low_rank, layout, parameters


def _dense_value(likelihood, low_rank, parameters):
    prepared, basis = likelihood.prepare(parameters)
    low_rank_parameters = {
        name: parameters[name] for name in low_rank.parameter_names
    }
    covariance = low_rank.evaluate_coefficient_covariance(low_rank_parameters)
    gp = LowRankGPInputs(
        basis=basis,
        coefficient_factor=jnp.linalg.cholesky(covariance),
    )
    return dense_low_rank_gp_loglike(prepared, gp)


def test_hybrid_matches_dense_oracle_and_gradients(hybrid_case):
    likelihood, low_rank, layout, parameters = hybrid_case
    prepared, basis = likelihood.prepare(parameters)

    assert prepared.y.shape == (3, 3)
    assert basis.shape == (3, 3, low_rank.n_coefficients)
    flat_basis = low_rank.evaluate_basis(
        {name: parameters[name] for name in low_rank.parameter_names}
    )
    coefficient_covariance = low_rank.evaluate_coefficient_covariance(
        {name: parameters[name] for name in low_rank.parameter_names}
    )
    np.testing.assert_allclose(coefficient_covariance[-2, -1], 1.0e-12)
    np.testing.assert_allclose(basis[0, :3], flat_basis[:3])
    np.testing.assert_allclose(basis[1, :2], flat_basis[3:5])
    np.testing.assert_allclose(basis[2, 0], flat_basis[5])
    np.testing.assert_array_equal(basis[1, 2], 0.0)
    assert layout.row_indices_by_block[0].size == 3

    production = likelihood(parameters)
    dense = _dense_value(likelihood, low_rank, parameters)
    np.testing.assert_allclose(production, dense, rtol=1.0e-8, atol=1.0e-8)
    assert abs(float(production - dense)) <= 1.0e-8

    gp_amplitude = next(
        name
        for name in low_rank.parameter_names
        if name.endswith("dmGP_log10_A")
    )

    def both(theta):
        point = {
            **parameters,
            "tau": jnp.exp(theta[0]),
            gp_amplitude: theta[1],
        }
        return jnp.stack(
            (likelihood(point), _dense_value(likelihood, low_rank, point))
        )

    theta = jnp.array([np.log(parameters["tau"]), parameters[gp_amplitude]])
    values = jax.jit(both)(theta)
    gradients = jax.jacrev(both)(theta)
    np.testing.assert_allclose(values[0], values[1], rtol=1.0e-8, atol=1.0e-8)
    np.testing.assert_allclose(
        gradients[0], gradients[1], rtol=1.0e-5, atol=1.0e-5
    )
    assert np.all(np.isfinite(gradients))
    assert np.all(gradients[0] != 0.0)


def test_hybrid_is_jittable_and_has_one_primal_scan(hybrid_case):
    likelihood, _, _, parameters = hybrid_case

    eager = likelihood(parameters)
    compiled = jax.jit(likelihood)(parameters)
    np.testing.assert_allclose(compiled, eager, rtol=1.0e-10, atol=1.0e-10)

    jaxpr = jax.make_jaxpr(likelihood)(parameters).jaxpr
    assert sum(equation.primitive.name == "scan" for equation in jaxpr.eqns) == 1
    assert likelihood._Z_KEY not in likelihood.parameter_names
    assert likelihood._G_KEY not in likelihood.parameter_names


def test_flat_responses_are_padded_with_one_gather(hybrid_case):
    _, low_rank, layout, parameters = hybrid_case
    low_rank_parameters = {
        name: parameters[name] for name in low_rank.parameter_names
    }
    flat = low_rank.evaluate_basis(low_rank_parameters)
    jaxpr = jax.make_jaxpr(layout.pad_row_responses)(flat).jaxpr
    primitives = [equation.primitive.name for equation in jaxpr.eqns]
    assert primitives.count("gather") == 1
    assert "scatter" not in primitives


def test_hybrid_owns_one_exact_public_parameter_partition(hybrid_case):
    likelihood, _, _, parameters = hybrid_case
    assert len(likelihood.parameter_names) == len(set(likelihood.parameter_names))

    missing = dict(parameters)
    missing.pop("tau")
    with pytest.raises(ValueError, match="missing=.*tau"):
        likelihood(missing)
    with pytest.raises(ValueError, match="unknown=.*private"):
        likelihood({**parameters, "private": 1.0})


def test_hybrid_supports_the_pure_kf_case_without_discovery_coefficients():
    dataset = _dataset()
    dataset.timing_design_matrix = np.empty((dataset.residual_s.size, 0))
    dataset.timing_design_labels = ()
    dataset.timing_design_units = ()
    measurement = build_discovery_measurement_adapter(dataset)
    layout = build_timing_measurement_block_layout(dataset, measurement)
    low_rank = build_discovery_low_rank_adapter(
        dataset,
        dm_components=0,
        chromatic_components=0,
        achromatic_components=0,
        timing_prior=None,
    )
    physical = TwoComponentTimingModel.for_hybrid(layout.state_time_s)
    likelihood = HybridLikelihood(physical, measurement, layout, low_rank)
    parameters = {**_physical_parameters(), **_measurement_parameters(measurement)}

    prepared, basis = likelihood.prepare(parameters)
    z, _, logdet = innovation_whiten(prepared, basis)
    n = np.sum(prepared.obs_dim_by_epoch)
    expected = -0.5 * (jnp.sum(z**2) + logdet + n * jnp.log(2.0 * jnp.pi))
    np.testing.assert_allclose(likelihood(parameters), expected)
