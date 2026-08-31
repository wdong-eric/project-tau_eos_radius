from dataclasses import FrozenInstanceError, replace
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from psrspin.adapters.discovery_linear_model import (
    TimingPrior,
    build_discovery_linear_model,
)
from psrspin.adapters.discovery_measurement import build_discovery_measurement_adapter
from psrspin.observations.timing_blocks import build_timing_measurement_block_layout
from psrspin.timing_dataset import PreparedTimingData


def _dataset(*, retain_timing: bool = True) -> PreparedTimingData:
    if retain_timing:
        timing_design_matrix = np.array(
            [[0.0, 1.0], [1.0, 0.5], [2.0, -0.5], [3.0, -1.0]]
        )
        timing_labels = ("A1", "DMX_0001")
        timing_units = ("1 / (Hz lsec)", "s / (pc / cm3)")
    else:
        timing_design_matrix = np.empty((4, 0))
        timing_labels = ()
        timing_units = ()
    return PreparedTimingData(
        pulsar_name="J1234+5678",
        residual_s=np.array([1.0, -2.0, 3.0, -4.0]) * 1.0e-6,
        ssb_toa_s=np.array([0.0, 0.0, 10.0, 20.0]),
        state_time_s=np.array([0.0, 0.0, 10.0, 20.0]),
        nominal_uncertainty_s=np.array([1.0, 1.5, 2.0, 2.5]) * 1.0e-6,
        frequency_mhz=np.array([700.0, 1400.0, 900.0, 1600.0]),
        backend_flags=np.array(["A", "A", "B", "B"]),
        omega_ref_rad_s=2.0 * np.pi * 100.0,
        sky_position_icrs=np.array([1.0, 0.0, 0.0]),
        timing_design_matrix=timing_design_matrix,
        timing_design_labels=timing_labels,
        timing_design_units=timing_units,
    )


def _parameters(linear_model):
    return {
        name: (
            3.5
            if name.endswith("_alpha")
            else -13.5
            if name.endswith("_log10_A")
            else 4.2
        )
        for name in linear_model.parameter_names
    }


def _timing_prior(dataset, covariance):
    return TimingPrior(
        labels=dataset.timing_design_labels,
        units=dataset.timing_design_units,
        covariance=covariance,
    )


def _direct_discovery_gp(dataset, timing_covariance):
    from discovery import matrix, signals

    proxy = SimpleNamespace(
        name=dataset.pulsar_name,
        toas=dataset.ssb_toa_s,
        freqs=dataset.frequency_mhz,
        pos=dataset.sky_position_icrs,
    )
    gps = [
        signals.makegp_fourier(
            proxy,
            signals.powerlaw,
            2,
            fourierbasis=signals.fourierbasis_dm,
            name="dmGP",
        ),
        signals.makegp_fourier(
            proxy,
            signals.powerlaw,
            1,
            fourierbasis=signals.fourierbasis_chrom,
            name="chromaticGP",
        ),
        signals.makegp_fourier(
            proxy,
            signals.powerlaw,
            1,
            fourierbasis=signals.fourierbasis,
            name="achromaticRobustnessGP",
        ),
    ]
    fixed_covariance = jnp.asarray(timing_covariance)

    def timing_prior(parameters):
        return fixed_covariance

    timing_prior.params = []
    gps.append(
        matrix.VariableGP(
            matrix.NoiseMatrix2D_var(timing_prior),
            dataset.timing_design_matrix,
        )
    )
    return matrix.CompoundGP(gps)


def test_linear_model_containers_are_shallow_frozen_identity_objects():
    dataset = _dataset()
    prior = _timing_prior(dataset, np.eye(2))
    assert prior == prior
    assert prior != replace(prior)
    with pytest.raises(FrozenInstanceError):
        prior.labels = tuple(reversed(prior.labels))

    linear_model = build_discovery_linear_model(
        dataset.to_discovery_det_timing_design_view(),
        dataset.to_discovery_fourier_view(),
        n_dm_fourier_modes=0,
        n_chromatic_fourier_modes=0,
        n_achromatic_robustness_fourier_modes=0,
        timing_prior=prior,
    )
    assert linear_model == linear_model
    assert linear_model != replace(linear_model)
    with pytest.raises(FrozenInstanceError):
        linear_model.n_design_coeffs = 0


def test_linear_model_matches_discovery_design_and_full_coefficient_covariance():
    dataset = _dataset()
    timing_covariance = np.array([[4.0, 0.6], [0.6, 2.0]])
    linear_model = build_discovery_linear_model(
        dataset.to_discovery_det_timing_design_view(),
        dataset.to_discovery_fourier_view(),
        n_dm_fourier_modes=2,
        n_chromatic_fourier_modes=1,
        n_achromatic_robustness_fourier_modes=1,
        timing_prior=_timing_prior(dataset, timing_covariance),
    )
    direct = _direct_discovery_gp(dataset, timing_covariance)
    parameters = _parameters(linear_model)
    direct_design_matrix = direct.F(parameters)
    direct_covariance = direct.Phi.getN(parameters)

    np.testing.assert_allclose(
        linear_model.evaluate_design_matrix(parameters), direct_design_matrix
    )
    np.testing.assert_allclose(
        linear_model.evaluate_coefficient_covariance(parameters), direct_covariance
    )
    assert linear_model.parameter_names == (
        "J1234+5678_achromaticRobustnessGP_gamma",
        "J1234+5678_achromaticRobustnessGP_log10_A",
        "J1234+5678_chromaticGP_alpha",
        "J1234+5678_chromaticGP_gamma",
        "J1234+5678_chromaticGP_log10_A",
        "J1234+5678_dmGP_gamma",
        "J1234+5678_dmGP_log10_A",
    )
    assert linear_model.n_design_coeffs == 10
    assert linear_model.n_rows == dataset.n_rows
    assert linear_model.component_counts == {
        "n_dm_fourier_modes": 2,
        "n_chromatic_fourier_modes": 1,
        "n_achromatic_robustness_fourier_modes": 1,
        "n_timing_coefficients": 2,
    }


def test_linear_model_calls_the_three_named_discovery_fourier_factories(monkeypatch):
    from discovery import signals

    calls = []
    original = signals.makegp_fourier

    def capture(proxy, prior, components, **kwargs):
        calls.append((prior, components, kwargs["fourierbasis"], kwargs["name"]))
        return original(proxy, prior, components, **kwargs)

    monkeypatch.setattr(signals, "makegp_fourier", capture)
    dataset = _dataset(retain_timing=False)
    build_discovery_linear_model(
        dataset.to_discovery_det_timing_design_view(),
        dataset.to_discovery_fourier_view(),
        n_dm_fourier_modes=2,
        n_chromatic_fourier_modes=3,
        n_achromatic_robustness_fourier_modes=4,
        timing_prior=None,
    )

    assert calls == [
        (signals.powerlaw, 2, signals.fourierbasis_dm, "dmGP"),
        (signals.powerlaw, 3, signals.fourierbasis_chrom, "chromaticGP"),
        (
            signals.powerlaw,
            4,
            signals.fourierbasis,
            "achromaticRobustnessGP",
        ),
    ]


def test_timing_prior_stays_correlated_in_original_labeled_coordinates():
    dataset = _dataset()
    timing_covariance = np.array([[4.0, 0.6], [0.6, 2.0]])
    linear_model = build_discovery_linear_model(
        dataset.to_discovery_det_timing_design_view(),
        dataset.to_discovery_fourier_view(),
        n_dm_fourier_modes=0,
        n_chromatic_fourier_modes=0,
        n_achromatic_robustness_fourier_modes=0,
        timing_prior=_timing_prior(dataset, timing_covariance),
    )

    design_matrix = linear_model.evaluate_design_matrix({})
    coefficient_covariance = linear_model.evaluate_coefficient_covariance({})
    np.testing.assert_array_equal(design_matrix, dataset.timing_design_matrix)
    np.testing.assert_array_equal(coefficient_covariance, timing_covariance)
    assert linear_model.timing_design_labels == ("A1", "DMX_0001")
    assert linear_model.timing_design_units == ("1 / (Hz lsec)", "s / (pc / cm3)")
    assert set(linear_model.timing_design_labels).isdisjoint({"Offset", "F0", "F1"})
    assert linear_model.parameter_names == ()


def test_coeval_rows_keep_distinct_unaveraged_frequency_responses():
    dataset = _dataset(retain_timing=False)
    measurement = build_discovery_measurement_adapter(
        dataset.to_discovery_measurement_view()
    )
    layout = build_timing_measurement_block_layout(
        dataset.to_timing_observation_view(), measurement
    )
    linear_model = build_discovery_linear_model(
        dataset.to_discovery_det_timing_design_view(),
        dataset.to_discovery_fourier_view(),
        n_dm_fourier_modes=1,
        n_chromatic_fourier_modes=0,
        n_achromatic_robustness_fourier_modes=0,
        timing_prior=None,
    )
    design_matrix = linear_model.evaluate_design_matrix(_parameters(linear_model))

    np.testing.assert_array_equal(layout.row_indices_by_block[0], [0, 1])
    assert not np.array_equal(
        np.asarray(design_matrix[0]), np.asarray(design_matrix[1])
    )


def test_chromatic_design_and_powerlaw_covariance_are_jittable_and_differentiable():
    dataset = _dataset(retain_timing=False)
    linear_model = build_discovery_linear_model(
        dataset.to_discovery_det_timing_design_view(),
        dataset.to_discovery_fourier_view(),
        n_dm_fourier_modes=0,
        n_chromatic_fourier_modes=2,
        n_achromatic_robustness_fourier_modes=0,
        timing_prior=None,
    )
    alpha_name = "J1234+5678_chromaticGP_alpha"
    amplitude_name = "J1234+5678_chromaticGP_log10_A"
    gamma_name = "J1234+5678_chromaticGP_gamma"

    def objective(alpha, log10_amplitude, gamma):
        parameters = {
            alpha_name: alpha,
            amplitude_name: log10_amplitude,
            gamma_name: gamma,
        }
        design_matrix = linear_model.evaluate_design_matrix(parameters)
        covariance = linear_model.evaluate_coefficient_covariance(parameters)
        return jnp.sum(design_matrix**2) + jnp.linalg.slogdet(covariance)[1]

    value, gradients = jax.jit(jax.value_and_grad(objective, argnums=(0, 1, 2)))(
        3.5, -13.5, 4.2
    )
    assert np.isfinite(value)
    assert all(np.isfinite(gradient) and gradient != 0.0 for gradient in gradients)


def test_timing_prior_alignment_and_component_choices_are_explicit():
    dataset = _dataset()
    with pytest.raises(ValueError, match="required for retained timing"):
        build_discovery_linear_model(
            dataset.to_discovery_det_timing_design_view(),
            dataset.to_discovery_fourier_view(),
            n_dm_fourier_modes=0,
            n_chromatic_fourier_modes=0,
            n_achromatic_robustness_fourier_modes=0,
            timing_prior=None,
        )
    for prior, message in (
        (
            TimingPrior(
                labels=tuple(reversed(dataset.timing_design_labels)),
                units=dataset.timing_design_units,
                covariance=np.eye(2),
            ),
            "labels",
        ),
        (
            TimingPrior(
                labels=dataset.timing_design_labels,
                units=("wrong", "units"),
                covariance=np.eye(2),
            ),
            "units",
        ),
    ):
        with pytest.raises(ValueError, match=message):
            build_discovery_linear_model(
                dataset.to_discovery_det_timing_design_view(),
                dataset.to_discovery_fourier_view(),
                n_dm_fourier_modes=0,
                n_chromatic_fourier_modes=0,
                n_achromatic_robustness_fourier_modes=0,
                timing_prior=prior,
            )
    empty_dataset = _dataset(retain_timing=False)
    empty = build_discovery_linear_model(
        empty_dataset.to_discovery_det_timing_design_view(),
        empty_dataset.to_discovery_fourier_view(),
        n_dm_fourier_modes=0,
        n_chromatic_fourier_modes=0,
        n_achromatic_robustness_fourier_modes=0,
        timing_prior=None,
    )
    assert empty.parameter_names == ()
    assert empty.n_design_coeffs == 0
    assert empty.evaluate_design_matrix({}).shape == (4, 0)
    assert empty.evaluate_coefficient_covariance({}).shape == (0, 0)
    rng = np.random.default_rng(17)
    rng_state = rng.bit_generator.state
    assert empty.simulate_design_coeffs({}, rng=rng).shape == (0,)
    assert rng.bit_generator.state == rng_state


def test_linear_model_checks_external_discovery_output_shapes():
    dataset = _dataset(retain_timing=False)
    linear_model = build_discovery_linear_model(
        dataset.to_discovery_det_timing_design_view(),
        dataset.to_discovery_fourier_view(),
        n_dm_fourier_modes=1,
        n_chromatic_fourier_modes=0,
        n_achromatic_robustness_fourier_modes=0,
        timing_prior=None,
    )
    parameters = _parameters(linear_model)

    bad_design = replace(linear_model, _design_matrix=np.zeros((3, 2)))
    with pytest.raises(ValueError, match="design matrix must have shape"):
        bad_design.evaluate_design_matrix(parameters)

    bad_covariance = replace(
        linear_model,
        coefficient_prior=SimpleNamespace(getN=lambda _: np.ones(1)),
    )
    with pytest.raises(ValueError, match="coefficient covariance must have shape"):
        bad_covariance.evaluate_coefficient_covariance(parameters)
