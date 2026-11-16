from dataclasses import FrozenInstanceError, replace
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from psrspin.config import (
    EcorrAllValuesSelectionConfig,
    FlatTimingConfig,
    GaussianTimingConfig,
    MeasurementConfig,
    SelectedFourierGPConfig,
)
from psrspin.observations import SpinPulsar
from psrspin.observations.design import (
    build_discovery_linear_model,
)
from psrspin.observations.measurement_noise import (
    build_discovery_measurement_adapter,
)
from psrspin.observations.timing_blocks import build_timing_measurement_block_layout


def _spin_pulsar(*, retain_timing: bool = True) -> SpinPulsar:
    from discovery.pulsar import Pulsar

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
    pulsar = Pulsar()
    pulsar.name = "J1234+5678"
    pulsar.residuals = np.array([1.0, -2.0, 3.0, -4.0]) * 1.0e-6
    pulsar.toas = np.array([0.0, 0.0, 10.0, 20.0])
    pulsar.toaerrs = np.array([1.0, 1.5, 2.0, 2.5]) * 1.0e-6
    pulsar.freqs = np.array([700.0, 1400.0, 900.0, 1600.0])
    pulsar.pos = np.array([1.0, 0.0, 0.0])
    pulsar.Mmat = timing_design_matrix
    pulsar.fitpars = timing_labels
    pulsar.flags = {"be": np.array(["A", "A", "B", "B"])}
    return SpinPulsar(
        pulsar=pulsar,
        state_time_s=np.array([0.0, 0.0, 10.0, 20.0]),
        omega_ref_rad_s=2.0 * np.pi * 100.0,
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


def test_selected_fourier_gps_keep_full_span_and_add_overlapping_covariances():
    spin_pulsar = _spin_pulsar(retain_timing=False)
    components = (
        SelectedFourierGPConfig(
            name="systemA", flag="be", values=("A",), n_fourier_modes=2
        ),
        SelectedFourierGPConfig(
            name="sharedBand", flag="be", values=("A", "B"), n_fourier_modes=1
        ),
    )
    model = build_discovery_linear_model(
        spin_pulsar.to_discovery_det_timing_design_view(),
        spin_pulsar.to_discovery_fourier_view(),
        n_dm_fourier_modes=0,
        n_chromatic_fourier_modes=0,
        n_achromatic_robustness_fourier_modes=0,
        timing=FlatTimingConfig(),
        selected_fourier_gps=components,
    )
    assert model.n_design_coeffs == 6
    assert model.component_counts["n_selected_systemA_fourier_modes"] == 2
    parameters = _parameters(model)
    matrix = np.asarray(model.evaluate_design_matrix(parameters))
    times = spin_pulsar.pulsar.toas
    frequencies = np.arange(1, 3) / np.ptp(times)
    basis = np.column_stack(
        [
            func(2 * np.pi * frequency * times)
            for frequency in frequencies
            for func in (np.sin, np.cos)
        ]
    )
    expected = np.column_stack([basis * np.array([1, 1, 0, 0])[:, None], basis[:, :2]])
    np.testing.assert_allclose(matrix, expected, rtol=1e-14, atol=0)
    from discovery import signals

    variance_a = np.asarray(
        signals.powerlaw(np.repeat(frequencies, 2), np.full(4, 1 / 20), -13.5, 4.2)
    )
    variance_band = variance_a[:2]
    expected_covariance = (expected * np.r_[variance_a, variance_band]) @ expected.T
    actual = (
        matrix
        @ np.asarray(model.evaluate_coefficient_covariance(parameters))
        @ matrix.T
    )
    np.testing.assert_allclose(actual, expected_covariance, rtol=1e-13, atol=0)
    assert actual[0, 2] != 0  # A and B share the band GP, not independent copies.

    def variance_at_first_toa(amplitude):
        values = {**parameters, "J1234+5678_systemA_log10_A": amplitude}
        return (
            model.evaluate_design_matrix(values)
            @ model.evaluate_coefficient_covariance(values)
            @ model.evaluate_design_matrix(values).T
        )[0, 0]

    derivative = jax.jit(jax.grad(variance_at_first_toa))(-13.5)
    expected_derivative = 2 * np.log(10) * np.sum(expected[0, :4] ** 2 * variance_a)
    np.testing.assert_allclose(derivative, expected_derivative, rtol=1e-12, atol=0)


@pytest.mark.parametrize("flag,values", [("missing", ("A",)), ("be", ("A", "missing"))])
def test_selected_fourier_gp_rejects_absent_selectors(flag, values):
    spin_pulsar = _spin_pulsar(retain_timing=False)
    with pytest.raises(ValueError, match="absent"):
        build_discovery_linear_model(
            spin_pulsar.to_discovery_det_timing_design_view(),
            spin_pulsar.to_discovery_fourier_view(),
            n_dm_fourier_modes=0,
            n_chromatic_fourier_modes=0,
            n_achromatic_robustness_fourier_modes=0,
            timing=FlatTimingConfig(),
            selected_fourier_gps=(
                SelectedFourierGPConfig(
                    name="selected", flag=flag, values=values, n_fourier_modes=2
                ),
            ),
        )


def _timing_prior(spin_pulsar, covariance):
    return GaussianTimingConfig(
        labels=spin_pulsar.pulsar.fitpars,
        units=spin_pulsar.timing_design_units,
        covariance=covariance,
    )


def _direct_discovery_gp(spin_pulsar, timing_covariance):
    from discovery import matrix, signals

    proxy = SimpleNamespace(
        name=spin_pulsar.pulsar.name,
        toas=spin_pulsar.pulsar.toas,
        freqs=spin_pulsar.pulsar.freqs,
        pos=spin_pulsar.pulsar.pos,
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
            spin_pulsar.pulsar.Mmat,
        )
    )
    return matrix.CompoundGP(gps)


def test_linear_model_containers_are_shallow_frozen_identity_objects():
    spin_pulsar = _spin_pulsar()
    prior = _timing_prior(spin_pulsar, np.eye(2))
    linear_model = build_discovery_linear_model(
        spin_pulsar.to_discovery_det_timing_design_view(),
        spin_pulsar.to_discovery_fourier_view(),
        n_dm_fourier_modes=0,
        n_chromatic_fourier_modes=0,
        n_achromatic_robustness_fourier_modes=0,
        timing=prior,
    )
    assert linear_model == linear_model
    assert linear_model != replace(linear_model)
    with pytest.raises(FrozenInstanceError):
        linear_model.n_design_coeffs = 0


def test_linear_model_matches_discovery_design_and_full_coefficient_covariance():
    spin_pulsar = _spin_pulsar()
    timing_covariance = np.array([[4.0, 0.6], [0.6, 2.0]])
    linear_model = build_discovery_linear_model(
        spin_pulsar.to_discovery_det_timing_design_view(),
        spin_pulsar.to_discovery_fourier_view(),
        n_dm_fourier_modes=2,
        n_chromatic_fourier_modes=1,
        n_achromatic_robustness_fourier_modes=1,
        timing=_timing_prior(spin_pulsar, timing_covariance),
    )
    direct = _direct_discovery_gp(spin_pulsar, timing_covariance)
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
    assert linear_model.n_rows == spin_pulsar.n_rows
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
    spin_pulsar = _spin_pulsar(retain_timing=False)
    build_discovery_linear_model(
        spin_pulsar.to_discovery_det_timing_design_view(),
        spin_pulsar.to_discovery_fourier_view(),
        n_dm_fourier_modes=2,
        n_chromatic_fourier_modes=3,
        n_achromatic_robustness_fourier_modes=4,
        timing=FlatTimingConfig(),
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
    spin_pulsar = _spin_pulsar()
    timing_covariance = np.array([[4.0, 0.6], [0.6, 2.0]])
    linear_model = build_discovery_linear_model(
        spin_pulsar.to_discovery_det_timing_design_view(),
        spin_pulsar.to_discovery_fourier_view(),
        n_dm_fourier_modes=0,
        n_chromatic_fourier_modes=0,
        n_achromatic_robustness_fourier_modes=0,
        timing=_timing_prior(spin_pulsar, timing_covariance),
    )

    design_matrix = linear_model.evaluate_design_matrix({})
    coefficient_covariance = linear_model.evaluate_coefficient_covariance({})
    np.testing.assert_array_equal(design_matrix, spin_pulsar.pulsar.Mmat)
    np.testing.assert_array_equal(coefficient_covariance, timing_covariance)
    assert linear_model.gaussian_design_labels == ("A1", "DMX_0001")
    assert linear_model.gaussian_design_units == ("1 / (Hz lsec)", "s / (pc / cm3)")
    assert set(linear_model.gaussian_design_labels).isdisjoint({"Offset", "F0", "F1"})
    assert linear_model.parameter_names == ()
    assert linear_model.n_improper_flat_coefficients == 0
    assert linear_model.improper_flat_design_matrix.shape == (spin_pulsar.n_rows, 0)
    assert linear_model.improper_flat_component_names == ()


@pytest.mark.parametrize("n_dm_modes", (0, 2), ids=("flat-only", "flat-and-dm"))
@pytest.mark.parametrize("retain_units", (True, False), ids=("units", "no-units"))
def test_flat_timing_preserves_columns_without_changing_proper_gp(
    n_dm_modes, retain_units
):
    spin_pulsar = _spin_pulsar()
    if not retain_units:
        spin_pulsar = replace(spin_pulsar, timing_design_units=None)
    linear_model = build_discovery_linear_model(
        spin_pulsar.to_discovery_det_timing_design_view(),
        spin_pulsar.to_discovery_fourier_view(),
        n_dm_fourier_modes=n_dm_modes,
        n_chromatic_fourier_modes=0,
        n_achromatic_robustness_fourier_modes=0,
        timing=FlatTimingConfig(),
    )
    # Removing the retained timing columns must leave exactly the same proper
    # Fourier process. Flat coefficients carry no proper covariance in Phi.
    reference_pulsar = _spin_pulsar(retain_timing=False)
    reference = build_discovery_linear_model(
        reference_pulsar.to_discovery_det_timing_design_view(),
        reference_pulsar.to_discovery_fourier_view(),
        n_dm_fourier_modes=n_dm_modes,
        n_chromatic_fourier_modes=0,
        n_achromatic_robustness_fourier_modes=0,
        timing=FlatTimingConfig(),
    )
    parameters = _parameters(linear_model)
    assert linear_model.parameter_names == reference.parameter_names
    np.testing.assert_array_equal(
        linear_model.evaluate_design_matrix(parameters),
        reference.evaluate_design_matrix(parameters),
    )
    np.testing.assert_array_equal(
        linear_model.evaluate_coefficient_covariance(parameters),
        reference.evaluate_coefficient_covariance(parameters),
    )
    assert linear_model.n_design_coeffs == 2 * n_dm_modes
    assert linear_model.gaussian_design_labels == ()
    assert linear_model.gaussian_design_units == ()
    assert linear_model.component_counts["n_timing_coefficients"] == 0
    assert linear_model.n_improper_flat_coefficients == 2
    assert linear_model.improper_flat_design_matrix is spin_pulsar.pulsar.Mmat
    assert linear_model.improper_flat_component_names == spin_pulsar.pulsar.fitpars


@pytest.mark.parametrize("n_dm_modes", (0, 2))
def test_flat_mode_without_retained_timing_columns_is_a_no_op(n_dm_modes):
    spin_pulsar = _spin_pulsar(retain_timing=False)
    linear_model = build_discovery_linear_model(
        spin_pulsar.to_discovery_det_timing_design_view(),
        spin_pulsar.to_discovery_fourier_view(),
        n_dm_fourier_modes=n_dm_modes,
        n_chromatic_fourier_modes=0,
        n_achromatic_robustness_fourier_modes=0,
        timing=FlatTimingConfig(),
    )
    parameters = _parameters(linear_model)
    n_proper = 2 * n_dm_modes
    assert linear_model.evaluate_design_matrix(parameters).shape == (4, n_proper)
    assert linear_model.evaluate_coefficient_covariance(parameters).shape == (
        n_proper,
        n_proper,
    )
    assert linear_model.n_improper_flat_coefficients == 0
    assert linear_model.improper_flat_design_matrix.shape == (4, 0)
    assert linear_model.improper_flat_component_names == ()


@pytest.mark.parametrize("missing", ("columns", "units"))
def test_gaussian_mode_requires_matching_retained_columns_and_units(missing):
    spin_pulsar = _spin_pulsar()
    timing = _timing_prior(spin_pulsar, np.eye(2))
    if missing == "columns":
        spin_pulsar = _spin_pulsar(retain_timing=False)
    else:
        spin_pulsar = replace(spin_pulsar, timing_design_units=None)

    with pytest.raises(ValueError, match="must match retained PINT"):
        build_discovery_linear_model(
            spin_pulsar.to_discovery_det_timing_design_view(),
            spin_pulsar.to_discovery_fourier_view(),
            n_dm_fourier_modes=0,
            n_chromatic_fourier_modes=0,
            n_achromatic_robustness_fourier_modes=0,
            timing=timing,
        )


def test_coeval_rows_keep_distinct_unaveraged_frequency_responses():
    spin_pulsar = _spin_pulsar(retain_timing=False)
    measurement = build_discovery_measurement_adapter(
        spin_pulsar,
        config=MeasurementConfig(
            selection_flag="be",
            equad_convention="t2equad",
            ecorr_selection=(
                EcorrAllValuesSelectionConfig(kind="all_values", flag="be"),
            ),
        ),
    )
    layout = build_timing_measurement_block_layout(
        spin_pulsar.to_timing_observation_view(), measurement
    )
    linear_model = build_discovery_linear_model(
        spin_pulsar.to_discovery_det_timing_design_view(),
        spin_pulsar.to_discovery_fourier_view(),
        n_dm_fourier_modes=1,
        n_chromatic_fourier_modes=0,
        n_achromatic_robustness_fourier_modes=0,
        timing=FlatTimingConfig(),
    )
    design_matrix = linear_model.evaluate_design_matrix(_parameters(linear_model))

    np.testing.assert_array_equal(layout.row_indices_by_block[0], [0, 1])
    assert not np.array_equal(
        np.asarray(design_matrix[0]), np.asarray(design_matrix[1])
    )


def test_chromatic_design_and_powerlaw_covariance_are_jittable_and_differentiable():
    spin_pulsar = _spin_pulsar(retain_timing=False)
    linear_model = build_discovery_linear_model(
        spin_pulsar.to_discovery_det_timing_design_view(),
        spin_pulsar.to_discovery_fourier_view(),
        n_dm_fourier_modes=0,
        n_chromatic_fourier_modes=2,
        n_achromatic_robustness_fourier_modes=0,
        timing=FlatTimingConfig(),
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
    spin_pulsar = _spin_pulsar()
    for prior, message in (
        (
            GaussianTimingConfig(
                labels=tuple(reversed(spin_pulsar.pulsar.fitpars)),
                units=spin_pulsar.timing_design_units,
                covariance=np.eye(2),
            ),
            "labels",
        ),
        (
            GaussianTimingConfig(
                labels=spin_pulsar.pulsar.fitpars,
                units=("wrong", "units"),
                covariance=np.eye(2),
            ),
            "units",
        ),
    ):
        with pytest.raises(ValueError, match=message):
            build_discovery_linear_model(
                spin_pulsar.to_discovery_det_timing_design_view(),
                spin_pulsar.to_discovery_fourier_view(),
                n_dm_fourier_modes=0,
                n_chromatic_fourier_modes=0,
                n_achromatic_robustness_fourier_modes=0,
                timing=prior,
            )
    empty_spin_pulsar = _spin_pulsar(retain_timing=False)
    empty = build_discovery_linear_model(
        empty_spin_pulsar.to_discovery_det_timing_design_view(),
        empty_spin_pulsar.to_discovery_fourier_view(),
        n_dm_fourier_modes=0,
        n_chromatic_fourier_modes=0,
        n_achromatic_robustness_fourier_modes=0,
        timing=FlatTimingConfig(),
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
    spin_pulsar = _spin_pulsar(retain_timing=False)
    linear_model = build_discovery_linear_model(
        spin_pulsar.to_discovery_det_timing_design_view(),
        spin_pulsar.to_discovery_fourier_view(),
        n_dm_fourier_modes=1,
        n_chromatic_fourier_modes=0,
        n_achromatic_robustness_fourier_modes=0,
        timing=FlatTimingConfig(),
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
