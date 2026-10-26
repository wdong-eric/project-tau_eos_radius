from pathlib import Path

import numpy as np
import pytest

from psrspin.config import EcorrAllValuesSelectionConfig, MeasurementConfig
from psrspin.observations import SpinPulsar
from psrspin.observations.measurement_noise import (
    build_discovery_measurement_adapter,
)
from psrspin.observations.timing_blocks import build_timing_measurement_block_layout

PINT_DATA = Path(__file__).parent / "data" / "pint"
PARFILE = PINT_DATA / "binary_bt.par"
TIMFILE = PINT_DATA / "binary_bt.tim"


def _manual_spin_pulsar(**overrides) -> SpinPulsar:
    from discovery.pulsar import Pulsar

    pulsar = Pulsar()
    pulsar.name = "J1234+5678"
    pulsar.residuals = np.array([1.0e-6, -2.0e-6, 3.0e-6])
    pulsar.toas = np.array([0.4, 8640.5, 17280.6])
    pulsar.toaerrs = np.array([1.0e-6, 2.0e-6, 1.5e-6])
    pulsar.freqs = np.array([1400.0, 1200.0, 1600.0])
    pulsar.pos = np.array([1.0, 0.0, 0.0])
    pulsar.Mmat = np.array([[1.0], [2.0], [3.0]])
    pulsar.fitpars = ("A1",)
    pulsar.flags = {"be": np.array(["A", "B", "A"])}
    state_time_s = overrides.pop("state_time_s", np.array([0.0, 8640.0, 17280.0]))
    omega_ref_rad_s = overrides.pop("omega_ref_rad_s", 200.0)
    timing_design_units = overrides.pop("timing_design_units", ("s / lsec",))
    for name, value in overrides.items():
        setattr(pulsar, name, value)
    return SpinPulsar(pulsar, state_time_s, omega_ref_rad_s, timing_design_units)


@pytest.fixture
def discovery_pulsar():
    pulsar = _manual_spin_pulsar().pulsar
    pulsar.flags = {}
    return pulsar


@pytest.mark.parametrize(
    "flags",
    [
        {},
        {
            "be": np.array([" A", "B ", " A"]),
            "Group": np.array(["G1", None, "G2"], dtype=object),
            "optional": np.array(["", " ", "tag"]),
        },
    ],
    ids=["empty", "partial-and-exact-values"],
)
def test_spin_pulsar_preserves_optional_flags(discovery_pulsar, flags):
    expected = {name: values.copy() for name, values in flags.items()}
    discovery_pulsar.flags = flags

    wrapped = SpinPulsar(discovery_pulsar, np.array([0.0, 8640.0, 17280.0]), 200.0)

    assert wrapped.pulsar.flags is flags
    assert wrapped.pulsar.flags.keys() == expected.keys()
    for name, values in expected.items():
        np.testing.assert_array_equal(wrapped.pulsar.flags[name], values)


@pytest.mark.parametrize(
    ("flags", "error", "message"),
    [
        ({None: np.array(["A", "B", "A"])}, ValueError, "nonblank string"),
        ({" ": np.array(["A", "B", "A"])}, ValueError, "nonblank string"),
        ({"be": np.array(["A", "B"])}, ValueError, r"'be'.*size 3"),
        (
            {"be": np.array([["A"], ["B"], ["A"]])},
            ValueError,
            r"'be'.*1-dimensional",
        ),
        (
            {"be": np.array(["A", 7, "B"], dtype=object)},
            TypeError,
            r"'be'.*strings or None",
        ),
        (
            {"be": np.array([b"A", b"B", b"A"])},
            TypeError,
            r"'be'.*strings or None",
        ),
    ],
)
def test_spin_pulsar_rejects_invalid_flags(discovery_pulsar, flags, error, message):
    discovery_pulsar.flags = flags

    with pytest.raises(error, match=message):
        SpinPulsar(discovery_pulsar, np.array([0.0, 8640.0, 17280.0]), 200.0)


@pytest.mark.parametrize("selection_flag", ["be", "group"])
def test_spin_pulsar_measurement_view_preserves_covariance(
    discovery_pulsar, selection_flag
):
    # Each selection has one shared ECORR epoch and one singleton, but pairs
    # different rows. Negative SSB times remain on the original relative clock.
    original_toas = np.array([-2.0, -1.75, -1.5])
    state_time_s = np.array([0.0, 0.25, 0.5])
    flags = {
        "be": np.array(["A", "B", "A"]),
        "group": np.array(["C", "C", "D"]),
        "optional": np.array([None, "tag", None], dtype=object),
    }
    discovery_pulsar.toas = original_toas.copy()
    discovery_pulsar.flags = flags
    wrapped = SpinPulsar(discovery_pulsar, state_time_s, 200.0)
    view = wrapped.to_discovery_measurement_view(selection_flag=selection_flag)
    np.testing.assert_array_equal(view.toas, original_toas)
    assert view.toas.dtype == np.dtype(np.float64)
    assert view.backend_flags is flags[selection_flag]
    np.testing.assert_array_equal(discovery_pulsar.toas, original_toas)
    np.testing.assert_array_equal(
        wrapped.to_discovery_fourier_view().toas, original_toas
    )
    np.testing.assert_array_equal(
        wrapped.to_timing_observation_view().state_time_s, state_time_s
    )

    adapter = build_discovery_measurement_adapter(
        wrapped,
        config=MeasurementConfig(
            selection_flag=selection_flag,
            equad_convention="t2equad",
            ecorr_selection=(
                EcorrAllValuesSelectionConfig(kind="all_values", flag=selection_flag),
            ),
        ),
    )
    parameters = {
        name: 1.1 + 0.1 * index if name.endswith("_efac") else -6.5 + 0.05 * index
        for index, name in enumerate(adapter.parameter_names)
    }
    evaluation = adapter.evaluate(parameters)
    covariance = np.diag(np.asarray(evaluation.diagonal_variance_s2))
    for rows, variance in zip(
        adapter.ecorr_support_rows,
        np.asarray(evaluation.ecorr_coefficient_variance_s2),
        strict=True,
    ):
        covariance[np.ix_(rows, rows)] += variance

    # All three rows lie in one epoch. Build the independent dense covariance
    # from EFAC, T2EQUAD, and equal selected flags, including singleton ECORR.
    expected = np.zeros((3, 3))
    for backend in np.unique(flags[selection_flag]):
        rows = np.flatnonzero(flags[selection_flag] == backend)
        prefix = f"J1234+5678_{backend}_"
        expected[rows, rows] = parameters[prefix + "efac"] ** 2 * (
            discovery_pulsar.toaerrs[rows] ** 2
            + 10.0 ** (2 * parameters[prefix + "log10_t2equad"])
        )
        ecorr_name = f"J1234+5678_{selection_flag}_{backend}_log10_ecorr"
        expected[np.ix_(rows, rows)] += 10.0 ** (2 * parameters[ecorr_name])
    np.testing.assert_allclose(covariance, expected, rtol=1.0e-14, atol=0.0)
    paired_row = 2 if selection_flag == "be" else 1
    singleton_row = 1 if selection_flag == "be" else 2
    assert covariance[0, paired_row] > 0.0
    assert covariance[0, singleton_row] == 0.0


@pytest.mark.parametrize(
    "flags",
    [
        {},
        {"be": np.array(["A", None, "B"], dtype=object)},
        {"be": np.array(["A", " ", "B"])},
    ],
    ids=["missing", "partial", "blank"],
)
def test_spin_pulsar_measurement_view_requires_complete_selection(
    discovery_pulsar, flags
):
    discovery_pulsar.flags = flags
    wrapped = SpinPulsar(discovery_pulsar, np.array([0.0, 8640.0, 17280.0]), 200.0)

    with pytest.raises(ValueError, match="Measurement flag 'be'"):
        wrapped.to_discovery_measurement_view(selection_flag="be")


@pytest.mark.parametrize(
    ("toas", "backends", "expected_bins", "expected_supports"),
    [
        (
            np.array([0.0, np.nextafter(1.0, np.inf), 2.25]),
            np.array(["A", "A", "B"]),
            [0, 1, 2],
            [[0], [1], [2]],
        ),
        (
            np.array([-0.125, 0.0, np.nextafter(1.0, np.inf)]),
            np.array(["B", "A", "A"]),
            [0, 0, 1],
            [[1], [2], [0]],
        ),
    ],
    ids=["global", "per-backend"],
)
def test_spin_pulsar_preserves_epochs_near_one_second_boundary(
    discovery_pulsar, toas, backends, expected_bins, expected_supports
):
    from discovery import signals

    # A float64 translation can round a separation just above one second down
    # to exactly one second. Passing through the relative clock preserves both
    # the global physical grouping and the selected-row ECORR epochs.
    discovery_pulsar.toas = toas.copy()
    discovery_pulsar.flags = {"be": backends}
    wrapped = SpinPulsar(discovery_pulsar, np.array([0.0, 0.5, 1.0]), 200.0)

    view = wrapped.to_discovery_measurement_view(selection_flag="be")
    np.testing.assert_array_equal(view.toas, toas)
    np.testing.assert_array_equal(signals.quantize(view.toas), expected_bins)
    adapter = build_discovery_measurement_adapter(
        wrapped,
        config=MeasurementConfig(
            selection_flag="be",
            equad_convention="t2equad",
            ecorr_selection=(
                EcorrAllValuesSelectionConfig(kind="all_values", flag="be"),
            ),
        ),
    )
    assert [rows.tolist() for rows in adapter.ecorr_support_rows] == expected_supports
    np.testing.assert_array_equal(discovery_pulsar.toas, toas)


@pytest.fixture(scope="module")
def pint_spin_pulsar(tmp_path_factory) -> SpinPulsar:
    return SpinPulsar.from_partim(
        PARFILE,
        TIMFILE,
        timing_engine="pint",
        feather_path=tmp_path_factory.mktemp("pint") / "pulsar.feather",
        allow_reduced_precision=True,
    )


def test_spin_pulsar_validation_is_eager_and_non_mutating():
    state_time_s = np.array([1.0, 8640.0, 17280.0])

    with pytest.raises(ValueError, match="must start at zero"):
        _manual_spin_pulsar(state_time_s=state_time_s)
    np.testing.assert_array_equal(state_time_s, [1.0, 8640.0, 17280.0])


def test_spin_pulsar_preserves_nonblank_identifiers_exactly():
    spin_pulsar = _manual_spin_pulsar(
        name=" J1234+5678 ",
        flags={"be": np.array([" A", "B ", " A"])},
    )

    assert spin_pulsar.pulsar.name == " J1234+5678 "
    np.testing.assert_array_equal(spin_pulsar.pulsar.flags["be"], [" A", "B ", " A"])


def test_spin_pulsar_requires_one_scalar_reference_frequency():
    with pytest.raises(ValueError, match="must be a finite positive scalar"):
        _manual_spin_pulsar(omega_ref_rad_s=np.array([200.0, 201.0, 200.0]))


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        (
            {"residuals": np.array([1.0e-6, np.nan, 3.0e-6])},
            "pulsar.residuals must be a finite",
        ),
        (
            {"toas": np.array([0.4, 8640.5])},
            "pulsar.toas must be a finite 1-dimensional array of size 3",
        ),
        (
            {"toaerrs": np.array([1.0, 0.0, 1.0])},
            "must be positive",
        ),
        (
            {"state_time_s": np.array([0.0, 2.0, 1.0])},
            "chronologically nondecreasing",
        ),
        ({"omega_ref_rad_s": np.nan}, "must be a finite positive scalar"),
        ({"name": None}, "pulsar.name must be a nonblank string"),
        ({"timing_design_units": ("",)}, "must be nonblank"),
        (
            {
                "Mmat": np.column_stack(
                    [np.arange(3.0), np.arange(3.0)]
                ),
                "fitpars": ("A1", "F0"),
                "timing_design_units": ("s / lsec", "s / Hz"),
            },
            "duplicate physical-model ownership",
        ),
        (
            {"pos": np.array([1.0, 1.0, 0.0])},
            "must be a unit vector",
        ),
    ],
)
def test_spin_pulsar_diagnoses_semantic_or_alignment_errors(overrides, message):
    with pytest.raises(ValueError, match=message):
        _manual_spin_pulsar(**overrides)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        (
            {"fitpars": (None,)},
            "pulsar.fitpars values must be strings",
        ),
    ],
)
def test_spin_pulsar_rejects_missing_or_lossily_coerced_metadata(overrides, message):
    with pytest.raises(TypeError, match=message):
        _manual_spin_pulsar(**overrides)


def test_pint_adapter_builds_distinct_row_and_state_clocks(pint_spin_pulsar):
    spin_pulsar = pint_spin_pulsar

    assert spin_pulsar.pulsar.name == "J1234+5678"
    # The fixture is deliberately unsorted; every row product follows the one
    # stable physical-time permutation.
    np.testing.assert_array_equal(spin_pulsar.pulsar.flags["be"], ["A", "B", "A"])
    np.testing.assert_allclose(spin_pulsar.pulsar.freqs, [1400.0, 1200.0, 1600.0])
    np.testing.assert_allclose(spin_pulsar.pulsar.toaerrs, [1.0e-6, 2.0e-6, 1.5e-6])
    np.testing.assert_allclose(spin_pulsar.omega_ref_rad_s, 2.0 * np.pi * 100.0)
    assert spin_pulsar.state_time_s[0] == 0.0
    assert np.all(np.diff(spin_pulsar.state_time_s) > 0.0)

    # The BT binary delay makes the unaveraged SSB row clock visibly distinct
    # from the full-delay-corrected physical state clock.
    # Enterprise rounds the absolute SSB clock before rebasing. Allow one
    # float64-seconds spacing at this fixture's MJD in addition to the native
    # reference tolerance; the emission clock is checked separately against PINT.
    ssb_spacing_s = np.spacing(np.float64(58000.0 * 86400.0))
    np.testing.assert_allclose(
        spin_pulsar.pulsar.toas - spin_pulsar.state_time_s,
        [0.91088714, 0.97109381, 0.65704964],
        rtol=0.0,
        atol=3.0e-7 + ssb_spacing_s,
    )
    np.testing.assert_allclose(np.sum(spin_pulsar.pulsar.residuals), 0.0, atol=1.0e-12)
    assert spin_pulsar.pulsar.fitpars == ("A1",)
    assert spin_pulsar.timing_design_units == ("1 / (Hz lsec)",)
    np.testing.assert_allclose(np.linalg.norm(spin_pulsar.pulsar.pos), 1.0)


@pytest.mark.parametrize(
    "pulse_number_offset",
    [None, 0, 1_000_000],
    ids=["nearest-pulse", "pulse-numbers", "shifted-pulse-number-origin"],
)
def test_pint_phase_gauge_preserves_residual_differences(tmp_path, pulse_number_offset):
    import astropy.units as u
    from pint.models import get_model_and_toas
    from pint.residuals import Residuals

    # The fixture declares PINT's offline ephemeris in the par file.
    par = PARFILE
    tim = TIMFILE
    model, toas = get_model_and_toas(par, tim, usepickle=False, limits="error")
    if pulse_number_offset is not None:
        toas.compute_pulse_numbers(model)
        toas.table["pulse_number"] += pulse_number_offset
        tim = tmp_path / "pulse_numbered.tim"
        toas.write_TOA_file(tim, include_pn=True, include_info=False)
        model, toas = get_model_and_toas(par, tim, usepickle=False, limits="error")

    residuals = Residuals(toas, model, subtract_mean=False, use_weighted_mean=False)
    expected_track_mode = (
        "nearest" if pulse_number_offset is None else "use_pulse_numbers"
    )
    assert residuals.track_mode == expected_track_mode
    raw_s = np.asarray(
        residuals.calc_time_resids(calctype="modelF0", subtract_mean=False).to_value(u.s)
    )
    mean_s = np.mean(raw_s)
    weighted_mean_s = np.average(raw_s, weights=toas.get_errors().to_value(u.s) ** -2)
    assert abs(mean_s - weighted_mean_s) > 1.0e-5

    spin_pulsar = SpinPulsar.from_partim(
        par,
        tim,
        timing_engine="pint",
        feather_path=tmp_path / "pulsar.feather",
        allow_reduced_precision=True,
    )
    # The deliberately unsorted fixture has this known state-time permutation.
    # Check its row identities before comparing the independently computed oracle.
    np.testing.assert_array_equal(
        toas.get_freqs().to_value(u.MHz), [1600.0, 1400.0, 1200.0]
    )
    np.testing.assert_array_equal(spin_pulsar.pulsar.freqs, [1400.0, 1200.0, 1600.0])
    raw_s = raw_s[[1, 2, 0]]

    # The shifted case subtracts a 10^4 s gauge in float64 on reduced-precision
    # platforms. Allow cancellation roundoff, well below the 0.01 s pulse period.
    atol_s = 2.0e-11
    np.testing.assert_allclose(
        spin_pulsar.pulsar.residuals - raw_s, -mean_s, rtol=0.0, atol=atol_s
    )
    np.testing.assert_allclose(np.mean(spin_pulsar.pulsar.residuals), 0.0, rtol=0.0, atol=atol_s)

    # Do not reduce differences modulo the pulse period: that would hide a
    # row-dependent cycle slip in PINT's nearest-pulse path.
    np.testing.assert_allclose(
        spin_pulsar.pulsar.residuals[:, None] - spin_pulsar.pulsar.residuals[None, :],
        raw_s[:, None] - raw_s[None, :],
        rtol=0.0,
        atol=atol_s,
    )


def test_pint_adapter_preserves_all_resolved_flags_in_physical_row_order(
    tmp_path, pint_spin_pulsar
):
    tim = tmp_path / "flags.tim"
    tim.write_text(
        "FORMAT 1\n"
        "fake 1600.0 58000.300000000000 1.5 @ -be A -group G2\n"
        "fake 1400.0 58000.100000000000 1.0 @ -be A -group G1 -tag KeepCase\n"
        "fake 1200.0 58000.200000000000 2.0 @ -be B -group G2\n"
    )
    spin_pulsar = SpinPulsar.from_partim(
        PARFILE,
        tim,
        timing_engine="pint",
        feather_path=tmp_path / "pulsar.feather",
        allow_reduced_precision=True,
    )

    np.testing.assert_array_equal(spin_pulsar.pulsar.freqs, [1400.0, 1200.0, 1600.0])
    np.testing.assert_array_equal(spin_pulsar.pulsar.flags["be"], ["A", "B", "A"])
    np.testing.assert_array_equal(
        spin_pulsar.pulsar.flags["group"], ["G1", "G2", "G2"]
    )
    np.testing.assert_array_equal(
        spin_pulsar.pulsar.flags["tag"], ["KeepCase", None, None]
    )
    np.testing.assert_array_equal(
        spin_pulsar.pulsar.residuals, pint_spin_pulsar.pulsar.residuals
    )
    for flag, expected in (
        ("be", ["A", "B", "A"]),
        ("group", ["G1", "G2", "G2"]),
    ):
        view = spin_pulsar.to_discovery_measurement_view(selection_flag=flag)
        np.testing.assert_array_equal(view.backend_flags, expected)
    with pytest.raises(ValueError, match="Measurement flag 'tag'.*every TOA"):
        spin_pulsar.to_discovery_measurement_view(selection_flag="tag")


def test_pint_adapter_leaves_selected_flag_coverage_to_measurement_view(tmp_path):
    tim = tmp_path / "missing_backend.tim"
    tim.write_text(TIMFILE.read_text().replace(" -be B", ""))

    spin_pulsar = SpinPulsar.from_partim(
        PARFILE,
        tim,
        timing_engine="pint",
        feather_path=tmp_path / "pulsar.feather",
        allow_reduced_precision=True,
    )

    np.testing.assert_array_equal(spin_pulsar.pulsar.flags["be"], ["A", None, "A"])
    with pytest.raises(ValueError, match="Measurement flag 'be'.*every TOA"):
        spin_pulsar.to_discovery_measurement_view(selection_flag="be")


def test_pint_residual_and_physical_observation_row_share_the_phase_sign(
    tmp_path, pint_spin_pulsar
):
    from pint.pulsar_mjd import time_from_mjd_string

    shifted_tim = tmp_path / "shifted.tim"
    native_mjd = "58000.200000000000"
    shifted_native_mjd = "58000.200000011574"
    shifted_text = TIMFILE.read_text().replace(native_mjd, shifted_native_mjd)
    assert shifted_text != TIMFILE.read_text()
    shifted_tim.write_text(shifted_text)

    shifted = SpinPulsar.from_partim(
        PARFILE,
        shifted_tim,
        timing_engine="pint",
        feather_path=tmp_path / "shifted.feather",
        allow_reduced_precision=True,
    )
    row = int(np.flatnonzero(pint_spin_pulsar.pulsar.flags["be"] == "B").item())
    shifted_row = int(np.flatnonzero(shifted.pulsar.flags["be"] == "B").item())
    assert shifted_row == row

    input_shift_s = (
        time_from_mjd_string(shifted_native_mjd, scale="tdb")
        - time_from_mjd_string(native_mjd, scale="tdb")
    ).to_value("s")
    residual_shift_s = shifted.pulsar.residuals[row] - pint_spin_pulsar.pulsar.residuals[row]
    assert input_shift_s > 0.0
    assert residual_shift_s > 0.0
    centered_input_shift_s = input_shift_s * (1.0 - 1.0 / shifted.n_rows)
    np.testing.assert_allclose(
        residual_shift_s, centered_input_shift_s, rtol=5.0e-4, atol=1.0e-10
    )

    measurement = build_discovery_measurement_adapter(
        shifted,
        config=MeasurementConfig(
            selection_flag="be",
            equad_convention="t2equad",
            ecorr_selection=(
                EcorrAllValuesSelectionConfig(kind="all_values", flag="be"),
            ),
        ),
    )
    measurement_parameters = {
        name: 1.0 if name.endswith("_efac") else -20.0
        for name in measurement.parameter_names
    }
    layout = build_timing_measurement_block_layout(
        shifted.to_timing_observation_view(), measurement
    )
    measurement_blocks = layout.evaluate(
        measurement.evaluate(measurement_parameters), n_states=3
    )
    block = next(
        index for index, rows in enumerate(layout.row_indices_by_block) if row in rows
    )
    row_in_block = int(np.flatnonzero(layout.row_indices_by_block[block] == row)[0])
    h_phase = measurement_blocks.H_padded[block, row_in_block, 0]
    omega_ref = shifted.omega_ref_rad_s
    np.testing.assert_allclose(h_phase, -1.0 / omega_ref, rtol=0.0, atol=0.0)

    # A later observed TOA gives a positive residual.  With
    # delta_phi = phi - phi_ref, that timing displacement corresponds to a
    # negative phase displacement and the negative H maps it back to seconds.
    delta_phase_rad = -omega_ref * residual_shift_s
    assert delta_phase_rad < 0.0
    np.testing.assert_allclose(
        h_phase * delta_phase_rad, residual_shift_s, rtol=2.0e-16, atol=0.0
    )


def test_pint_adapter_rejects_unacknowledged_reduced_precision(tmp_path):
    if np.finfo(np.longdouble).nmant > np.finfo(np.float64).nmant:
        pytest.skip("this platform provides extended-precision np.longdouble")
    with pytest.raises(RuntimeError, match="allow_reduced_precision=True"):
        SpinPulsar.from_partim(
            PARFILE,
            TIMFILE,
            timing_engine="pint",
            feather_path=tmp_path / "pulsar.feather",
        )





@pytest.mark.parametrize(
    ("par_suffix", "tim_replace", "message"),
    [
        ("EFAC -be A 1.1\n", None, "PINT noise/scaled-error components"),
        ("PHOFF 0.1 1\n", None, "PhaseOffset/PHOFF"),
        (
            None,
            "fake 1200.0 58000.200000000000 2.0 @ -be B -pn 1234",
            "partial pulse-number coverage",
        ),
        (
            None,
            "ALL_WIDEBAND",
            "wideband TOAs are not supported",
        ),
    ],
)
def test_pint_adapter_rejects_overlapping_or_ambiguous_input_semantics(
    tmp_path, par_suffix, tim_replace, message
):
    par = tmp_path / "test.par"
    tim = tmp_path / "test.tim"
    par.write_text(PARFILE.read_text() + (par_suffix or ""))
    tim_text = TIMFILE.read_text()
    if tim_replace == "ALL_WIDEBAND":
        tim_text = (
            "\n".join(
                line + " -pp_dm 10 -pp_dme 0.1" if line.startswith("fake ") else line
                for line in tim_text.splitlines()
            )
            + "\n"
        )
    elif tim_replace is not None:
        original = "fake 1200.0 58000.200000000000 2.0 @ -be B"
        tim_text = tim_text.replace(original, tim_replace)
    tim.write_text(tim_text)

    with pytest.raises(ValueError, match=message):
        SpinPulsar.from_partim(
            par,
            tim,
            timing_engine="pint",
            feather_path=tmp_path / "pulsar.feather",
            allow_reduced_precision=True,
        )


def test_pint_adapter_rejects_legacy_tim_error_scaling(tmp_path):
    par = tmp_path / "test.par"
    tim = tmp_path / "test.tim"
    par.write_text(PARFILE.read_text())
    tim.write_text(TIMFILE.read_text().replace("FORMAT 1\n", "FORMAT 1\nEFAC 2.0\n"))

    with pytest.raises(ValueError, match=r"legacy \.tim EFAC/EQUAD commands"):
        SpinPulsar.from_partim(
            par,
            tim,
            timing_engine="pint",
            feather_path=tmp_path / "pulsar.feather",
            allow_reduced_precision=True,
        )
