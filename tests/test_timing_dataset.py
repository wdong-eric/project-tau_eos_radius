from pathlib import Path

import numpy as np
import pytest

from psrspin.adapters.discovery_measurement import build_discovery_measurement_adapter
from psrspin.adapters.pint import (
    _validate_scalar_narrowband_toas,
    load_pint_timing_dataset,
)
from psrspin.observations.timing_blocks import build_timing_measurement_block_layout
from psrspin.timing_dataset import TimingDataset

PINT_DATA = Path(__file__).parent / "data" / "pint"
PARFILE = PINT_DATA / "binary_bt.par"
TIMFILE = PINT_DATA / "binary_bt.tim"
DM_CLOCK_PARFILE = PINT_DATA / "binary_bt_dm_clock.par"
DM_CLOCK_TIMFILE = PINT_DATA / "binary_bt_dm_clock.tim"


def _manual_dataset(**overrides) -> TimingDataset:
    values = {
        "pulsar_name": "J1234+5678",
        "residual_s": np.array([1.0e-6, -2.0e-6, 3.0e-6]),
        "site_toa_mjd": np.array(
            [58000.1, 58000.2, 58000.3], dtype=np.longdouble
        ),
        "site_time_scale": ["utc", "utc", "utc"],
        "ssb_toa_s": [0.4, 8640.5, 17280.6],
        "state_time_s": [0.0, 8640.0, 17280.0],
        "time_origin_mjd_tdb": np.longdouble("58000.099995370370370"),
        "nominal_uncertainty_s": [1.0e-6, 2.0e-6, 1.5e-6],
        "frequency_mhz": [1400.0, 1200.0, 1600.0],
        "backend_flags": ["A", "B", "A"],
        "omega_ref_rad_s": np.full(3, 200.0),
        "sky_position_icrs": [1.0, 0.0, 0.0],
        "timing_design_matrix": np.array([[1.0], [2.0], [3.0]]),
        "timing_design_labels": ("A1",),
        "timing_design_units": ("s / lsec",),
        "removed_owned_labels": ("Offset", "F0", "F1"),
        "row_id": [2, 0, 1],
        "input_hashes": (("input.par", "a" * 64), ("input.tim", "b" * 64)),
        "software_versions": (("pint-pulsar", "1.1.6"),),
        "provenance": (("ephem_resolved", "builtin"),),
    }
    values.update(overrides)
    return TimingDataset(**values)


@pytest.fixture(scope="module")
def pint_dataset() -> TimingDataset:
    return load_pint_timing_dataset(
        PARFILE,
        TIMFILE,
        ephem="builtin",
        include_bipm=False,
        bipm_version=None,
        planets=False,
        backend_flag="be",
        allow_reduced_precision=True,
    )


def test_timing_dataset_owns_copies_of_input_row_products():
    residual = np.array([1.0e-6, -2.0e-6, 3.0e-6])
    row_id = np.array([2, 0, 1], dtype=np.int64)
    dataset = _manual_dataset(residual_s=residual, row_id=row_id)
    residual[:] = 99.0
    row_id[:] = 0

    np.testing.assert_allclose(dataset.residual_s, [1.0e-6, -2.0e-6, 3.0e-6])
    np.testing.assert_array_equal(dataset.row_id, [2, 0, 1])
    assert dataset.row_id.dtype == np.dtype(np.int64)
    assert not dataset.row_id.flags.writeable


def test_timing_dataset_preserves_nonblank_identifiers_exactly():
    dataset = _manual_dataset(
        pulsar_name=" J1234+5678 ", backend_flags=[" A", "B ", " A"]
    )

    assert dataset.pulsar_name == " J1234+5678 "
    np.testing.assert_array_equal(dataset.backend_flags, [" A", "B ", " A"])


def test_dataset_fingerprint_is_derived_not_caller_supplied():
    with pytest.raises(TypeError, match="dataset_fingerprint"):
        _manual_dataset(dataset_fingerprint="0" * 64)


def test_timing_dataset_enforces_the_v1_fixed_f0_convention():
    with pytest.raises(ValueError, match="constant.*fixed-F0"):
        _manual_dataset(omega_ref_rad_s=[200.0, 201.0, 200.0])


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"nominal_uncertainty_s": [1.0, 0.0, 1.0]}, "must be positive"),
        ({"state_time_s": [0.0, 2.0, 1.0]}, "chronologically nondecreasing"),
        ({"row_id": [0, 0, 1]}, "unique nonnegative"),
        ({"backend_flags": ["A", " ", "A"]}, "must be nonblank"),
        ({"timing_design_units": ("",)}, "explicit and nonblank"),
        (
            {
                "timing_design_matrix": np.column_stack(
                    [np.arange(3.0), np.arange(3.0)]
                ),
                "timing_design_labels": ("A1", "F0"),
                "timing_design_units": ("s / lsec", "s / Hz"),
            },
            "duplicate physical-model ownership",
        ),
        ({"sky_position_icrs": [1.0, 1.0, 0.0]}, "must be a unit vector"),
    ],
)
def test_timing_dataset_fails_fast_on_semantic_or_alignment_errors(
    overrides, message
):
    with pytest.raises(ValueError, match=message):
        _manual_dataset(**overrides)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"pulsar_name": None}, "pulsar_name must be a string"),
        ({"backend_flags": ["A", None, "A"]}, "backend_flags values must be strings"),
        ({"timing_design_labels": (None,)}, "timing_design_labels values must be strings"),
        ({"row_id": [0, 1.5, 2]}, "must contain integer values"),
        (
            {"provenance": (("ephem_resolved", None),)},
            "provenance keys and values must be strings",
        ),
    ],
)
def test_timing_dataset_rejects_missing_or_lossily_coerced_metadata(
    overrides, message
):
    with pytest.raises(TypeError, match=message):
        _manual_dataset(**overrides)


def test_dataset_fingerprint_binds_scientific_fields_and_metadata():
    original = _manual_dataset()
    shifted = _manual_dataset(
        time_origin_mjd_tdb=original.time_origin_mjd_tdb + np.longdouble("1e-9")
    )
    relabeled = _manual_dataset(row_id=[2, 1, 0])
    reprovenanced = _manual_dataset(provenance=(("ephem_resolved", "DE440"),))

    assert shifted.dataset_fingerprint != original.dataset_fingerprint
    assert relabeled.dataset_fingerprint != original.dataset_fingerprint
    assert reprovenanced.dataset_fingerprint != original.dataset_fingerprint


def test_dataset_fingerprint_tracks_current_array_content():
    dataset = _manual_dataset()
    original_fingerprint = dataset.dataset_fingerprint

    dataset.residual_s[0] += 1.0e-9

    assert dataset.dataset_fingerprint != original_fingerprint


def test_pint_adapter_builds_distinct_row_and_state_clocks(pint_dataset):
    dataset = pint_dataset

    assert dataset.pulsar_name == "J1234+5678"
    # The fixture is deliberately unsorted; every row product follows the one
    # stable physical-time permutation while the original PINT index is kept.
    np.testing.assert_array_equal(dataset.row_id, [1, 2, 0])
    np.testing.assert_array_equal(dataset.site_time_scale, ["tdb", "tdb", "tdb"])
    np.testing.assert_array_equal(dataset.backend_flags, ["A", "B", "A"])
    np.testing.assert_allclose(dataset.frequency_mhz, [1400.0, 1200.0, 1600.0])
    np.testing.assert_allclose(
        dataset.nominal_uncertainty_s, [1.0e-6, 2.0e-6, 1.5e-6]
    )
    np.testing.assert_allclose(dataset.omega_ref_rad_s, 2.0 * np.pi * 100.0)
    assert dataset.state_time_s[0] == 0.0
    assert np.all(np.diff(dataset.state_time_s) > 0.0)

    # The BT binary delay makes the unaveraged SSB row clock visibly distinct
    # from the full-delay-corrected physical state clock.
    np.testing.assert_allclose(
        dataset.ssb_toa_s - dataset.state_time_s,
        [0.91088714, 0.97109381, 0.65704964],
        rtol=0.0,
        atol=3.0e-7,
    )
    assert not np.isclose(np.sum(dataset.residual_s), 0.0, atol=1.0e-12)
    np.testing.assert_array_equal(dataset.removed_owned_labels, ["Offset", "F0", "F1"])
    assert dataset.timing_design_labels == ("A1",)
    assert dataset.timing_design_units == ("1 / (Hz lsec)",)
    np.testing.assert_allclose(np.linalg.norm(dataset.sky_position_icrs), 1.0)

    provenance = dict(dataset.provenance)
    assert provenance["ephem_resolved"] == "builtin"
    assert provenance["site_time_definition"] == (
        "input_TOA_timestamp_before_PINT_clkcorr_and_TIME"
    )
    assert provenance["ssb_time_definition"] == (
        "PINT_TimingModel.get_barycentric_toas_default_pre_binary_delays"
    )
    assert provenance["state_time_definition"] == "tdbld_minus_full_TimingModel.delay"
    assert provenance["residual_track_mode"] == "nearest"
    expected_precision = (
        "extended_longdouble"
        if np.finfo(np.longdouble).nmant > np.finfo(np.float64).nmant
        else "reduced_float64"
    )
    assert provenance["precision_mode"] == expected_precision
    assert provenance["ephemeris_artifact"] == "astropy_builtin_no_external_kernel"
    iers_hash = provenance["iers_artifact_sha256"]
    if iers_hash == "unavailable":
        assert provenance["iers_artifact"] == "path_not_exposed_by_Astropy"
    else:
        assert len(iers_hash) == 64
        assert set(iers_hash) <= set("0123456789abcdef")
    assert len(dataset.input_hashes) == 2


def test_pint_adapter_preserves_backend_identifiers_exactly():
    class FakeTable:
        colnames = ("flags",)

        def __getitem__(self, name):
            assert name == "flags"
            return ({}, {})

    class FakeToas:
        table = FakeTable()

        def __len__(self):
            return 2

        def get_flag_value(self, name):
            assert name == "be"
            return [" A", "B "], [0, 1]

    assert _validate_scalar_narrowband_toas(FakeToas(), backend_flag="be") == [
        " A",
        "B ",
    ]


def test_pint_adapter_recovers_native_site_toas_and_records_dm_row_clock():
    from pint.pulsar_mjd import time_from_mjd_string, time_to_longdouble

    dataset = load_pint_timing_dataset(
        DM_CLOCK_PARFILE,
        DM_CLOCK_TIMFILE,
        ephem="builtin",
        include_bipm=False,
        bipm_version=None,
        planets=False,
        backend_flag="be",
        allow_reduced_precision=True,
    )

    expected_native_mjd = np.asarray(
        [
            time_to_longdouble(time_from_mjd_string(value, scale="utc"))
            for value in ("58000.1", "58000.2", "58000.3")
        ],
        dtype=np.longdouble,
    )
    tolerance_day = max(
        np.longdouble("2e-14"),
        2.0 * np.finfo(np.longdouble).eps * np.longdouble(60000.0),
    )
    np.testing.assert_allclose(
        dataset.site_toa_mjd,
        expected_native_mjd,
        rtol=0.0,
        atol=tolerance_day,
    )
    np.testing.assert_array_equal(dataset.site_time_scale, ["utc", "utc", "utc"])

    # PINT applied the fixture's 1.25 s TIME correction internally.  The
    # boundary reverses that correction for provenance while retaining its
    # effect in both model-evaluated relative clocks.
    provenance = dict(dataset.provenance)
    assert "DispersionDM" in provenance["ssb_removed_delay_components"]
    assert provenance["observatories"] == "geocenter"
    assert len(provenance["clock_correction_vector_sha256"]) == 64


def test_pint_residual_and_physical_observation_row_share_the_phase_sign(
    tmp_path, pint_dataset
):
    from pint.pulsar_mjd import time_from_mjd_string

    shifted_tim = tmp_path / "shifted.tim"
    native_mjd = "58000.200000000000"
    shifted_native_mjd = "58000.200000011574"
    shifted_text = TIMFILE.read_text().replace(native_mjd, shifted_native_mjd)
    assert shifted_text != TIMFILE.read_text()
    shifted_tim.write_text(shifted_text)

    shifted = load_pint_timing_dataset(
        PARFILE,
        shifted_tim,
        ephem="builtin",
        include_bipm=False,
        bipm_version=None,
        planets=False,
        backend_flag="be",
        allow_reduced_precision=True,
    )
    row = int(np.flatnonzero(pint_dataset.row_id == 2).item())
    shifted_row = int(np.flatnonzero(shifted.row_id == 2).item())
    assert shifted_row == row

    input_shift_s = (
        time_from_mjd_string(shifted_native_mjd, scale="tdb")
        - time_from_mjd_string(native_mjd, scale="tdb")
    ).to_value("s")
    residual_shift_s = shifted.residual_s[row] - pint_dataset.residual_s[row]
    assert input_shift_s > 0.0
    assert residual_shift_s > 0.0
    np.testing.assert_allclose(
        residual_shift_s, input_shift_s, rtol=5.0e-4, atol=1.0e-10
    )

    measurement = build_discovery_measurement_adapter(shifted)
    measurement_parameters = {
        name: 1.0 if name.endswith("_efac") else -20.0
        for name in measurement.parameter_names
    }
    layout = build_timing_measurement_block_layout(shifted, measurement)
    measurement_blocks = layout.evaluate(
        measurement.evaluate(measurement_parameters), n_states=3
    )
    block = next(
        index for index, rows in enumerate(layout.row_indices_by_block) if row in rows
    )
    row_in_block = int(np.flatnonzero(layout.row_indices_by_block[block] == row)[0])
    h_phase = measurement_blocks.H_padded[block, row_in_block, 0]
    omega_ref = shifted.omega_ref_rad_s[row]
    np.testing.assert_allclose(h_phase, -1.0 / omega_ref, rtol=0.0, atol=0.0)

    # A later observed TOA gives a positive residual.  With
    # delta_phi = phi - phi_ref, that timing displacement corresponds to a
    # negative phase displacement and the negative H maps it back to seconds.
    delta_phase_rad = -omega_ref * residual_shift_s
    assert delta_phase_rad < 0.0
    np.testing.assert_allclose(
        h_phase * delta_phase_rad, residual_shift_s, rtol=2.0e-16, atol=0.0
    )


def test_pint_adapter_rejects_unacknowledged_reduced_precision():
    if np.finfo(np.longdouble).nmant > np.finfo(np.float64).nmant:
        pytest.skip("this platform provides extended-precision np.longdouble")
    with pytest.raises(RuntimeError, match="allow_reduced_precision=True"):
        load_pint_timing_dataset(
            PARFILE,
            TIMFILE,
            ephem="builtin",
            include_bipm=False,
            bipm_version=None,
            planets=False,
            backend_flag="be",
        )


@pytest.mark.parametrize(
    ("include_bipm", "bipm_version", "message"),
    [
        (True, None, "must be explicit"),
        (False, "BIPM2023", "must be None"),
    ],
)
def test_pint_adapter_requires_unambiguous_clock_choices(
    include_bipm, bipm_version, message
):
    with pytest.raises(ValueError, match=message):
        load_pint_timing_dataset(
            PARFILE,
            TIMFILE,
            ephem="builtin",
            include_bipm=include_bipm,
            bipm_version=bipm_version,
            planets=False,
            backend_flag="be",
            allow_reduced_precision=True,
        )


@pytest.mark.parametrize(
    ("par_suffix", "tim_replace", "message"),
    [
        ("EFAC -be A 1.1\n", None, "PINT noise/scaled-error components"),
        ("PHOFF 0.1 1\n", None, "PhaseOffset/PHOFF"),
        (None, "fake 1200.0 58000.200000000000 2.0 @", "required on every TOA"),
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
        tim_text = "\n".join(
            line + " -pp_dm 10 -pp_dme 0.1" if line.startswith("fake ") else line
            for line in tim_text.splitlines()
        ) + "\n"
    elif tim_replace is not None:
        original = "fake 1200.0 58000.200000000000 2.0 @ -be B"
        tim_text = tim_text.replace(original, tim_replace)
    tim.write_text(tim_text)

    with pytest.raises(ValueError, match=message):
        load_pint_timing_dataset(
            par,
            tim,
            ephem="builtin",
            include_bipm=False,
            bipm_version=None,
            planets=False,
            backend_flag="be",
            allow_reduced_precision=True,
        )


def test_pint_adapter_rejects_legacy_tim_error_scaling(tmp_path):
    par = tmp_path / "test.par"
    tim = tmp_path / "test.tim"
    par.write_text(PARFILE.read_text())
    tim.write_text(TIMFILE.read_text().replace("FORMAT 1\n", "FORMAT 1\nEFAC 2.0\n"))

    with pytest.raises(ValueError, match=r"legacy \.tim EFAC/EQUAD commands"):
        load_pint_timing_dataset(
            par,
            tim,
            ephem="builtin",
            include_bipm=False,
            bipm_version=None,
            planets=False,
            backend_flag="be",
            allow_reduced_precision=True,
        )
