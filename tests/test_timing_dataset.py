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
        "site_time_scale": np.array(["utc", "utc", "utc"]),
        "ssb_toa_s": np.array([0.4, 8640.5, 17280.6]),
        "state_time_s": np.array([0.0, 8640.0, 17280.0]),
        "time_origin_mjd_tdb": np.longdouble("58000.099995370370370"),
        "nominal_uncertainty_s": np.array([1.0e-6, 2.0e-6, 1.5e-6]),
        "frequency_mhz": np.array([1400.0, 1200.0, 1600.0]),
        "backend_flags": np.array(["A", "B", "A"]),
        "omega_ref_rad_s": 200.0,
        "sky_position_icrs": np.array([1.0, 0.0, 0.0]),
        "timing_design_matrix": np.array([[1.0], [2.0], [3.0]]),
        "timing_design_labels": ("A1",),
        "timing_design_units": ("s / lsec",),
    }
    values.update(overrides)
    return TimingDataset(**values)


@pytest.fixture(scope="module")
def pint_dataset() -> TimingDataset:
    dataset = load_pint_timing_dataset(
        PARFILE,
        TIMFILE,
        ephem="builtin",
        include_bipm=False,
        bipm_version=None,
        planets=False,
        backend_flag="be",
        allow_reduced_precision=True,
    )
    return dataset


def test_timing_dataset_validation_is_explicit_and_non_mutating():
    dataset = _manual_dataset(state_time_s=np.array([1.0, 8640.0, 17280.0]))

    np.testing.assert_array_equal(dataset.state_time_s, [1.0, 8640.0, 17280.0])
    with pytest.raises(ValueError, match="must start at zero"):
        dataset.validate()
    np.testing.assert_array_equal(dataset.state_time_s, [1.0, 8640.0, 17280.0])


def test_timing_dataset_preserves_nonblank_identifiers_exactly():
    dataset = _manual_dataset(
        pulsar_name=" J1234+5678 ",
        backend_flags=np.array([" A", "B ", " A"]),
    )
    dataset.validate()

    assert dataset.pulsar_name == " J1234+5678 "
    np.testing.assert_array_equal(dataset.backend_flags, [" A", "B ", " A"])


def test_timing_dataset_requires_one_scalar_reference_frequency():
    dataset = _manual_dataset(omega_ref_rad_s=np.array([200.0, 201.0, 200.0]))
    with pytest.raises(ValueError, match="must be a scalar"):
        dataset.validate()


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        (
            {"residual_s": np.array([1.0e-6, np.nan, 3.0e-6])},
            "residual_s must be finite",
        ),
        (
            {"ssb_toa_s": np.array([0.4, 8640.5])},
            "ssb_toa_s must be 1-dimensional and have 3 rows",
        ),
        (
            {"time_origin_mjd_tdb": np.longdouble("inf")},
            "time_origin_mjd_tdb must be finite",
        ),
        (
            {"nominal_uncertainty_s": np.array([1.0, 0.0, 1.0])},
            "must be positive",
        ),
        (
            {"state_time_s": np.array([0.0, 2.0, 1.0])},
            "chronologically nondecreasing",
        ),
        ({"omega_ref_rad_s": np.nan}, "must be finite and positive"),
        (
            {"backend_flags": np.array(["A", " ", "A"])},
            "must be nonblank",
        ),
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
        (
            {"sky_position_icrs": np.array([1.0, 1.0, 0.0])},
            "must be a unit vector",
        ),
    ],
)
def test_timing_dataset_diagnoses_semantic_or_alignment_errors(
    overrides, message
):
    dataset = _manual_dataset(**overrides)
    with pytest.raises(ValueError, match=message):
        dataset.validate()


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"pulsar_name": None}, "pulsar_name must be a string"),
        (
            {"backend_flags": np.array(["A", None, "A"], dtype=object)},
            "backend_flags values must be strings",
        ),
        (
            {"timing_design_labels": (None,)},
            "timing_design_labels values must be strings",
        ),
    ],
)
def test_timing_dataset_rejects_missing_or_lossily_coerced_metadata(
    overrides, message
):
    dataset = _manual_dataset(**overrides)
    with pytest.raises(TypeError, match=message):
        dataset.validate()


def test_pint_adapter_builds_distinct_row_and_state_clocks(pint_dataset):
    dataset = pint_dataset

    assert dataset.pulsar_name == "J1234+5678"
    # The fixture is deliberately unsorted; every row product follows the one
    # stable physical-time permutation.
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
    assert dataset.timing_design_labels == ("A1",)
    assert dataset.timing_design_units == ("1 / (Hz lsec)",)
    np.testing.assert_allclose(np.linalg.norm(dataset.sky_position_icrs), 1.0)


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


def test_pint_adapter_recovers_native_site_toas_with_dm_and_time_correction():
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
    dataset.validate()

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
    # boundary reverses that correction for the native site clock while both
    # model-evaluated relative clocks retain it.
    assert not np.allclose(dataset.ssb_toa_s, dataset.state_time_s)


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
    row = int(np.flatnonzero(pint_dataset.backend_flags == "B").item())
    shifted_row = int(np.flatnonzero(shifted.backend_flags == "B").item())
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
