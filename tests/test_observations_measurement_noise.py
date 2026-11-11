from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from psrspin.config import (
    EcorrAllValuesSelectionConfig,
    EcorrValueSelectionConfig,
    MeasurementConfig,
)
from psrspin.observations import SpinPulsar, build_timing_observation_model
from psrspin.observations.measurement_noise import (
    build_discovery_measurement_adapter,
    build_ecorr_epoch_supports,
    resolve_ecorr_selections,
)
from psrspin.observations.timing_blocks import (
    PADDED_VARIANCE_S2,
    build_timing_measurement_block_layout,
)
from psrspin.reference import (
    materialize_ecorr_support_matrix_oracle,
    materialize_flat_covariance_oracle,
    validate_discovery_measurement_covariance,
)
from psrspin.statespace import KalmanFilterStandard, PreparedKFInputs


def _spin_pulsar(**overrides) -> SpinPulsar:
    from discovery.pulsar import Pulsar

    pulsar = Pulsar()
    pulsar.name = "J1234+5678"
    pulsar.residuals = np.array([1.0, -2.0, 3.0, -4.0, 5.0]) * 1.0e-6
    pulsar.toas = np.array([0.0, 0.2, 0.3, 1.4, 3.0])
    pulsar.toaerrs = np.array([1.0, 2.0, 3.0, 4.0, 5.0]) * 1.0e-6
    pulsar.freqs = np.array([700.0, 800.0, 900.0, 1000.0, 1100.0])
    pulsar.flags = {"be": np.array(["A", "A", "B", "A", "B"])}
    pulsar.pos = np.array([1.0, 0.0, 0.0])
    state_time_s = overrides.pop("state_time_s", np.array([0.0, 0.2, 0.3, 1.4, 3.0]))
    for name, value in overrides.items():
        setattr(pulsar, name, value)
    pulsar.Mmat = np.empty((pulsar.residuals.size, 0))
    pulsar.fitpars = ()
    return SpinPulsar(pulsar, state_time_s, 100.0, ())


def _parameters(adapter, *, equad_convention="t2equad", **overrides):
    values = {
        "J1234+5678_A_efac": 2.0,
        "J1234+5678_B_efac": 0.5,
        f"J1234+5678_A_log10_{equad_convention}": -6.0,
        f"J1234+5678_B_log10_{equad_convention}": -5.0,
        "J1234+5678_be_A_log10_ecorr": -6.5,
        "J1234+5678_be_B_log10_ecorr": -5.5,
    }
    assert set(values) == set(adapter.parameter_names)
    values.update(overrides)
    return values


def test_adapter_calls_discovery_diagonal_factory_with_explicit_conventions(
    monkeypatch,
):
    from discovery import signals

    calls = {}
    original_measurement = signals.makenoise_measurement

    def capture_measurement(proxy, **kwargs):
        calls["measurement"] = kwargs
        return original_measurement(proxy, **kwargs)

    monkeypatch.setattr(signals, "makenoise_measurement", capture_measurement)
    adapter = build_discovery_measurement_adapter(
        _spin_pulsar(),
        config=MeasurementConfig(
            selection_flag="be",
            equad_convention="t2equad",
            ecorr_selection=(
                EcorrAllValuesSelectionConfig(kind="all_values", flag="be"),
            ),
        ),
    )

    assert calls["measurement"] == {
        "tnequad": False,
        "ecorr": False,
        "enterprise": False,
    }
    assert adapter.parameter_names == (
        "J1234+5678_A_efac",
        "J1234+5678_B_efac",
        "J1234+5678_A_log10_t2equad",
        "J1234+5678_B_log10_t2equad",
        "J1234+5678_be_A_log10_ecorr",
        "J1234+5678_be_B_log10_ecorr",
    )


@pytest.mark.parametrize(
    ("equad_convention", "expected_variance_us2"),
    [
        ("t2equad", [8.0, 20.0, 27.25, 68.0, 31.25]),
        ("tnequad", [5.0, 17.0, 102.25, 65.0, 106.25]),
    ],
)
def test_discovery_measurement_matches_factory_formula_and_covers_singletons(
    equad_convention, expected_variance_us2
):
    spin_pulsar = _spin_pulsar()
    config = MeasurementConfig(
        selection_flag="be",
        equad_convention=equad_convention,
        ecorr_selection=(
            EcorrAllValuesSelectionConfig(kind="all_values", flag="be"),
        ),
    )
    adapter = build_discovery_measurement_adapter(spin_pulsar, config=config)
    result = adapter.evaluate(
        _parameters(adapter, equad_convention=equad_convention)
    )
    validate_discovery_measurement_covariance(adapter, result)
    flat_covariance = materialize_flat_covariance_oracle(adapter, result)
    support_matrix_oracle = materialize_ecorr_support_matrix_oracle(adapter)

    # sigma_TOA = [1, 2, 3, 4, 5] us; A has EFAC=2, EQUAD=1 us;
    # B has EFAC=0.5, EQUAD=10 us. The two formulas give the tabulated values.
    expected_diagonal = np.asarray(expected_variance_us2) * 1.0e-12
    np.testing.assert_allclose(
        result.diagonal_variance_s2, expected_diagonal, rtol=1.0e-14, atol=0.0
    )
    np.testing.assert_array_equal(
        support_matrix_oracle,
        np.array(
            [
                [1.0, 0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ]
        ),
    )
    np.testing.assert_allclose(
        result.ecorr_coefficient_variance_s2,
        [10.0**-13, 10.0**-13, 10.0**-11, 10.0**-11],
        rtol=1.0e-14,
        atol=0.0,
    )
    expected_flat = (
        np.diag(expected_diagonal)
        + (
            support_matrix_oracle
            * np.asarray(result.ecorr_coefficient_variance_s2)[None, :]
        )
        @ support_matrix_oracle.T
    )
    np.testing.assert_allclose(flat_covariance, expected_flat, rtol=1.0e-14, atol=0.0)
    # Enterprise quantization uses nmin=1, retaining singleton epochs.
    # Rows 2, 3, and 4 therefore receive ECORR variance on-diagonal.
    assert expected_flat[3, 3] > expected_diagonal[3]
    np.testing.assert_array_equal(
        np.count_nonzero(support_matrix_oracle, axis=1), np.ones(5)
    )
    assert not hasattr(adapter, "ecorr_basis")
    assert not hasattr(result, "ecorr_basis")
    assert all(support.ndim == 1 for support in adapter.ecorr_support_rows)


def test_adapter_preserves_relative_ssb_clock():
    spin_pulsar = _spin_pulsar()
    adapter = build_discovery_measurement_adapter(
        spin_pulsar,
        config=MeasurementConfig(
            selection_flag="be",
            equad_convention="t2equad",
            ecorr_selection=(
                EcorrAllValuesSelectionConfig(kind="all_values", flag="be"),
            ),
        ),
    )
    np.testing.assert_array_equal(
        adapter.discovery_quantization_toa_s,
        spin_pulsar.pulsar.toas,
    )


def test_overlapping_ecorr_selections_add_covariance():
    spin_pulsar = _spin_pulsar(
        flags={
            "be": np.array(["A", "A", "B", "A", "B"]),
            "fe": np.array(["UWL", "UWL", "UWL", "legacy", "legacy"]),
        }
    )
    config = MeasurementConfig(
        selection_flag="be",
        equad_convention="t2equad",
        ecorr_selection=(
            EcorrValueSelectionConfig(kind="value", flag="be", value="A"),
            EcorrValueSelectionConfig(kind="value", flag="fe", value="UWL"),
        ),
    )
    model = build_timing_observation_model(spin_pulsar, config=config)
    parameters = {
        "J1234+5678_A_efac": 1.0,
        "J1234+5678_B_efac": 1.0,
        "J1234+5678_A_log10_t2equad": -8.0,
        "J1234+5678_B_log10_t2equad": -8.0,
        "J1234+5678_be_A_log10_ecorr": -6.0,
        "J1234+5678_fe_UWL_log10_ecorr": np.log10(2e-6),
    }
    assert set(model.parameter_names) == set(parameters)
    blocks = model.evaluate(parameters, n_states=3)
    expected = np.diag(spin_pulsar.pulsar.toaerrs**2 + 1e-16)
    # The shared row pair receives 1 + 4 us^2; row 3 is a singleton and
    # row 4 belongs to neither ECORR selection.
    expected += 1e-12 * np.array(
        [
            [5, 5, 4, 0, 0],
            [5, 5, 4, 0, 0],
            [4, 4, 4, 0, 0],
            [0, 0, 0, 1, 0],
            [0, 0, 0, 0, 0],
        ]
    )
    assert [rows.tolist() for rows in model.row_indices_by_block] == [
        [0, 1, 2], [3], [4]
    ]
    for block, rows in enumerate(model.row_indices_by_block):
        np.testing.assert_allclose(
            np.asarray(blocks.R_padded)[block, :rows.size, :rows.size],
            expected[np.ix_(rows, rows)],
            rtol=1e-14,
            atol=0.0,
        )

    def summed_covariance(log10_uwl):
        varied = {**parameters, "J1234+5678_fe_UWL_log10_ecorr": log10_uwl}
        return model.evaluate(varied, n_states=3).R_padded.sum()

    # UWL contributes to all nine pairs in its three-row support.
    gradient = jax.jit(jax.grad(summed_covariance))(np.log10(2e-6))
    np.testing.assert_allclose(
        gradient, 2 * np.log(10.0) * 4e-12 * 9, rtol=1e-14, atol=0.0
    )


def test_empty_ecorr_selection_gives_diagonal_noise_only():
    spin_pulsar = _spin_pulsar()
    adapter = build_discovery_measurement_adapter(
        spin_pulsar,
        config=MeasurementConfig(
            selection_flag="be", equad_convention="t2equad", ecorr_selection=()
        ),
    )
    assert adapter.ecorr_parameter_names == ()
    assert adapter.ecorr_support_rows == ()
    assert adapter.ecorr_selection_index_by_support.shape == (0,)
    parameters = {
        name: 1.0 if name.endswith("_efac") else -6.0
        for name in adapter.parameter_names
    }
    evaluation = adapter.evaluate(parameters)
    assert evaluation.ecorr_coefficient_variance_s2.shape == (0,)
    expected_variance = spin_pulsar.pulsar.toaerrs**2 + 1e-12
    layout = build_timing_measurement_block_layout(
        spin_pulsar.to_timing_observation_view(), adapter
    )
    covariance = jax.jit(lambda: layout.evaluate(evaluation, n_states=3).R_padded)()
    for block, rows in enumerate(layout.row_indices_by_block):
        np.testing.assert_allclose(
            np.asarray(covariance)[block, :rows.size, :rows.size],
            np.diag(expected_variance[rows]),
            rtol=1e-14,
            atol=0.0,
        )


def test_ecorr_epochs_use_first_selected_toa_and_strict_one_second_window():
    adapter = build_discovery_measurement_adapter(
        _spin_pulsar(
            toas=np.array([0.0, 0.75, 1.5, 2.5, 4.0]),
            flags={"be": np.repeat("A", 5)},
        ),
        config=MeasurementConfig(
            selection_flag="be",
            equad_convention="t2equad",
            ecorr_selection=(
                EcorrValueSelectionConfig(kind="value", flag="be", value="A"),
            ),
        ),
    )
    # 1.5 is close to 0.75 but outside the epoch anchored at 0; 2.5 is
    # exactly one second after the next anchor and starts another epoch.
    assert [rows.tolist() for rows in adapter.ecorr_support_rows] == [
        [0, 1], [2], [3], [4]
    ]
    np.testing.assert_array_equal(adapter.ecorr_selection_index_by_support, [0] * 4)


@pytest.mark.parametrize(
    "toas",
    [
        np.array([0.0]),
        np.zeros(5),
        np.array([0.0, np.nextafter(1.0, 0.0), 1.0, np.nextafter(1.0, 2.0), 2.0]),
        np.array([0.0, 0.75, 1.5, 2.5, 4.0]),
        np.array([2.5, 0.0, 1.5, 0.75, 4.0]),
        np.random.default_rng(17).integers(0, 40, size=127) / 4.0,
    ],
    ids=["singleton", "ties", "boundary", "anchored", "reordered", "mixed"],
)
def test_compact_ecorr_supports_match_enterprise_exactly(toas):
    from enterprise.signals.utils import create_quantization_matrix

    n_rows = toas.size
    spin_pulsar = _spin_pulsar(
        toas=toas,
        state_time_s=np.arange(n_rows, dtype=np.float64),
        residuals=np.zeros(n_rows),
        toaerrs=np.full(n_rows, 1e-6),
        freqs=np.full(n_rows, 1400.0),
        flags={
            "be": np.repeat("A", n_rows),
            "fe": np.where(np.arange(n_rows) % 3 == 0, "X", "Y"),
        },
    )
    selections = resolve_ecorr_selections(
        spin_pulsar,
        (
            EcorrAllValuesSelectionConfig(kind="all_values", flag="be"),
            EcorrValueSelectionConfig(kind="value", flag="fe", value="X"),
        ),
    )
    actual_rows, actual_selections = build_ecorr_epoch_supports(spin_pulsar, selections)
    expected_rows, expected_selections = [], []
    for index, selection in enumerate(selections):
        rows = np.flatnonzero(spin_pulsar.pulsar.flags[selection.flag] == selection.value)
        basis, _ = create_quantization_matrix(toas[rows], dt=1, nmin=1)
        expected_rows.extend(rows[np.flatnonzero(column)] for column in basis.T)
        expected_selections.extend([index] * basis.shape[1])

    # Exact supports and selection order imply identical ECORR covariance for
    # every amplitude, including overlaps; merely matching epoch counts cannot.
    np.testing.assert_array_equal(actual_selections, expected_selections)
    assert len(actual_rows) == len(expected_rows)
    for actual, expected in zip(actual_rows, expected_rows, strict=True):
        np.testing.assert_array_equal(actual, expected)


def test_all_values_expands_in_sorted_order_and_all_is_a_literal_value():
    spin_pulsar = _spin_pulsar(flags={"be": np.array(["B", "all", "A", "B", "A"])})
    selections = resolve_ecorr_selections(
        spin_pulsar, (EcorrAllValuesSelectionConfig(kind="all_values", flag="be"),)
    )
    assert [(selection.flag, selection.value) for selection in selections] == [
        ("be", "A"), ("be", "B"), ("be", "all")
    ]
    literal = EcorrValueSelectionConfig(kind="value", flag="be", value="all")
    assert resolve_ecorr_selections(spin_pulsar, (literal,)) == (literal,)


@pytest.mark.parametrize("all_values", [False, True])
def test_duplicate_concrete_ecorr_selection_is_rejected(all_values):
    explicit = EcorrValueSelectionConfig(kind="value", flag="be", value="A")
    second = (
        EcorrAllValuesSelectionConfig(kind="all_values", flag="be")
        if all_values else explicit
    )
    with pytest.raises(ValueError, match="Duplicate ECORR selection"):
        resolve_ecorr_selections(_spin_pulsar(), (explicit, second))


@pytest.mark.parametrize(
    ("flag", "value", "error", "message"),
    [
        ("missing", "A", KeyError, "missing"),
        ("be", "missing", ValueError, "matches no TOAs"),
    ],
)
def test_ecorr_selection_requires_existing_flag_and_matching_value(
    flag, value, error, message
):
    selection = EcorrValueSelectionConfig(kind="value", flag=flag, value=value)
    with pytest.raises(error, match=message):
        resolve_ecorr_selections(_spin_pulsar(), (selection,))


@pytest.mark.parametrize("missing", [None, "", " "])
def test_partial_flag_requires_explicit_ecorr_values(missing):
    spin_pulsar = _spin_pulsar(
        flags={"fe": np.array(["UWL", "UWL", missing, "legacy", "legacy"], dtype=object)}
    )
    selection = EcorrValueSelectionConfig(kind="value", flag="fe", value="UWL")
    assert resolve_ecorr_selections(spin_pulsar, (selection,)) == (selection,)
    with pytest.raises(ValueError, match="missing or blank values"):
        resolve_ecorr_selections(
            spin_pulsar, (EcorrAllValuesSelectionConfig(kind="all_values", flag="fe"),)
        )


def test_relative_ssb_clock_preserves_one_second_quantization_boundary():
    from discovery import signals

    # At an MJD-sized absolute epoch, float64 rounds this separation to exactly
    # one second and Discovery incorrectly keeps the two rows in one bin.
    separation = 1.0 + 2.0e-7
    ssb_time = np.array([0.0, separation, 3.0, 5.0, 7.0])
    spin_pulsar = _spin_pulsar(
        toas=ssb_time,
        state_time_s=ssb_time,
        flags={"be": np.array(["A", "A", "B", "A", "B"])},
    )
    adapter = build_discovery_measurement_adapter(
        spin_pulsar,
        config=MeasurementConfig(
            selection_flag="be",
            equad_convention="t2equad",
            ecorr_selection=(
                EcorrAllValuesSelectionConfig(kind="all_values", flag="be"),
            ),
        ),
    )

    relative_bins = signals.quantize(adapter.discovery_quantization_toa_s)
    absolute_bins = signals.quantize(60000.0 * 86400.0 + ssb_time)
    assert relative_bins[1] != relative_bins[0]
    assert absolute_bins[1] == absolute_bins[0]
    layout = build_timing_measurement_block_layout(
        spin_pulsar.to_timing_observation_view(), adapter
    )
    assert layout.row_indices_by_block[0].tolist() == [0]
    assert layout.row_indices_by_block[1].tolist() == [1]


def test_mixed_backend_rows_share_physical_block_and_use_weighted_state_time():
    spin_pulsar = _spin_pulsar()
    adapter = build_discovery_measurement_adapter(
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
        spin_pulsar.to_timing_observation_view(), adapter
    )

    assert [rows.tolist() for rows in layout.row_indices_by_block] == [
        [0, 1, 2],
        [3],
        [4],
    ]
    weights = 1.0 / spin_pulsar.pulsar.toaerrs[:3] ** 2
    expected_time = np.sum(weights * spin_pulsar.state_time_s[:3]) / np.sum(weights)
    np.testing.assert_allclose(layout.state_time_s, [expected_time, 1.4, 3.0])
    np.testing.assert_allclose(layout.max_state_time_span_s, [0.3, 0.0, 0.0])
    np.testing.assert_allclose(layout.max_unaveraged_ssb_span_s, [0.3, 0.0, 0.0])
    assert "residual_s_by_block" not in vars(layout)
    assert "omega_ref_rad_s_by_block" not in vars(layout)
    local_supports = [
        [support.tolist() for support in supports]
        for supports in layout.ecorr_local_supports_by_block
    ]
    assert local_supports == [
        [[0, 1], [2]],
        [[0]],
        [[0]],
    ]
    coefficient_indices = [
        indices.tolist() for indices in layout.ecorr_coefficient_indices_by_block
    ]
    assert coefficient_indices == [[0, 2], [1], [3]]


def test_ecorr_support_transitively_bridges_global_discovery_epochs():
    from discovery import signals

    spin_pulsar = _spin_pulsar(
        residuals=np.zeros(4),
        toas=np.array([0.0, 0.2, 1.1, 4.0]),
        state_time_s=np.array([0.0, 0.2, 1.1, 4.0]),
        toaerrs=np.array([1.0, 2.0, 1.0, 1.0]) * 1.0e-6,
        freqs=np.full(4, 1400.0),
        flags={"be": np.array(["B", "A", "A", "B"])},
        omega_ref_rad_s=100.0,
    )
    adapter = build_discovery_measurement_adapter(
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
        spin_pulsar.to_timing_observation_view(), adapter
    )

    # The global epoch {0, 1} overlaps backend A's ECORR support {1, 2},
    # producing one transitive physical block {0, 1, 2}.
    global_epochs = signals.quantize(adapter.discovery_quantization_toa_s)
    assert global_epochs[0] == global_epochs[1]
    assert global_epochs[1] != global_epochs[2]
    assert any(
        np.array_equal(support, [1, 2]) for support in adapter.ecorr_support_rows
    )
    assert [rows.tolist() for rows in layout.row_indices_by_block] == [
        [0, 1, 2],
        [3],
    ]
    weights = np.array([1.0, 0.25, 1.0])
    expected_time = np.sum(weights * spin_pulsar.state_time_s[:3]) / np.sum(weights)
    np.testing.assert_allclose(layout.state_time_s, [expected_time, 4.0])


def test_equal_weighted_state_times_are_rejected():
    spin_pulsar = _spin_pulsar(
        residuals=np.zeros(3),
        toas=np.array([0.0, 2.1, 4.2]),
        state_time_s=np.array([0.0, 0.0, 2.0]),
        toaerrs=np.full(3, 1.0e-6),
        freqs=np.full(3, 1400.0),
        flags={"be": np.repeat("A", 3)},
        omega_ref_rad_s=100.0,
    )
    adapter = build_discovery_measurement_adapter(
        spin_pulsar,
        config=MeasurementConfig(
            selection_flag="be",
            equad_convention="t2equad",
            ecorr_selection=(
                EcorrAllValuesSelectionConfig(kind="all_values", flag="be"),
            ),
        ),
    )

    with pytest.raises(ValueError, match="strictly increasing"):
        build_timing_measurement_block_layout(
            spin_pulsar.to_timing_observation_view(), adapter
        )


def test_weighted_state_time_and_span_diagnostics_use_their_declared_clocks():
    spin_pulsar = _spin_pulsar(
        residuals=np.zeros(3),
        toas=np.array([0.0, 0.2, 3.0]),
        state_time_s=np.array([0.0, 0.4, 3.0]),
        toaerrs=np.full(3, 1.0e-6),
        freqs=np.full(3, 1400.0),
        flags={"be": np.repeat("A", 3)},
        omega_ref_rad_s=100.0,
    )
    adapter = build_discovery_measurement_adapter(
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
        spin_pulsar.to_timing_observation_view(), adapter
    )

    np.testing.assert_allclose(layout.state_time_s, [0.2, 3.0])
    np.testing.assert_allclose(layout.max_state_time_span_s, [0.4, 0.0])
    np.testing.assert_allclose(layout.max_unaveraged_ssb_span_s, [0.2, 0.0])


def test_singleton_heavy_production_storage_is_compact_not_n_by_n(monkeypatch):
    from enterprise.signals import utils

    def forbid_dense_quantization(*args, **kwargs):
        pytest.fail("production ECORR setup must not allocate Enterprise's dense basis")

    monkeypatch.setattr(utils, "create_quantization_matrix", forbid_dense_quantization)
    n_rows = 64
    ssb_time = np.arange(n_rows, dtype=np.float64) * 2.1
    spin_pulsar = _spin_pulsar(
        residuals=np.zeros(n_rows),
        toas=ssb_time,
        state_time_s=ssb_time,
        toaerrs=np.full(n_rows, 1.0e-6),
        freqs=np.full(n_rows, 1400.0),
        flags={"be": np.repeat("A", n_rows)},
        omega_ref_rad_s=100.0,
    )
    adapter = build_discovery_measurement_adapter(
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
        spin_pulsar.to_timing_observation_view(), adapter
    )

    # Both setup and retained storage use row supports, including singletons.
    assert len(adapter.ecorr_support_rows) == n_rows
    assert sum(support.size for support in adapter.ecorr_support_rows) == n_rows
    assert (
        sum(
            support.size
            for supports in layout.ecorr_local_supports_by_block
            for support in supports
        )
        == n_rows
    )
    assert not any(
        isinstance(value, np.ndarray) and value.ndim == 2
        for value in vars(adapter).values()
    )


def test_blocks_equal_flat_oracle_and_padding_is_inert():
    spin_pulsar = _spin_pulsar()
    adapter = build_discovery_measurement_adapter(
        spin_pulsar,
        config=MeasurementConfig(
            selection_flag="be",
            equad_convention="t2equad",
            ecorr_selection=(
                EcorrAllValuesSelectionConfig(kind="all_values", flag="be"),
            ),
        ),
    )
    result = adapter.evaluate(_parameters(adapter))
    validate_discovery_measurement_covariance(adapter, result)
    flat_covariance = materialize_flat_covariance_oracle(adapter, result)
    layout = build_timing_measurement_block_layout(
        spin_pulsar.to_timing_observation_view(), adapter
    )
    measurement_blocks = layout.evaluate(result, n_states=3)

    for block, rows in enumerate(layout.row_indices_by_block):
        size = rows.size
        covariance = np.asarray(measurement_blocks.R_padded)[block, :size, :size]
        np.testing.assert_allclose(
            covariance,
            np.asarray(flat_covariance)[np.ix_(rows, rows)],
            rtol=1.0e-14,
            atol=0.0,
        )
    assert not hasattr(measurement_blocks, "measurement_covariance_s2_by_block")

    np.testing.assert_array_equal(measurement_blocks.obs_dim_by_epoch, [3, 1, 1])
    np.testing.assert_allclose(
        measurement_blocks.H_padded[0, :, 0],
        -1.0 / spin_pulsar.omega_ref_rad_s,
    )
    np.testing.assert_array_equal(measurement_blocks.H_padded[:, :, 1:], 0.0)
    np.testing.assert_array_equal(measurement_blocks.R_padded[1, 0, 1:], 0.0)
    np.testing.assert_array_equal(measurement_blocks.R_padded[1, 1:, 0], 0.0)
    np.testing.assert_array_equal(
        np.diag(np.asarray(measurement_blocks.R_padded[1]))[1:],
        PADDED_VARIANCE_S2,
    )


def test_state_responses_map_through_phase_observation_with_inert_padding():
    spin_pulsar = _spin_pulsar()
    adapter = build_discovery_measurement_adapter(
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
        spin_pulsar.to_timing_observation_view(), adapter
    )
    measurement_blocks = layout.evaluate(
        adapter.evaluate(_parameters(adapter)), n_states=3
    )

    phase_responses = np.array([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0]])
    state_responses = np.full((3, 3, 2), 1.0e6)
    state_responses[:, 0, :] = phase_responses

    design = np.asarray(layout.map_state_responses_to_design(state_responses))
    expected = np.einsum(
        "bms,bsd->bmd",
        np.asarray(measurement_blocks.H_padded),
        state_responses,
    )

    np.testing.assert_allclose(design, expected)
    for block, rows in enumerate(layout.row_indices_by_block):
        size = rows.size
        expected_realized = np.broadcast_to(
            -phase_responses[block] / spin_pulsar.omega_ref_rad_s,
            (size, phase_responses.shape[1]),
        )
        np.testing.assert_allclose(design[block, :size], expected_realized)
        assert np.all(design[block, :size] < 0.0)
        np.testing.assert_array_equal(design[block, size:], 0.0)


def test_dataset_and_adapter_row_counts_must_match_at_layout_construction():
    spin_pulsar = _spin_pulsar()
    adapter = replace(
        build_discovery_measurement_adapter(
            spin_pulsar,
            config=MeasurementConfig(
                selection_flag="be",
                equad_convention="t2equad",
                ecorr_selection=(
                    EcorrAllValuesSelectionConfig(kind="all_values", flag="be"),
                ),
            ),
        ),
        discovery_quantization_toa_s=np.arange(spin_pulsar.n_rows - 1),
    )
    with pytest.raises(ValueError, match="row counts differ"):
        build_timing_measurement_block_layout(
            spin_pulsar.to_timing_observation_view(), adapter
        )


def test_sampled_measurement_parameters_remain_jax_differentiable():
    spin_pulsar = _spin_pulsar()
    adapter = build_discovery_measurement_adapter(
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
        spin_pulsar.to_timing_observation_view(), adapter
    )
    fixed = _parameters(adapter)

    def summed_covariance(efac):
        parameters = {**fixed, "J1234+5678_A_efac": efac}
        evaluation = adapter.evaluate(parameters)
        assert not hasattr(evaluation, "flat_covariance_s2")
        assert not hasattr(evaluation, "ecorr_basis")
        measurement_blocks = layout.evaluate(evaluation, n_states=3)
        assert not hasattr(measurement_blocks, "flat_covariance_s2")
        return measurement_blocks.R_padded.sum()

    gradient = jax.grad(summed_covariance)(2.0)
    assert np.isfinite(gradient)
    assert gradient > 0
    assert np.isfinite(jax.jit(summed_covariance)(2.0))


def test_full_standard_kf_likelihood_is_jitted_and_differentiable():
    spin_pulsar = _spin_pulsar()
    adapter = build_discovery_measurement_adapter(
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
        spin_pulsar.to_timing_observation_view(), adapter
    )
    fixed = _parameters(adapter)
    n_blocks = len(layout.row_indices_by_block)
    n_states = 3
    F = jnp.broadcast_to(jnp.eye(n_states), (n_blocks - 1, n_states, n_states))
    B = jnp.zeros((n_blocks - 1, n_states))
    Q = jnp.broadcast_to(
        jnp.diag(jnp.array([1.0e-12, 1.0e-16, 1.0e-16])),
        (n_blocks - 1, n_states, n_states),
    )

    def log_likelihood(noise_values):
        parameters = {
            **fixed,
            "J1234+5678_A_efac": noise_values[0],
            "J1234+5678_be_A_log10_ecorr": noise_values[1],
        }
        measurement_blocks = layout.evaluate(
            adapter.evaluate(parameters), n_states=n_states
        )
        kf_inputs = PreparedKFInputs(
            y=measurement_blocks.y_padded,
            H=measurement_blocks.H_padded,
            R=measurement_blocks.R_padded,
            F=F,
            B=B,
            Q=Q,
            x0=jnp.zeros(n_states),
            P0=jnp.zeros((n_states, n_states)),
            obs_dim_by_epoch=measurement_blocks.obs_dim_by_epoch,
        )
        return KalmanFilterStandard(kf_inputs).get_likelihood()

    point = jnp.array([2.0, -6.5])
    eager = log_likelihood(point)
    compiled = jax.jit(log_likelihood)(point)
    gradient = jax.jit(jax.grad(log_likelihood))(point)
    assert np.isfinite(eager)
    np.testing.assert_allclose(compiled, eager)
    assert np.all(np.isfinite(gradient))
    assert np.all(gradient != 0.0)
