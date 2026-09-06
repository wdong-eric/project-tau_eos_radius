from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from psrspin.config import MeasurementConfig
from psrspin.observations import SpinPulsar
from psrspin.observations.measurement_noise import (
    build_discovery_measurement_adapter,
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
        "J1234+5678_A_log10_ecorr": -6.5,
        "J1234+5678_B_log10_ecorr": -5.5,
    }
    assert set(values) == set(adapter.parameter_names)
    values.update(overrides)
    return values


def test_adapter_calls_pinned_discovery_factories_with_explicit_conventions(
    monkeypatch,
):
    from discovery import signals

    calls = {}
    original_measurement = signals.makenoise_measurement
    original_ecorr = signals.makegp_ecorr

    def capture_measurement(proxy, **kwargs):
        calls["measurement"] = kwargs
        return original_measurement(proxy, **kwargs)

    def capture_ecorr(proxy, **kwargs):
        calls["ecorr"] = kwargs
        calls["ecorr_object"] = original_ecorr(proxy, **kwargs)
        return calls["ecorr_object"]

    monkeypatch.setattr(signals, "makenoise_measurement", capture_measurement)
    monkeypatch.setattr(signals, "makegp_ecorr", capture_ecorr)
    adapter = build_discovery_measurement_adapter(
        _spin_pulsar().to_discovery_measurement_view(selection_flag="be"),
        config=MeasurementConfig(selection_flag="be", equad_convention="t2equad"),
    )

    assert calls["measurement"] == {
        "tnequad": False,
        "ecorr": False,
        "enterprise": False,
    }
    assert calls["ecorr"] == {
        "noisedict": {},
        "scale": 1,
        "enterprise": False,
    }
    assert adapter.parameter_names == (
        "J1234+5678_A_efac",
        "J1234+5678_B_efac",
        "J1234+5678_A_log10_t2equad",
        "J1234+5678_B_log10_t2equad",
        "J1234+5678_A_log10_ecorr",
        "J1234+5678_B_log10_ecorr",
    )
    parameters = _parameters(adapter)
    np.testing.assert_allclose(
        adapter.evaluate(parameters).ecorr_coefficient_variance_s2,
        calls["ecorr_object"].Phi.getN(parameters),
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
    config = MeasurementConfig(selection_flag="be", equad_convention=equad_convention)
    adapter = build_discovery_measurement_adapter(
        spin_pulsar.to_discovery_measurement_view(selection_flag=config.selection_flag),
        config=config,
    )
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
    # Discovery's enterprise=False convention gives even singleton epochs an
    # ECORR coefficient, so rows 2, 3, and 4 receive its variance on-diagonal.
    assert expected_flat[3, 3] > expected_diagonal[3]
    np.testing.assert_array_equal(
        np.count_nonzero(support_matrix_oracle, axis=1), np.ones(5)
    )
    assert not hasattr(adapter, "ecorr_basis")
    assert not hasattr(result, "ecorr_basis")
    assert all(support.ndim == 1 for support in adapter.ecorr_support_rows)


def test_proxy_uses_positive_precision_preserving_ssb_translation():
    spin_pulsar = _spin_pulsar()
    adapter = build_discovery_measurement_adapter(
        spin_pulsar.to_discovery_measurement_view(selection_flag="be"),
        config=MeasurementConfig(selection_flag="be", equad_convention="t2equad"),
    )
    expected_translation = 2.0 - np.min(spin_pulsar.pulsar.toas)
    assert np.all(adapter.discovery_quantization_toa_s > 1.0)
    np.testing.assert_array_equal(
        adapter.discovery_quantization_toa_s,
        spin_pulsar.pulsar.toas + expected_translation,
    )


def test_positive_translation_preserves_one_second_quantization_boundary():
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
        spin_pulsar.to_discovery_measurement_view(selection_flag="be"),
        config=MeasurementConfig(selection_flag="be", equad_convention="t2equad"),
    )

    translated_bins = signals.quantize(adapter.discovery_quantization_toa_s)
    absolute_bins = signals.quantize(60000.0 * 86400.0 + ssb_time)
    assert translated_bins[1] != translated_bins[0]
    assert absolute_bins[1] == absolute_bins[0]
    layout = build_timing_measurement_block_layout(
        spin_pulsar.to_timing_observation_view(), adapter
    )
    assert layout.row_indices_by_block[0].tolist() == [0]
    assert layout.row_indices_by_block[1].tolist() == [1]


def test_adapter_rejects_invalid_translated_discovery_clock():
    largest = np.finfo(np.float64).max
    spin_pulsar = _spin_pulsar(toas=np.array([-largest, 0.0, 1.0, 2.0, largest]))

    with (
        np.errstate(over="ignore"),
        pytest.raises(ValueError, match="finite and more than one second"),
    ):
        build_discovery_measurement_adapter(
            spin_pulsar.to_discovery_measurement_view(selection_flag="be"),
            config=MeasurementConfig(selection_flag="be", equad_convention="t2equad"),
        )


@pytest.mark.parametrize(
    ("failure", "message"),
    [
        ("row_misaligned", "row-misaligned ECORR support matrix"),
        ("nonbinary", "ECORR supports must be binary"),
        ("not_a_partition", "cover each row exactly once"),
        ("empty_column", "empty ECORR support column"),
    ],
)
def test_adapter_checks_discovery_ecorr_support_semantics(
    monkeypatch, failure, message
):
    from discovery import signals

    original_makegp_ecorr = signals.makegp_ecorr

    def malformed_makegp_ecorr(*args, **kwargs):
        ecorr_gp = original_makegp_ecorr(*args, **kwargs)
        support_matrix = np.asarray(ecorr_gp.F).copy()
        if failure == "row_misaligned":
            support_matrix = support_matrix[:-1]
        elif failure == "nonbinary":
            support_matrix = support_matrix.astype(np.float64)
            support_matrix[0, 0] = 0.5
        elif failure == "not_a_partition":
            support_matrix[0, 2] = True
        else:
            support_matrix = np.column_stack(
                (support_matrix, np.zeros(support_matrix.shape[0], dtype=bool))
            )
        ecorr_gp.F = support_matrix
        return ecorr_gp

    monkeypatch.setattr(signals, "makegp_ecorr", malformed_makegp_ecorr)
    with pytest.raises(ValueError, match=message):
        build_discovery_measurement_adapter(
            _spin_pulsar().to_discovery_measurement_view(selection_flag="be"),
            config=MeasurementConfig(selection_flag="be", equad_convention="t2equad"),
        )


@pytest.mark.parametrize(
    ("term", "message"),
    [
        ("diagonal", "row-misaligned diagonal covariance"),
        ("ecorr", "ECORR prior with the wrong dimension"),
    ],
)
def test_adapter_checks_discovery_evaluation_shapes(monkeypatch, term, message):
    adapter = build_discovery_measurement_adapter(
        _spin_pulsar().to_discovery_measurement_view(selection_flag="be"),
        config=MeasurementConfig(selection_flag="be", equad_convention="t2equad"),
    )
    if term == "diagonal":
        monkeypatch.setattr(adapter._measurement_noise, "getN", lambda _: jnp.ones(4))
    else:
        monkeypatch.setattr(adapter._ecorr_prior, "getN", lambda _: jnp.ones(3))

    with pytest.raises(ValueError, match=message):
        adapter.evaluate(_parameters(adapter))


def test_mixed_backend_rows_share_physical_block_and_use_weighted_state_time():
    spin_pulsar = _spin_pulsar()
    adapter = build_discovery_measurement_adapter(
        spin_pulsar.to_discovery_measurement_view(selection_flag="be"),
        config=MeasurementConfig(selection_flag="be", equad_convention="t2equad"),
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
        spin_pulsar.to_discovery_measurement_view(selection_flag="be"),
        config=MeasurementConfig(selection_flag="be", equad_convention="t2equad"),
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
        spin_pulsar.to_discovery_measurement_view(selection_flag="be"),
        config=MeasurementConfig(selection_flag="be", equad_convention="t2equad"),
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
        spin_pulsar.to_discovery_measurement_view(selection_flag="be"),
        config=MeasurementConfig(selection_flag="be", equad_convention="t2equad"),
    )
    layout = build_timing_measurement_block_layout(
        spin_pulsar.to_timing_observation_view(), adapter
    )

    np.testing.assert_allclose(layout.state_time_s, [0.2, 3.0])
    np.testing.assert_allclose(layout.max_state_time_span_s, [0.4, 0.0])
    np.testing.assert_allclose(layout.max_unaveraged_ssb_span_s, [0.2, 0.0])


def test_singleton_heavy_production_storage_is_compact_not_n_by_n():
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
        spin_pulsar.to_discovery_measurement_view(selection_flag="be"),
        config=MeasurementConfig(selection_flag="be", equad_convention="t2equad"),
    )
    layout = build_timing_measurement_block_layout(
        spin_pulsar.to_timing_observation_view(), adapter
    )

    # Discovery's pinned factory transiently creates U during preprocessing,
    # but the retained adapter/layout contain only one support index per row.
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
        spin_pulsar.to_discovery_measurement_view(selection_flag="be"),
        config=MeasurementConfig(selection_flag="be", equad_convention="t2equad"),
    )
    result = adapter.evaluate(_parameters(adapter))
    validate_discovery_measurement_covariance(adapter, result)
    flat_covariance = materialize_flat_covariance_oracle(adapter, result)
    layout = build_timing_measurement_block_layout(
        spin_pulsar.to_timing_observation_view(), adapter
    )
    measurement_blocks = layout.evaluate(result, n_states=3)
    layout.validate_evaluation(measurement_blocks, result)

    for block, rows in enumerate(layout.row_indices_by_block):
        size = rows.size
        covariance = np.asarray(measurement_blocks.R_padded)[block, :size, :size]
        np.testing.assert_array_equal(
            covariance, np.asarray(flat_covariance)[np.ix_(rows, rows)]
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
        spin_pulsar.to_discovery_measurement_view(selection_flag="be"),
        config=MeasurementConfig(selection_flag="be", equad_convention="t2equad"),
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


def test_layout_validation_rejects_padding_to_padding_covariance():
    spin_pulsar = _spin_pulsar()
    adapter = build_discovery_measurement_adapter(
        spin_pulsar.to_discovery_measurement_view(selection_flag="be"),
        config=MeasurementConfig(selection_flag="be", equad_convention="t2equad"),
    )
    result = adapter.evaluate(_parameters(adapter))
    layout = build_timing_measurement_block_layout(
        spin_pulsar.to_timing_observation_view(), adapter
    )
    measurement_blocks = layout.evaluate(result, n_states=3)
    corrupted_R = np.asarray(measurement_blocks.R_padded).copy()
    corrupted_R[1, 1, 2] = 0.2
    corrupted_R[1, 2, 1] = 0.2

    with pytest.raises(ValueError, match="inert padding"):
        layout.validate_evaluation(
            replace(measurement_blocks, R_padded=corrupted_R), result
        )


def test_layout_validation_rejects_truncated_block_outputs():
    spin_pulsar = _spin_pulsar()
    adapter = build_discovery_measurement_adapter(
        spin_pulsar.to_discovery_measurement_view(selection_flag="be"),
        config=MeasurementConfig(selection_flag="be", equad_convention="t2equad"),
    )
    result = adapter.evaluate(_parameters(adapter))
    layout = build_timing_measurement_block_layout(
        spin_pulsar.to_timing_observation_view(), adapter
    )
    measurement_blocks = layout.evaluate(result, n_states=3)
    truncated = replace(
        measurement_blocks,
        y_padded=measurement_blocks.y_padded[:0],
        H_padded=measurement_blocks.H_padded[:0],
        R_padded=measurement_blocks.R_padded[:0],
        obs_dim_by_epoch=np.array([], dtype=np.int32),
    )

    with pytest.raises(ValueError, match="dimensions differ"):
        layout.validate_evaluation(truncated, result)


def test_dataset_and_adapter_row_counts_must_match_at_layout_construction():
    spin_pulsar = _spin_pulsar()
    adapter = replace(
        build_discovery_measurement_adapter(
            spin_pulsar.to_discovery_measurement_view(selection_flag="be"),
            config=MeasurementConfig(selection_flag="be", equad_convention="t2equad"),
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
        spin_pulsar.to_discovery_measurement_view(selection_flag="be"),
        config=MeasurementConfig(selection_flag="be", equad_convention="t2equad"),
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
        spin_pulsar.to_discovery_measurement_view(selection_flag="be"),
        config=MeasurementConfig(selection_flag="be", equad_convention="t2equad"),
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
            "J1234+5678_A_log10_ecorr": noise_values[1],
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
