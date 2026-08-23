import jax
import jax.numpy as jnp
import numpy as np

from psrspin.adapters.discovery_measurement import (
    DiscoveryMeasurementEvaluation,
    build_discovery_measurement_adapter,
)
from psrspin.observations.timing_blocks import (
    PADDED_VARIANCE_S2,
    build_timing_measurement_block_layout,
)
from psrspin.timing_dataset import TimingDataset


def _dataset(times_s, backend_flags) -> TimingDataset:
    times_s = np.asarray(times_s, dtype=np.float64)
    n_rows = times_s.size
    return TimingDataset(
        pulsar_name="J1234+5678",
        residual_s=np.linspace(-3.0e-6, 2.0e-6, n_rows),
        site_toa_mjd=np.longdouble("60000")
        + times_s.astype(np.longdouble) / np.longdouble("86400"),
        site_time_scale=np.repeat("tdb", n_rows),
        ssb_toa_s=times_s,
        state_time_s=times_s - times_s[0],
        time_origin_mjd_tdb=np.longdouble("60000"),
        nominal_uncertainty_s=np.linspace(1.0e-6, 2.0e-6, n_rows),
        frequency_mhz=np.linspace(700.0, 1400.0, n_rows),
        backend_flags=np.asarray(backend_flags),
        omega_ref_rad_s=np.full(n_rows, 100.0),
        sky_position_icrs=np.array([1.0, 0.0, 0.0]),
        timing_design_matrix=np.empty((n_rows, 0)),
        timing_design_labels=(),
        timing_design_units=(),
        removed_owned_labels=("Offset", "F0", "F1"),
        row_id=np.arange(n_rows, dtype=np.int64),
        input_hashes=(("input.par", "a" * 64), ("input.tim", "b" * 64)),
        software_versions=(("discovery", "pinned-test"),),
        provenance=(("adapter", "unit-test"),),
    )


def _measurement_parameters(adapter):
    return {
        name: 1.5 if name.endswith("_efac") else -6.0
        for name in adapter.parameter_names
    }


def _singleton_layout(n_blocks):
    times_s = np.arange(n_blocks, dtype=np.float64) * 2.1
    dataset = _dataset(times_s, np.repeat("A", n_blocks))
    adapter = build_discovery_measurement_adapter(dataset)
    return build_timing_measurement_block_layout(dataset, adapter)


def _evaluate_arrays(layout, diagonal, coefficient_variance):
    evaluation = DiscoveryMeasurementEvaluation(
        diagonal_variance_s2=diagonal,
        ecorr_coefficient_variance_s2=coefficient_variance,
        row_id=layout.row_id,
    )
    measurement_blocks = layout.evaluate(evaluation, n_states=3)
    return (
        measurement_blocks.y_padded,
        measurement_blocks.H_padded,
        measurement_blocks.R_padded,
    )


def _primitive_names(jaxpr):
    names = []
    for equation in jaxpr.eqns:
        names.append(equation.primitive.name)
        nested = equation.params.get("jaxpr")
        if nested is not None:
            names.extend(_primitive_names(getattr(nested, "jaxpr", nested)))
    return tuple(names)


def test_vectorized_layout_matches_discovery_oracle_and_gradients():
    dataset = _dataset(
        [0.0, 0.2, 0.3, 2.1, 2.3, 5.0],
        ["A", "A", "B", "A", "B", "A"],
    )
    adapter = build_discovery_measurement_adapter(dataset)
    layout = build_timing_measurement_block_layout(dataset, adapter)
    parameters = _measurement_parameters(adapter)
    evaluation = adapter.evaluate(parameters)
    adapter.validate_evaluation(evaluation)
    measurement_blocks = layout.evaluate(evaluation, n_states=4)
    layout.validate_evaluation(measurement_blocks, evaluation)
    flat_oracle = adapter.materialize_flat_covariance_oracle(evaluation)

    for rows, covariance in zip(
        layout.row_indices_by_block,
        measurement_blocks.measurement_covariance_s2_by_block,
    ):
        np.testing.assert_array_equal(
            covariance, np.asarray(flat_oracle)[np.ix_(rows, rows)]
        )
    np.testing.assert_array_equal(measurement_blocks.H_padded[:, :, 1:], 0.0)

    ecorr_name = next(
        name for name in adapter.parameter_names if name.endswith("_log10_ecorr")
    )

    def vectorized(log10_ecorr):
        varied = {**parameters, ecorr_name: log10_ecorr}
        return layout.evaluate(adapter.evaluate(varied), n_states=4).R_padded

    def explicit_oracle(log10_ecorr):
        varied = {**parameters, ecorr_name: log10_ecorr}
        flat = adapter.materialize_flat_covariance_oracle(adapter.evaluate(varied))
        n_blocks = len(layout.row_indices_by_block)
        max_rows = max(rows.size for rows in layout.row_indices_by_block)
        padded = jnp.zeros((n_blocks, max_rows, max_rows), dtype=jnp.float64)
        diagonal = jnp.arange(max_rows)
        padded = padded.at[:, diagonal, diagonal].set(PADDED_VARIANCE_S2)
        for block, rows in enumerate(layout.row_indices_by_block):
            padded = padded.at[block, : rows.size, : rows.size].set(
                flat[jnp.ix_(rows, rows)]
            )
        return padded

    np.testing.assert_allclose(
        jax.jacrev(vectorized)(-6.2),
        jax.jacrev(explicit_oracle)(-6.2),
        rtol=1.0e-14,
        atol=0.0,
    )

def test_layout_evaluation_uses_two_gathers_and_no_scatters():
    layout = _singleton_layout(16)
    closed = jax.make_jaxpr(
        lambda diagonal, ecorr: _evaluate_arrays(layout, diagonal, ecorr)
    )(jnp.ones(16), jnp.ones(16))
    primitives = _primitive_names(closed.jaxpr)

    assert primitives.count("gather") == 2
    assert not any(name.startswith("scatter") for name in primitives)


def test_singleton_layout_jaxpr_is_independent_of_block_count():
    primitive_sequences = []
    for n_blocks in (8, 512):
        layout = _singleton_layout(n_blocks)
        assert len(layout.row_indices_by_block) == n_blocks
        closed = jax.make_jaxpr(
            lambda diagonal, ecorr: _evaluate_arrays(layout, diagonal, ecorr)
        )(jnp.ones(n_blocks), jnp.ones(n_blocks))
        primitive_sequences.append(_primitive_names(closed.jaxpr))

    assert primitive_sequences[1] == primitive_sequences[0]
    assert len(primitive_sequences[1]) < 64
