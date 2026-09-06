import jax
import jax.numpy as jnp
import numpy as np

from psrspin.config import MeasurementConfig
from psrspin.observations import SpinPulsar
from psrspin.observations.measurement_noise import (
    DiscoveryMeasurementEvaluation,
    build_discovery_measurement_adapter,
)
from psrspin.observations.timing_blocks import (
    PADDED_VARIANCE_S2,
    build_timing_measurement_block_layout,
)
from psrspin.reference import (
    materialize_flat_covariance_oracle,
    validate_discovery_measurement_covariance,
)


def _spin_pulsar(times_s, backend_flags) -> SpinPulsar:
    from discovery.pulsar import Pulsar

    times_s = np.asarray(times_s, dtype=np.float64)
    n_rows = times_s.size
    pulsar = Pulsar()
    pulsar.name = "J1234+5678"
    pulsar.residuals = np.linspace(-3.0e-6, 2.0e-6, n_rows)
    pulsar.toas = times_s
    pulsar.toaerrs = np.linspace(1.0e-6, 2.0e-6, n_rows)
    pulsar.freqs = np.linspace(700.0, 1400.0, n_rows)
    pulsar.pos = np.array([1.0, 0.0, 0.0])
    pulsar.Mmat = np.empty((n_rows, 0))
    pulsar.fitpars = ()
    pulsar.flags = {"be": np.asarray(backend_flags)}
    return SpinPulsar(
        pulsar=pulsar,
        state_time_s=times_s - times_s[0],
        omega_ref_rad_s=100.0,
        timing_design_units=(),
    )


def _measurement_parameters(adapter):
    return {
        name: 1.5 if name.endswith("_efac") else -6.0
        for name in adapter.parameter_names
    }


def _singleton_layout(n_blocks):
    times_s = np.arange(n_blocks, dtype=np.float64) * 2.1
    spin_pulsar = _spin_pulsar(times_s, np.repeat("A", n_blocks))
    adapter = build_discovery_measurement_adapter(
        spin_pulsar.to_discovery_measurement_view(selection_flag="be"),
        config=MeasurementConfig(selection_flag="be", equad_convention="t2equad"),
    )
    return build_timing_measurement_block_layout(
        spin_pulsar.to_timing_observation_view(), adapter
    )


def _evaluate_arrays(layout, diagonal, coefficient_variance):
    evaluation = DiscoveryMeasurementEvaluation(
        diagonal_variance_s2=diagonal,
        ecorr_coefficient_variance_s2=coefficient_variance,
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
    spin_pulsar = _spin_pulsar(
        [0.0, 0.2, 0.3, 2.1, 2.3, 5.0],
        ["A", "A", "B", "A", "B", "A"],
    )
    adapter = build_discovery_measurement_adapter(
        spin_pulsar.to_discovery_measurement_view(selection_flag="be"),
        config=MeasurementConfig(selection_flag="be", equad_convention="t2equad"),
    )
    layout = build_timing_measurement_block_layout(
        spin_pulsar.to_timing_observation_view(), adapter
    )
    parameters = _measurement_parameters(adapter)
    evaluation = adapter.evaluate(parameters)
    validate_discovery_measurement_covariance(adapter, evaluation)
    measurement_blocks = layout.evaluate(evaluation, n_states=4)
    layout.validate_evaluation(measurement_blocks, evaluation)
    flat_oracle = materialize_flat_covariance_oracle(adapter, evaluation)

    for block, rows in enumerate(layout.row_indices_by_block):
        size = rows.size
        covariance = measurement_blocks.R_padded[block, :size, :size]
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
        flat = materialize_flat_covariance_oracle(adapter, adapter.evaluate(varied))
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
