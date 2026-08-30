"""JAX dynamics for the one-component white stochastic-torque model.

The state is ``(delta_phi_c, delta_omega_c)`` and obeys

``d(delta_phi_c) = delta_omega_c dt``
``d(delta_omega_c) = delta_omgc_dot dt + sqrt(Qc) dW``.
"""

import jax.numpy as jnp

from .._shapes import (
    MatrixSxS,
    MatrixSxSByTransition,
    Scalar,
    ScalarByTransition,
    VectorS,
    VectorSByTransition,
)


def make_KFmats_FQB_1C_STRN(
    dts: ScalarByTransition, delta_omgc_dot: Scalar, Qc: Scalar
) -> tuple[MatrixSxSByTransition, MatrixSxSByTransition, VectorSByTransition]:
    """Return the exact discrete transition, covariance, and drive."""
    dts = jnp.asarray(dts, dtype=jnp.float64)
    delta_omgc_dot = jnp.asarray(delta_omgc_dot, dtype=jnp.float64)
    Qc = jnp.asarray(Qc, dtype=jnp.float64)
    zeros = jnp.zeros_like(dts)
    ones = jnp.ones_like(dts)

    F = jnp.stack(
        (
            jnp.stack((ones, dts), axis=-1),
            jnp.stack((zeros, ones), axis=-1),
        ),
        axis=-2,
    )
    B = delta_omgc_dot * jnp.stack((0.5 * dts**2, dts), axis=-1)
    Q00 = Qc * dts**3 / 3.0
    Q01 = Qc * dts**2 / 2.0
    Q11 = Qc * dts
    Q = jnp.stack(
        (
            jnp.stack((Q00, Q01), axis=-1),
            jnp.stack((Q01, Q11), axis=-1),
        ),
        axis=-2,
    )
    return F, Q, B


def make_initial_state_1C_timing(
    delta_phic_0: Scalar, delta_omgc_0: Scalar
) -> tuple[VectorS, MatrixSxS]:
    """Return the sampled pre-observation state with exact zero covariance."""
    x0 = jnp.asarray([delta_phic_0, delta_omgc_0], dtype=jnp.float64)
    return x0, jnp.zeros((2, 2), dtype=jnp.float64)
