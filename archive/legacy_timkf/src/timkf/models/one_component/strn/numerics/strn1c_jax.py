"""JAX dynamics for the one-component white stochastic-torque model.

The state is ``[delta_phi_c, delta_omega_c]``:

* ``delta_phi_c = phi_c - phi_ref`` is the observed/crust phase residual in
  radians after subtracting the chosen reference timing trend.
* ``delta_omega_c = Omega_c - Omega_ref`` is the residual spin angular
  frequency of the same component.

The continuous-time model is

    d(delta_phi_c) = delta_omega_c dt
    d(delta_omega_c) = delta_omgc_dot dt + sqrt(Qc) dW

where ``delta_omgc_dot`` is the residual deterministic spin-down relative to
the reference trend and ``Qc`` is the white torque noise strength.
"""

import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

dtype = jnp.float64


def make_KFmats_FQB_1C_STRN(dts, delta_omgc_dot, Qc):
    """Return exact discrete Kalman matrices for white stochastic torque.

    Parameters
    ----------
    dts
        Time intervals between consecutive phase epochs.
    delta_omgc_dot
        Residual deterministic spin-down relative to the reference timing
        trend.
    Qc
        White torque noise strength driving ``delta_omega_c``.
    """
    dts = jnp.asarray(dts, dtype=dtype)
    delta_omgc_dot = jnp.asarray(delta_omgc_dot, dtype=dtype)
    Qc = jnp.asarray(Qc, dtype=dtype)

    zeros = jnp.zeros_like(dts, dtype=dtype)
    ones = jnp.ones_like(dts, dtype=dtype)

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


def make_initial_state_1C_STRN(delta_phic_0, delta_omgc_0, measurement_R, dt_av):
    """Return initial residual state and covariance for the 1C STRN filter."""
    delta_phic_0 = jnp.asarray(delta_phic_0, dtype=dtype)
    delta_omgc_0 = jnp.asarray(delta_omgc_0, dtype=dtype)

    phase_cov_arr = jnp.asarray(measurement_R, dtype=dtype)
    if phase_cov_arr.ndim == 0:
        phase_cov = phase_cov_arr
    elif phase_cov_arr.ndim == 1:
        phase_cov = phase_cov_arr[0]
    else:
        phase_cov = phase_cov_arr[0, 0]
    freq_cov = phase_cov / jnp.asarray(dt_av, dtype=dtype) ** 2

    x0 = jnp.asarray([delta_phic_0, delta_omgc_0], dtype=dtype)
    P0 = jnp.diag(jnp.asarray([phase_cov, freq_cov], dtype=dtype))
    return x0, P0


def make_initial_state_1C_timing(delta_phic_0, delta_omgc_0):
    """Return the sampled pre-observation state for the timing interface."""
    x0 = jnp.asarray([delta_phic_0, delta_omgc_0], dtype=dtype)
    P0 = jnp.zeros((2, 2), dtype=dtype)
    return x0, P0
