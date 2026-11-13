import jax
import numpy as np

from .kalman import PreparedKFInputs


def make_whitener_callback(kf_inputs: PreparedKFInputs, n_design_cols: int):
    import psrspin_core

    obs_dim_by_epoch = np.array(
        kf_inputs.obs_dim_by_epoch, dtype=np.int64, order="C", copy=True
    )
    max_obs_dim = kf_inputs.max_obs_dim
    design_shape = (*kf_inputs.y.shape, n_design_cols)

    input_specs = (
        jax.ShapeDtypeStruct(kf_inputs.x0.shape, np.float64),
        jax.ShapeDtypeStruct(kf_inputs.P0.shape, np.float64),
        jax.ShapeDtypeStruct(kf_inputs.F.shape, np.float64),
        jax.ShapeDtypeStruct(kf_inputs.Q.shape, np.float64),
        jax.ShapeDtypeStruct(kf_inputs.B.shape, np.float64),
        jax.ShapeDtypeStruct(kf_inputs.y.shape, np.float64),
        jax.ShapeDtypeStruct(kf_inputs.H.shape, np.float64),
        jax.ShapeDtypeStruct(kf_inputs.R.shape, np.float64),
        jax.ShapeDtypeStruct(design_shape, np.float64),
    )

    # whitened z, design matrix, and logdet
    output_specs = (
        jax.ShapeDtypeStruct(kf_inputs.y.shape, np.float64),
        jax.ShapeDtypeStruct(design_shape, np.float64),
        jax.ShapeDtypeStruct((), np.float64),
    )

    y_shape = kf_inputs.y.shape

    def forward_callback(*inputs):
        input_buffers = tuple(np.ascontiguousarray(v).reshape(-1) for v in inputs)
        z, G, logdet = psrspin_core._native_whiten(
            max_obs_dim, n_design_cols, obs_dim_by_epoch, *input_buffers
        )
        return (z.reshape(y_shape), G.reshape(design_shape), np.float64(logdet))

    def backward_callback(*args):
        # args: x0, P0, F, Q, B, y, H, R, design, z_bar, G_bar, logdet_bar
        inputs = args[:9]
        z_bar, g_bar, logdet_bar = args[9:]

        input_buffers = tuple(np.ascontiguousarray(v).reshape(-1) for v in inputs)
        z_bar_buffer = np.ascontiguousarray(z_bar).reshape(-1)
        g_bar_buffer = np.ascontiguousarray(g_bar).reshape(-1)
        logdet_bar = float(np.asarray(logdet_bar))
        flat_gradients = psrspin_core._native_whiten_pullback(
            max_obs_dim,
            n_design_cols,
            obs_dim_by_epoch,
            *input_buffers,
            z_bar_buffer,
            g_bar_buffer,
            logdet_bar,
        )

        return tuple(
            bar.reshape(spec.shape)
            for bar, spec in zip(flat_gradients, input_specs, strict=True)
        )

    @jax.custom_vjp
    def whiten(*inputs):
        return jax.pure_callback(
            forward_callback, output_specs, *inputs, vmap_method="sequential"
        )

    def whiten_fwd(*inputs):
        return whiten(*inputs), inputs

    def whiten_bwd(saved_inputs, cotangents):
        return jax.pure_callback(
            backward_callback,
            input_specs,
            *saved_inputs,
            *cotangents,
            vmap_method="sequential",
        )

    whiten.defvjp(whiten_fwd, whiten_bwd)
    return whiten


_TARGET = "psrspin_whiten"
_registered = False


def _ensure_ffi_targets():
    if not jax.config.x64_enabled:
        raise ValueError("rust_ffi whitening requires jax_enable_x64=True")

    global _registered
    if _registered:
        return
    import psrspin_core

    if not hasattr(psrspin_core, "ffi_registrations"):
        raise ImportError("psrspin_core was built without the ffi feature")

    for name, capsule in psrspin_core.ffi_registrations().items():
        jax.ffi.register_ffi_target(name, capsule, platform="cpu")
    _registered = True


def make_whitener_ffi(kf_inputs: PreparedKFInputs, n_design_cols: int):
    _ensure_ffi_targets()

    obs_dim_by_epoch = np.array(
        kf_inputs.obs_dim_by_epoch, dtype=np.int64, order="C", copy=True
    )
    y_shape = kf_inputs.y.shape
    design_shape = (*y_shape, n_design_cols)

    input_specs = (
        jax.ShapeDtypeStruct(kf_inputs.x0.shape, np.float64),
        jax.ShapeDtypeStruct(kf_inputs.P0.shape, np.float64),
        jax.ShapeDtypeStruct(kf_inputs.F.shape, np.float64),
        jax.ShapeDtypeStruct(kf_inputs.Q.shape, np.float64),
        jax.ShapeDtypeStruct(kf_inputs.B.shape, np.float64),
        jax.ShapeDtypeStruct(kf_inputs.y.shape, np.float64),
        jax.ShapeDtypeStruct(kf_inputs.H.shape, np.float64),
        jax.ShapeDtypeStruct(kf_inputs.R.shape, np.float64),
        jax.ShapeDtypeStruct(design_shape, np.float64),
    )

    output_specs = (
        jax.ShapeDtypeStruct(y_shape, np.float64),
        jax.ShapeDtypeStruct(design_shape, np.float64),
        jax.ShapeDtypeStruct((), np.float64),
    )

    forward_call = jax.ffi.ffi_call(_TARGET, output_specs, vmap_method="sequential")
    pullback_call = jax.ffi.ffi_call(
        _TARGET + "_pullback", input_specs, vmap_method="sequential"
    )

    @jax.custom_vjp
    def whiten(x0, p0, f, q, b, y, h, r, design):
        return forward_call(obs_dim_by_epoch, x0, p0, f, q, b, y, h, r, design)

    def whiten_fwd(*inputs):
        return whiten(*inputs), inputs

    def whiten_bwd(saved_inputs, cotangents):
        return tuple(pullback_call(obs_dim_by_epoch, *saved_inputs, *cotangents))

    whiten.defvjp(whiten_fwd, whiten_bwd)

    return whiten
