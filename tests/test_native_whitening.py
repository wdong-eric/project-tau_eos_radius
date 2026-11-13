"""Python buffer contracts and dense-reference checks for native whitening."""

import ctypes

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from psrspin.reference import materialize_state_space_observation_moments
from psrspin.statespace import PreparedKFInputs
from psrspin.statespace.filtering.rust_whitening import (
    make_whitener_callback,
    make_whitener_ffi,
)
from psrspin.statespace.filtering.whitening import innovation_whiten

native = pytest.importorskip("psrspin_core")
FLOAT_INPUTS = ("x0", "p0", "f", "q", "b", "y", "h", "r", "design")


def _inputs(n_states=2, n_epochs=3, n_design_cols=2, scale=1.0, max_obs_dim=3):
    counts = np.array([1, 2, 1][:n_epochs], dtype=np.int64)
    x0 = 0.2 * np.arange(1, n_states + 1, dtype=np.float64)
    p0 = np.diag(1.0 + 0.2 * np.arange(n_states)) + 0.05 * (
        np.ones((n_states, n_states)) - np.eye(n_states)
    )
    f = np.empty((n_epochs - 1, n_states, n_states))
    q = np.empty_like(f)
    b = np.empty((n_epochs - 1, n_states))
    for t in range(n_epochs - 1):
        f[t] = np.fromfunction(
            lambda i, j: np.where(i == j, 0.8 + 0.05 * t, 0.02 * (i + 2 * j + t + 1)),
            (n_states, n_states),
        )
        q[t] = 0.01 + np.eye(n_states) * (0.09 + 0.05 * t)
        b[t] = 0.04 * (np.arange(n_states) + t + 1)
    y = np.zeros((n_epochs, max_obs_dim))
    h = np.zeros((n_epochs, max_obs_dim, n_states))
    r = np.broadcast_to(
        np.eye(max_obs_dim), (n_epochs, max_obs_dim, max_obs_dim)
    ).copy()
    design = np.zeros((n_epochs, max_obs_dim, n_design_cols))
    for e, count in enumerate(counts):
        y[e, :count] = 0.4 * (e + np.arange(count) + 1)
        h[e, :count] = np.fromfunction(
            lambda i, j: 0.3 * (e + i + 2 * j + 1),
            (count, n_states),
        )
        r[e, :count, :count] = 0.02 + np.diag(0.68 + 0.1 * (e + np.arange(count)))
        design[e, :count] = np.fromfunction(
            lambda i, j: 0.2 + np.sin(e + 2 * i + j + 1),
            (count, n_design_cols),
        )
        r[e, :count, :count] *= scale
    # Change physical covariance scales while retaining unit covariance in fixed padding.
    p0 *= scale
    q *= scale
    for values in (x0, b, y, design):
        values *= np.sqrt(scale)
    return dict(
        max_obs_dim=max_obs_dim,
        n_design_cols=n_design_cols,
        obs_dim_by_epoch=counts,
        x0=x0,
        p0=p0,
        f=f,
        q=q,
        b=b,
        y=y,
        h=h,
        r=r,
        design=design,
    )


def _flat_arguments(inputs):
    return {
        name: value.reshape(-1) if isinstance(value, np.ndarray) else value
        for name, value in inputs.items()
    }


def _prepared_kf(inputs):
    return PreparedKFInputs(
        y=inputs["y"],
        H=inputs["h"],
        R=inputs["r"],
        F=inputs["f"],
        Q=inputs["q"],
        B=inputs["b"],
        x0=inputs["x0"],
        P0=inputs["p0"],
        obs_dim_by_epoch=inputs["obs_dim_by_epoch"],
    )


@pytest.mark.parametrize("n_states", [2, 3])
@pytest.mark.parametrize("n_epochs", [1, 3])
@pytest.mark.parametrize("n_design_cols", [0, 2])
def test_forward_matches_dense_and_preserves_input_buffers(
    n_states, n_epochs, n_design_cols
):
    inputs = _inputs(n_states, n_epochs, n_design_cols)
    arguments = _flat_arguments(inputs)
    snapshots = {
        name: value.copy()
        for name, value in arguments.items()
        if isinstance(value, np.ndarray)
    }
    z, g, logdet = native._native_whiten(**arguments)

    mask = (
        np.arange(inputs["max_obs_dim"])[None, :] < inputs["obs_dim_by_epoch"][:, None]
    )
    if n_epochs == 1:
        # PreparedKFInputs requires E >= 2; the native interface also supports E = 1.
        h = inputs["h"][0, : inputs["obs_dim_by_epoch"][0]]
        mean = h @ inputs["x0"]
        covariance = h @ inputs["p0"] @ h.T + inputs["r"][0, : len(h), : len(h)]
    else:
        kf = _prepared_kf(inputs)
        moments = materialize_state_space_observation_moments(kf)
        mean, covariance = np.asarray(moments.mean), np.asarray(moments.covariance)
    chol = np.linalg.cholesky(covariance)
    expected_z = np.zeros_like(inputs["y"])
    expected_g = np.zeros_like(inputs["design"])
    expected_z[mask] = np.linalg.solve(chol, inputs["y"][mask] - mean)
    expected_g[mask] = np.linalg.solve(chol, inputs["design"][mask])
    for actual, expected in ((z, expected_z), (g, expected_g)):
        assert actual.shape == (expected.size,)
        assert actual.dtype == np.float64
        assert actual.flags.c_contiguous
        np.testing.assert_allclose(actual, expected.reshape(-1), rtol=1e-11, atol=1e-12)
        np.testing.assert_array_equal(actual.reshape(expected.shape)[~mask], 0.0)
    assert isinstance(logdet, float)
    np.testing.assert_allclose(
        logdet, 2.0 * np.log(np.diag(chol)).sum(), rtol=1e-11, atol=1e-12
    )
    for name, expected in snapshots.items():
        np.testing.assert_array_equal(arguments[name], expected)


def test_forward_recomputes_from_current_inputs_and_owns_outputs():
    arguments = _flat_arguments(_inputs())
    first_z, first_g, first_logdet = native._native_whiten(**arguments)
    saved_z, saved_g = first_z.copy(), first_g.copy()
    arguments["y"][0] += 0.5
    second_z, second_g, second_logdet = native._native_whiten(**arguments)
    assert not np.allclose(second_z, first_z)
    np.testing.assert_array_equal(second_g, first_g)
    assert second_logdet == first_logdet
    second_z.fill(123.0)
    second_g.fill(456.0)
    np.testing.assert_array_equal(first_z, saved_z)
    np.testing.assert_array_equal(first_g, saved_g)
    assert not any(np.shares_memory(first_z, arguments[name]) for name in FLOAT_INPUTS)
    assert not any(np.shares_memory(first_g, arguments[name]) for name in FLOAT_INPUTS)


@pytest.mark.parametrize("name", (*FLOAT_INPUTS, "obs_dim_by_epoch"))
def test_forward_rejects_wrong_dtypes(name):
    arguments = _flat_arguments(_inputs())
    dtype = np.int32 if name == "obs_dim_by_epoch" else np.float32
    arguments[name] = arguments[name].astype(dtype)
    with pytest.raises(TypeError, match=name):
        native._native_whiten(**arguments)


@pytest.mark.parametrize("name", (*FLOAT_INPUTS, "obs_dim_by_epoch"))
def test_forward_rejects_noncontiguous_buffers(name):
    arguments = _flat_arguments(_inputs())
    values = arguments[name]
    storage = np.zeros(2 * values.size, dtype=values.dtype)
    storage[::2] = values
    arguments[name] = storage[::2]
    with pytest.raises(TypeError, match="contiguous"):
        native._native_whiten(**arguments)


def test_forward_requires_flat_buffers():
    arguments = _flat_arguments(_inputs())
    arguments["p0"] = arguments["p0"].reshape(2, 2)
    with pytest.raises(TypeError, match="p0"):
        native._native_whiten(**arguments)


@pytest.mark.parametrize("invalid", ["length", "count", "covariance"])
def test_forward_propagates_core_errors_and_allows_a_subsequent_valid_call(invalid):
    inputs = _inputs()
    if invalid == "length":
        inputs["p0"] = inputs["p0"].reshape(-1)[:-1]
        message = "p0 buffer length mismatch: expected 4, got 3"
    elif invalid == "count":
        inputs["obs_dim_by_epoch"][1] = 0
        message = "epoch 1: observation count"
    else:
        inputs["h"][0, 0] = 0.0
        inputs["r"][0, 0, 0] = 0.0
        message = "epoch 0:.*positive definite"
    with pytest.raises(ValueError, match=message):
        native._native_whiten(**_flat_arguments(inputs))
    result = native._native_whiten(**_flat_arguments(_inputs()))
    assert all(np.all(np.isfinite(value)) for value in result)


def _directions(inputs, scale):
    directions = {}
    for field, name in enumerate(FLOAT_INPUTS):
        values = inputs[name]
        direction = 0.04 * np.cos(
            np.arange(values.size).reshape(values.shape) + 2 * field + 1
        )
        if name in ("p0", "q", "r"):
            direction = scale * 0.5 * (direction + direction.swapaxes(-1, -2))
        elif name in ("x0", "b", "y", "design"):
            direction *= np.sqrt(scale)
        directions[name] = direction
    mask = (
        np.arange(inputs["max_obs_dim"])[None, :] < inputs["obs_dim_by_epoch"][:, None]
    )
    for name in ("y", "h", "design"):
        directions[name][~mask] = 0.0
    directions["r"][~(mask[:, :, None] & mask[:, None, :])] = 0.0
    return directions


@pytest.mark.parametrize("n_states", [2, 3])
@pytest.mark.parametrize("n_epochs", [1, 3])
@pytest.mark.parametrize("n_design_cols", [0, 2])
@pytest.mark.parametrize("scale", [1.0, 1e-8])
@pytest.mark.parametrize(
    "weights",
    [
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0),
        (0.7, -0.4, 0.6),
    ],
    ids=["z", "G", "logdet", "mixed"],
)
def test_pullback_matches_directional_finite_differences(
    n_states,
    n_epochs,
    n_design_cols,
    scale,
    weights,
):
    inputs = _inputs(n_states, n_epochs, n_design_cols, scale)
    arguments = _flat_arguments(inputs)
    directions = {
        name: values.reshape(-1) for name, values in _directions(inputs, scale).items()
    }
    z_bar = weights[0] * np.cos(2 * np.arange(inputs["y"].size) + 1.0)
    g_bar = weights[1] * np.sin(np.arange(inputs["design"].size) + 1.0)
    logdet_bar = -0.7 * weights[2]
    snapshots = {name: arguments[name].copy() for name in FLOAT_INPUTS}
    saved_z_bar, saved_g_bar = z_bar.copy(), g_bar.copy()
    bars = native._native_whiten_pullback(
        **arguments,
        z_bar=z_bar,
        g_bar=g_bar,
        logdet_bar=logdet_bar,
    )
    assert isinstance(bars, tuple)
    assert len(bars) == len(FLOAT_INPUTS)
    for name, bar in zip(FLOAT_INPUTS, bars, strict=True):
        assert bar.shape == arguments[name].shape
        assert bar.dtype == np.float64
        assert bar.flags.c_contiguous
        assert np.all(np.isfinite(bar))
        np.testing.assert_array_equal(arguments[name], snapshots[name])
    np.testing.assert_array_equal(z_bar, saved_z_bar)
    np.testing.assert_array_equal(g_bar, saved_g_bar)

    for active in (*FLOAT_INPUTS, "all"):
        reverse = sum(
            np.vdot(bar, directions[name])
            for name, bar in zip(FLOAT_INPUTS, bars, strict=True)
            if active in (name, "all")
        )

        def value_at(step):
            perturbed = dict(arguments)
            for name in FLOAT_INPUTS:
                if active in (name, "all"):
                    perturbed[name] = arguments[name] + step * directions[name]
            z, g, logdet = native._native_whiten(**perturbed)
            return np.vdot(z_bar, z) + np.vdot(g_bar, g) + logdet_bar * logdet

        for step in (1e-4, 1e-5):
            finite = (value_at(step) - value_at(-step)) / (2.0 * step)
            np.testing.assert_allclose(
                reverse,
                finite,
                rtol=2e-7,
                atol=2e-7,
                err_msg=f"input={active}, step={step}",
            )


@pytest.mark.parametrize("n_states", [2, 3])
@pytest.mark.parametrize("n_epochs", [1, 3])
@pytest.mark.parametrize("n_design_cols", [0, 2])
@pytest.mark.parametrize("padding_seed", [137.0, np.nan], ids=["nonzero", "nan"])
def test_pullback_ignores_padded_seeds_and_returns_zero_padded_cotangents(
    n_states,
    n_epochs,
    n_design_cols,
    padding_seed,
):
    inputs = _inputs(n_states, n_epochs, n_design_cols)
    arguments = _flat_arguments(inputs)
    mask = (
        np.arange(inputs["max_obs_dim"])[None, :] < inputs["obs_dim_by_epoch"][:, None]
    )
    z_bar = np.cos(np.arange(inputs["y"].size) + 1.0).reshape(inputs["y"].shape)
    g_bar = np.sin(np.arange(inputs["design"].size) + 2.0).reshape(
        inputs["design"].shape
    )
    expected = native._native_whiten_pullback(
        **arguments,
        z_bar=z_bar.reshape(-1),
        g_bar=g_bar.reshape(-1),
        logdet_bar=0.3,
    )
    by_name = dict(zip(FLOAT_INPUTS, expected, strict=True))
    for name in ("y", "h", "design"):
        np.testing.assert_array_equal(
            by_name[name].reshape(inputs[name].shape)[~mask], 0.0
        )
    real_covariance = mask[:, :, None] & mask[:, None, :]
    np.testing.assert_array_equal(
        by_name["r"].reshape(inputs["r"].shape)[~real_covariance], 0.0
    )

    z_bar[~mask] = padding_seed
    g_bar[~mask] = padding_seed
    changed = native._native_whiten_pullback(
        **arguments,
        z_bar=z_bar.reshape(-1),
        g_bar=g_bar.reshape(-1),
        logdet_bar=0.3,
    )
    for actual, reference in zip(changed, expected, strict=True):
        np.testing.assert_array_equal(actual, reference)
    z_bar[mask] = 0.0
    g_bar[mask] = 0.0
    padding_only = native._native_whiten_pullback(
        **arguments,
        z_bar=z_bar.reshape(-1),
        g_bar=g_bar.reshape(-1),
        logdet_bar=0.0,
    )
    for bar in padding_only:
        np.testing.assert_array_equal(bar, 0.0)


@pytest.mark.parametrize("name", ["z_bar", "g_bar"])
@pytest.mark.parametrize("invalid", ["length", "dtype", "strides"])
def test_pullback_rejects_invalid_seed_buffers(name, invalid):
    arguments = _flat_arguments(_inputs())
    seeds = dict(
        z_bar=np.ones_like(arguments["y"]), g_bar=np.ones_like(arguments["design"])
    )
    if invalid == "length":
        seeds[name] = seeds[name][:-1]
        error, message = ValueError, f"{name} buffer length mismatch"
    elif invalid == "dtype":
        seeds[name] = seeds[name].astype(np.float32)
        error, message = TypeError, name
    else:
        seeds[name] = np.ones(2 * seeds[name].size)[::2]
        error, message = TypeError, "contiguous"
    with pytest.raises(error, match=message):
        native._native_whiten_pullback(**arguments, **seeds, logdet_bar=0.3)


@pytest.fixture(
    params=[
        pytest.param(make_whitener_callback, id="callback"),
        pytest.param(
            make_whitener_ffi,
            id="ffi",
            marks=pytest.mark.skipif(
                not hasattr(native, "ffi_registrations"),
                reason="requires the native ffi feature",
            ),
        ),
    ]
)
def whitener_factory(request):
    with jax.default_device(jax.devices("cpu")[0]):
        yield request.param


def _whitener_case(n_states, n_design_cols, scale, factory):
    inputs = _inputs(n_states, 3, n_design_cols, scale)
    values = tuple(jnp.asarray(inputs[name]) for name in FLOAT_INPUTS)
    whiten = factory(_prepared_kf(inputs), n_design_cols)
    mask = jnp.asarray(
        np.arange(inputs["max_obs_dim"])[None, :]
        < inputs["obs_dim_by_epoch"][:, None]
    )
    real_covariance = mask[:, :, None] & mask[:, None, :]

    def reference(*arrays):
        current = dict(inputs)
        current.update(zip(FLOAT_INPUTS, arrays, strict=True))
        # The native VJP represents covariance derivatives on the symmetric subspace.
        # Apply the same domain before AD, rather than compare skew cotangent components.
        for name in ("p0", "q", "r"):
            covariance = current[name]
            current[name] = 0.5 * (covariance + jnp.swapaxes(covariance, -1, -2))
        # Fix inert padding before AD: its values are constants, not model inputs.
        current["y"] = jnp.where(mask, current["y"], 0.0)
        current["h"] = jnp.where(mask[:, :, None], current["h"], 0.0)
        current["r"] = jnp.where(
            real_covariance, current["r"], jnp.eye(inputs["max_obs_dim"])
        )
        current["design"] = jnp.where(mask[:, :, None], current["design"], 0.0)
        return innovation_whiten(_prepared_kf(current), current["design"])

    return inputs, values, whiten, reference


@pytest.mark.parametrize("n_states", [2, 3])
@pytest.mark.parametrize("n_design_cols", [0, 2])
@pytest.mark.parametrize("scale", [1.0, 1e-8])
def test_whitener_jit_and_vjp_match_jax_reference(
    whitener_factory, n_states, n_design_cols, scale
):
    inputs, values, whiten, reference = _whitener_case(
        n_states, n_design_cols, scale, whitener_factory
    )
    compiled = jax.jit(whiten)
    actual_outputs, actual_pullback = jax.vjp(compiled, *values)
    expected_outputs, expected_pullback = jax.vjp(reference, *values)
    for actual, expected in zip(actual_outputs, expected_outputs, strict=True):
        assert actual.shape == expected.shape
        assert actual.dtype == jnp.float64
        np.testing.assert_allclose(actual, expected, rtol=2e-11, atol=2e-12)

    compiled_pullback = jax.jit(actual_pullback)
    seed_z = np.cos(np.arange(inputs["y"].size) + 1.0).reshape(inputs["y"].shape)
    seed_g = np.sin(np.arange(inputs["design"].size) + 2.0).reshape(
        inputs["design"].shape
    )
    for weights in (
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0),
        (0.7, -0.4, 0.6),
    ):
        seeds = (
            jnp.asarray(weights[0] * seed_z),
            jnp.asarray(weights[1] * seed_g),
            jnp.asarray(-0.7 * weights[2]),
        )
        actual_bars = compiled_pullback(seeds)
        expected_bars = expected_pullback(seeds)
        assert len(actual_bars) == len(FLOAT_INPUTS)
        for name, actual, expected in zip(
            FLOAT_INPUTS, actual_bars, expected_bars, strict=True
        ):
            assert actual.shape == inputs[name].shape
            assert actual.dtype == jnp.float64
            # Compare dimensionless cotangents across both covariance scales.
            if name in ("p0", "q", "r"):
                unit = scale
            elif name in ("x0", "b", "y", "design"):
                unit = np.sqrt(scale)
            else:
                unit = 1.0
            np.testing.assert_allclose(
                actual * unit,
                expected * unit,
                rtol=2e-10,
                atol=2e-11,
                err_msg=f"input={name}, weights={weights}",
            )
        mask = (
            np.arange(inputs["max_obs_dim"])[None, :]
            < inputs["obs_dim_by_epoch"][:, None]
        )
        for field in (5, 6, 8):
            np.testing.assert_array_equal(np.asarray(actual_bars[field])[~mask], 0.0)
        np.testing.assert_array_equal(
            np.asarray(actual_bars[7])[~(mask[:, :, None] & mask[:, None, :])], 0.0
        )

    directions = _directions(inputs, scale)
    changed = tuple(
        value + 0.2 * directions[name]
        for name, value in zip(FLOAT_INPUTS, values, strict=True)
    )
    changed_outputs = compiled(*changed)
    for actual, expected in zip(changed_outputs, reference(*changed), strict=True):
        np.testing.assert_allclose(actual, expected, rtol=2e-11, atol=2e-12)
    assert not np.allclose(changed_outputs[0], actual_outputs[0])


@pytest.mark.parametrize("n_states", [2, 3])
@pytest.mark.parametrize("n_design_cols", [0, 2])
@pytest.mark.parametrize("scale", [1.0, 1e-8])
def test_whitener_jit_value_and_grad_propagates_to_parameters(
    whitener_factory, n_states, n_design_cols, scale
):
    inputs, values, whiten, reference = _whitener_case(
        n_states, n_design_cols, scale, whitener_factory
    )
    directions = _directions(inputs, scale)

    def objective(theta, whitener):
        current = tuple(
            value + theta[i] * directions[name]
            for i, (name, value) in enumerate(zip(FLOAT_INPUTS, values, strict=True))
        )
        z, g, logdet = whitener(*current)
        return 0.5 * jnp.sum(z**2) + 0.2 * jnp.sum(g**2) + 0.3 * logdet

    actual_target = jax.jit(jax.value_and_grad(lambda theta: objective(theta, whiten)))
    expected_target = jax.jit(
        jax.value_and_grad(lambda theta: objective(theta, reference))
    )
    for theta in (jnp.zeros(9), 0.1 * jnp.cos(jnp.arange(9, dtype=jnp.float64))):
        actual_value, actual_gradient = actual_target(theta)
        expected_value, expected_gradient = expected_target(theta)
        assert actual_gradient.shape == (9,)
        np.testing.assert_allclose(
            actual_value, expected_value, rtol=2e-11, atol=2e-12
        )
        np.testing.assert_allclose(
            actual_gradient, expected_gradient, rtol=2e-10, atol=2e-11
        )


@pytest.mark.parametrize("n_design_cols", [0, 2])
def test_whitener_factory_inside_jit_does_not_leak_tracers(
    whitener_factory, n_design_cols
):
    inputs, values, _, reference = _whitener_case(
        3, n_design_cols, 1.0, whitener_factory
    )
    directions = _directions(inputs, 1.0)

    def objective(theta, create_inside_trace):
        arrays = tuple(
            value + theta[i] * directions[name]
            for i, (name, value) in enumerate(zip(FLOAT_INPUTS, values, strict=True))
        )
        if create_inside_trace:
            current = {**inputs, **dict(zip(FLOAT_INPUTS, arrays, strict=True))}
            whiten = whitener_factory(_prepared_kf(current), n_design_cols)
        else:
            whiten = reference
        z, g, logdet = whiten(*arrays)
        return 0.5 * jnp.sum(z**2) + 0.2 * jnp.sum(g**2) + 0.3 * logdet

    actual = jax.jit(jax.value_and_grad(lambda theta: objective(theta, True)))
    expected = jax.jit(jax.value_and_grad(lambda theta: objective(theta, False)))
    with jax.checking_leaks():
        for theta in (jnp.zeros(9), 0.1 * jnp.sin(jnp.arange(9, dtype=jnp.float64))):
            actual_value, actual_gradient = actual(theta)
            expected_value, expected_gradient = expected(theta)
            np.testing.assert_allclose(
                actual_value, expected_value, rtol=2e-11, atol=2e-12
            )
            np.testing.assert_allclose(
                actual_gradient, expected_gradient, rtol=2e-10, atol=2e-11
            )


@pytest.mark.parametrize("n_design_cols", [0, 2])
@pytest.mark.parametrize("output_index", [0, 1, 2], ids=["z", "g", "logdet"])
def test_whitener_value_and_grad_with_unused_outputs(
    whitener_factory, n_design_cols, output_index
):
    inputs, values, whiten, reference = _whitener_case(
        2, n_design_cols, 1.0, whitener_factory
    )

    def objective(arrays, function):
        # Unused outputs make JAX supply zero cotangents to the custom backward.
        return jnp.sum(function(*arrays)[output_index])

    expected_value, expected_bars = jax.value_and_grad(
        lambda arrays: objective(arrays, reference)
    )(values)
    actual_target = jax.value_and_grad(lambda arrays: objective(arrays, whiten))
    for target in (actual_target, jax.jit(actual_target)):
        actual_value, actual_bars = target(values)
        np.testing.assert_allclose(actual_value, expected_value, rtol=2e-11, atol=2e-12)
        assert len(actual_bars) == len(FLOAT_INPUTS)
        for name, actual, expected in zip(
            FLOAT_INPUTS, actual_bars, expected_bars, strict=True
        ):
            assert actual.shape == inputs[name].shape
            np.testing.assert_allclose(actual, expected, rtol=2e-10, atol=2e-11)


@pytest.mark.skipif(
    not hasattr(native, "ffi_registrations"), reason="requires the native ffi feature"
)
@pytest.mark.parametrize("use_jit", [False, True], ids=["eager", "jit"])
@pytest.mark.parametrize("n_states", [2, 3])
@pytest.mark.parametrize("n_design_cols", [0, 2])
@pytest.mark.parametrize("scale", [1.0, 1e-8])
def test_ffi_forward_matches_callback(n_states, n_design_cols, scale, use_jit):
    inputs = _inputs(n_states, 3, n_design_cols, scale)
    kf = _prepared_kf(inputs)
    callback = make_whitener_callback(kf, n_design_cols)
    whiten = make_whitener_ffi(kf, n_design_cols)
    if use_jit:
        whiten = jax.jit(whiten)
    mask = (
        np.arange(inputs["max_obs_dim"])[None, :]
        < inputs["obs_dim_by_epoch"][:, None]
    )
    directions = _directions(inputs, scale)

    with jax.default_device(jax.devices("cpu")[0]):
        for step in (0.0, 0.2):
            values = tuple(
                jnp.asarray(inputs[name] + step * directions[name])
                for name in FLOAT_INPUTS
            )
            outputs = whiten(*values)
            expected = callback(*values)
            assert isinstance(outputs, tuple)
            assert len(outputs) == 3
            for actual, reference in zip(outputs, expected, strict=True):
                assert actual.shape == reference.shape
                assert actual.dtype == jnp.float64
                np.testing.assert_allclose(
                    actual, reference, rtol=2e-11, atol=2e-12
                )
            np.testing.assert_array_equal(np.asarray(outputs[0])[~mask], 0.0)
            np.testing.assert_array_equal(np.asarray(outputs[1])[~mask], 0.0)
            if step == 0.0:
                first_z = np.asarray(outputs[0]).copy()
            else:
                assert not np.allclose(outputs[0], first_z)


@pytest.mark.skipif(
    not hasattr(native, "ffi_registrations"), reason="requires the native ffi feature"
)
@pytest.mark.parametrize("n_states", [2, 3])
@pytest.mark.parametrize("n_design_cols", [0, 2])
def test_ffi_forward_is_invariant_to_extra_padding(n_states, n_design_cols):
    inputs = _inputs(n_states, 3, n_design_cols)
    callback = make_whitener_callback(_prepared_kf(inputs), n_design_cols)
    mask = (
        np.arange(inputs["max_obs_dim"])[None, :]
        < inputs["obs_dim_by_epoch"][:, None]
    )
    # Add inert channels without changing any realized observations or covariances.
    padded = _inputs(n_states, 3, n_design_cols, max_obs_dim=5)
    whiten = jax.jit(make_whitener_ffi(_prepared_kf(padded), n_design_cols))
    padded_mask = (
        np.arange(padded["max_obs_dim"])[None, :]
        < padded["obs_dim_by_epoch"][:, None]
    )

    with jax.default_device(jax.devices("cpu")[0]):
        expected = callback(*(jnp.asarray(inputs[name]) for name in FLOAT_INPUTS))
        actual = whiten(*(jnp.asarray(padded[name]) for name in FLOAT_INPUTS))
        for result, reference, name in zip(
            actual[:2], expected[:2], ("y", "design"), strict=True
        ):
            assert result.shape == padded[name].shape
            np.testing.assert_allclose(
                np.asarray(result)[padded_mask],
                np.asarray(reference)[mask],
                rtol=2e-11,
                atol=2e-12,
            )
            np.testing.assert_array_equal(np.asarray(result)[~padded_mask], 0.0)
        np.testing.assert_allclose(actual[2], expected[2], rtol=2e-11, atol=2e-12)


@pytest.fixture(scope="module")
def ffi_targets():
    if not hasattr(native, "ffi_registrations"):
        pytest.skip("requires the native ffi feature")
    targets = native.ffi_registrations()
    for name, capsule in targets.items():
        jax.ffi.register_ffi_target(name, capsule, platform="cpu", api_version=1)
    with jax.default_device(jax.devices("cpu")[0]):
        yield targets


def _ffi_pullback_call(inputs):
    return jax.ffi.ffi_call(
        "psrspin_whiten_pullback",
        tuple(
            jax.ShapeDtypeStruct(inputs[name].shape, np.float64)
            for name in FLOAT_INPUTS
        ),
        vmap_method="sequential",
    )


def test_ffi_registrations_hold_distinct_stable_handler_pointers(ffi_targets):
    assert set(ffi_targets) == {"psrspin_whiten", "psrspin_whiten_pullback"}
    is_valid = ctypes.pythonapi.PyCapsule_IsValid
    is_valid.argtypes = [ctypes.py_object, ctypes.c_char_p]
    is_valid.restype = ctypes.c_int
    get_pointer = ctypes.pythonapi.PyCapsule_GetPointer
    get_pointer.argtypes = [ctypes.py_object, ctypes.c_char_p]
    get_pointer.restype = ctypes.c_void_p
    get_destructor = ctypes.pythonapi.PyCapsule_GetDestructor
    get_destructor.argtypes = [ctypes.py_object]
    get_destructor.restype = ctypes.c_void_p

    repeated = native.ffi_registrations()
    addresses = []
    for name, capsule in ffi_targets.items():
        label = b"xla._CUSTOM_CALL_TARGET"
        assert is_valid(capsule, label) == 1
        assert is_valid(repeated[name], label) == 1
        address = get_pointer(capsule, label)
        assert address is not None
        assert address == get_pointer(repeated[name], label)
        assert get_destructor(capsule) is None
        addresses.append(address)
    assert len(set(addresses)) == 2


@pytest.mark.parametrize("n_states", [2, 3])
@pytest.mark.parametrize("n_epochs", [1, 3])
@pytest.mark.parametrize("n_design_cols", [0, 2])
@pytest.mark.parametrize("scale", [1.0, 1e-8])
def test_direct_ffi_pullback_matches_native_and_directional_finite_differences(
    ffi_targets, n_states, n_epochs, n_design_cols, scale
):
    inputs = _inputs(n_states, n_epochs, n_design_cols, scale)
    counts = jnp.asarray(inputs["obs_dim_by_epoch"])
    values = tuple(jnp.asarray(inputs[name]) for name in FLOAT_INPUTS)
    pullback = _ffi_pullback_call(inputs)
    compiled = jax.jit(pullback)
    forward = jax.ffi.ffi_call(
        "psrspin_whiten",
        (
            jax.ShapeDtypeStruct(inputs["y"].shape, np.float64),
            jax.ShapeDtypeStruct(inputs["design"].shape, np.float64),
            jax.ShapeDtypeStruct((), np.float64),
        ),
        vmap_method="sequential",
    )
    directions = _directions(inputs, scale)
    seed_z = np.cos(2 * np.arange(inputs["y"].size) + 1.0).reshape(inputs["y"].shape)
    seed_g = np.sin(np.arange(inputs["design"].size) + 1.0).reshape(
        inputs["design"].shape
    )

    for weights in (
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0),
        (0.7, -0.4, 0.6),
    ):
        seeds = (
            jnp.asarray(weights[0] * seed_z),
            jnp.asarray(weights[1] * seed_g),
            jnp.asarray(-0.7 * weights[2]),
        )
        expected = native._native_whiten_pullback(
            **_flat_arguments(inputs),
            z_bar=np.asarray(seeds[0]).reshape(-1),
            g_bar=np.asarray(seeds[1]).reshape(-1),
            logdet_bar=float(seeds[2]),
        )
        bars = compiled(counts, *values, *seeds)
        for result in (pullback(counts, *values, *seeds), bars):
            assert isinstance(result, tuple)
            assert len(result) == len(FLOAT_INPUTS)
            for name, actual, reference in zip(
                FLOAT_INPUTS, result, expected, strict=True
            ):
                assert actual.shape == inputs[name].shape
                assert actual.dtype == jnp.float64
                np.testing.assert_allclose(
                    actual,
                    reference.reshape(actual.shape),
                    rtol=2e-11,
                    atol=2e-12,
                    err_msg=f"input={name}, weights={weights}",
                )

        reverse = sum(
            np.vdot(bar, directions[name])
            for name, bar in zip(FLOAT_INPUTS, bars, strict=True)
        )

        def value_at(step):
            perturbed = tuple(
                value + step * directions[name]
                for name, value in zip(FLOAT_INPUTS, values, strict=True)
            )
            outputs = forward(counts, *perturbed)
            return sum(
                np.vdot(seed, value)
                for seed, value in zip(seeds, outputs, strict=True)
            )

        for step in (1e-4, 1e-5):
            finite = (value_at(step) - value_at(-step)) / (2.0 * step)
            np.testing.assert_allclose(
                reverse,
                finite,
                rtol=2e-7,
                atol=2e-7,
                err_msg=f"weights={weights}, step={step}",
            )


@pytest.mark.parametrize("n_states", [2, 3])
@pytest.mark.parametrize("n_design_cols", [0, 2])
@pytest.mark.parametrize("padding_seed", [137.0, np.nan], ids=["nonzero", "nan"])
@pytest.mark.parametrize("use_custom_vjp", [False, True], ids=["direct", "custom_vjp"])
def test_ffi_pullback_ignores_padding(
    ffi_targets, n_states, n_design_cols, padding_seed, use_custom_vjp
):
    inputs = _inputs(n_states, 3, n_design_cols)
    values = tuple(jnp.asarray(inputs[name]) for name in FLOAT_INPUTS)
    counts = jnp.asarray(inputs["obs_dim_by_epoch"])
    if use_custom_vjp:
        whiten = make_whitener_ffi(_prepared_kf(inputs), n_design_cols)
        _, pullback = jax.vjp(jax.jit(whiten), *values)
    else:
        call = _ffi_pullback_call(inputs)
        pullback = lambda seeds: call(counts, *values, *seeds)
    pullback = jax.jit(pullback)
    mask = (
        np.arange(inputs["max_obs_dim"])[None, :]
        < inputs["obs_dim_by_epoch"][:, None]
    )
    z_bar = np.cos(np.arange(inputs["y"].size) + 1.0).reshape(inputs["y"].shape)
    g_bar = np.sin(np.arange(inputs["design"].size) + 2.0).reshape(
        inputs["design"].shape
    )
    expected = native._native_whiten_pullback(
        **_flat_arguments(inputs),
        z_bar=z_bar.reshape(-1),
        g_bar=g_bar.reshape(-1),
        logdet_bar=0.3,
    )
    z_bar[~mask] = padding_seed
    g_bar[~mask] = padding_seed
    bars = pullback((jnp.asarray(z_bar), jnp.asarray(g_bar), jnp.asarray(0.3)))
    for actual, reference in zip(bars, expected, strict=True):
        np.testing.assert_allclose(
            actual, reference.reshape(actual.shape), rtol=2e-11, atol=2e-12
        )
    by_name = dict(zip(FLOAT_INPUTS, bars, strict=True))
    for name in ("y", "h", "design"):
        np.testing.assert_array_equal(np.asarray(by_name[name])[~mask], 0.0)
    real_covariance = mask[:, :, None] & mask[:, None, :]
    np.testing.assert_array_equal(np.asarray(by_name["r"])[~real_covariance], 0.0)

    z_bar[mask] = 0.0
    g_bar[mask] = 0.0
    padding_only = pullback((jnp.asarray(z_bar), jnp.asarray(g_bar), jnp.asarray(0.0)))
    for bar in padding_only:
        np.testing.assert_array_equal(bar, 0.0)


@pytest.mark.parametrize(
    "invalid",
    ["seed_dtype", "seed_rank", "seed_length", "output_length", "count", "covariance"],
)
def test_direct_ffi_pullback_reports_errors_and_recovers(ffi_targets, invalid):
    inputs = _inputs()
    values = tuple(jnp.asarray(inputs[name]) for name in FLOAT_INPUTS)
    args = (
        jnp.asarray(inputs["obs_dim_by_epoch"]),
        *values,
        jnp.ones_like(values[5]),
        jnp.ones_like(values[8]),
        jnp.asarray(0.3),
    )
    bad_args = list(args)
    bad_call = _ffi_pullback_call(inputs)
    if invalid == "seed_dtype":
        bad_args[10] = args[10].astype(jnp.float32)
        message = "Wrong buffer dtype"
    elif invalid == "seed_rank":
        bad_args[10] = args[10].reshape(-1)
        message = "Wrong buffer rank"
    elif invalid == "seed_length":
        bad_args[10] = args[10][:-1]
        message = "z_bar buffer length mismatch"
    elif invalid == "output_length":
        specs = [jax.ShapeDtypeStruct(value.shape, np.float64) for value in values]
        specs[-1] = jax.ShapeDtypeStruct((*values[-1].shape[:2], 3), np.float64)
        bad_call = jax.ffi.ffi_call(
            "psrspin_whiten_pullback", tuple(specs), vmap_method="sequential"
        )
        message = "design_bar buffer length mismatch"
    elif invalid == "count":
        bad_args[0] = args[0].at[1].set(0)
        message = "epoch 1: observation count"
    else:
        bad_args[8] = args[8].at[0, 0, 0].set(-100.0)  # R at the first epoch.
        message = "positive definite"
    with pytest.raises(jax.errors.JaxRuntimeError, match=message) as error:
        jax.block_until_ready(jax.jit(bad_call)(*bad_args))
    assert "INVALID_ARGUMENT" in str(error.value)

    result = jax.jit(_ffi_pullback_call(inputs))(*args)
    assert all(np.all(np.isfinite(bar)) for bar in result)
