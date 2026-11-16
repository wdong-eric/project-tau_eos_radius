"""Exercise configured whitening backends and complete benchmark accounting."""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from psrspin.statespace import innovation_whiten


@pytest.fixture
def driver(monkeypatch):
    pytest.importorskip("psrspin_core")
    script = Path(__file__).parents[1] / "scripts" / "benchmark_full_likelihood.py"
    monkeypatch.syspath_prepend(str(script.parent))
    spec = importlib.util.spec_from_file_location("benchmark_full_likelihood", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    with module.jax.default_device(module.jax.devices("cpu")[0]):
        yield module


@pytest.mark.parametrize("whitening_backend", ["jax", "rust_callback", "rust_ffi"])
def test_prepare_runtime_selects_backend_and_preserves_likelihood(
    driver, whitening_backend
):
    native = pytest.importorskip("psrspin_core")
    if whitening_backend == "rust_ffi" and not hasattr(native, "ffi_registrations"):
        pytest.skip("requires the native ffi feature")
    jax = driver.jax
    with jax.default_device(jax.devices("cpu")[0]):
        reference = driver.prepare_runtime(driver.CASES["small"])
        runtime = driver.prepare_runtime(
            driver.CASES["small"], whitening_backend=whitening_backend
        )
        assert reference.config.backend.whitening == "jax"
        assert reference.hybrid_model.whitening_backend == "jax"
        assert runtime.config.backend.whitening == whitening_backend
        assert runtime.hybrid_model.whitening_backend == whitening_backend
        assert runtime.config.model_dump(exclude={"backend"}) == (
            reference.config.model_dump(exclude={"backend"})
        )
        assert runtime.registry.sampled_names == reference.registry.sampled_names

        reference_value, theta, point = driver.canonical._value_function(reference)
        value, actual_theta, actual_point = driver.canonical._value_function(runtime)
        np.testing.assert_array_equal(actual_theta, theta)
        assert actual_point == point
        reference_evaluate = jax.jit(jax.value_and_grad(reference_value))
        evaluate = jax.jit(jax.value_and_grad(value))
        for factor in (1.0, 1.01):
            expected_value, expected_gradient = reference_evaluate(theta * factor)
            actual_value, actual_gradient = evaluate(theta * factor)
            assert np.isfinite(actual_value)
            assert np.isfinite(actual_gradient).all()
            np.testing.assert_allclose(
                actual_value, expected_value, rtol=1e-10, atol=1e-8
            )
            # Match the benchmark coordinates u = theta / scales at the prior centre.
            np.testing.assert_allclose(
                actual_gradient * theta,
                expected_gradient * theta,
                rtol=2e-6,
                atol=2e-7,
            )


@pytest.mark.parametrize("whitening_backend", ["rust_callback", "rust_ffi"])
def test_runtime_whitening_preserves_padding_and_parameter_dependent_design(
    driver, whitening_backend
):
    native = pytest.importorskip("psrspin_core")
    if whitening_backend == "rust_ffi" and not hasattr(native, "ffi_registrations"):
        pytest.skip("requires the native ffi feature")
    jax, jnp = driver.jax, driver.jnp
    runtime = driver.prepare_runtime(
        driver.CASES["small"], whitening_backend=whitening_backend
    )
    _, _, point = driver.canonical._value_function(runtime)
    model = runtime.hybrid_model
    kf, proper = model.prepare(point)
    combined = jnp.concatenate([proper, model._flat_design_mat], axis=-1)
    rust_whiten = model._whiten
    mask = jnp.arange(kf.y.shape[1])[None, :] < np.asarray(kf.obs_dim_by_epoch)[:, None]
    base = 1e-6 * jnp.sin(jnp.arange(combined.size).reshape(combined.shape) + 0.2)
    base = base * mask[..., None]
    row_factor = jnp.linspace(-0.7, 0.8, kf.y.size).reshape(kf.y.shape)[..., None]

    def design(exponent):
        return base * jnp.exp(exponent * row_factor)

    def objective(exponent, whiten):
        z, whitened_design, logdet = whiten(kf, design(exponent))
        return 0.5 * (jnp.sum(z**2) + jnp.sum(whitened_design**2) + logdet)

    evaluate = jax.jit(jax.value_and_grad(objective), static_argnums=(1,))
    for exponent in (0.0, 0.4):
        actual = evaluate(exponent, rust_whiten)
        expected = evaluate(exponent, innovation_whiten)
        for a, e in zip(actual, expected, strict=True):
            np.testing.assert_allclose(a, e, rtol=2e-6, atol=2e-7)
        step = 1e-5
        finite = (
            objective(exponent + step, innovation_whiten)
            - objective(exponent - step, innovation_whiten)
        ) / (2 * step)
        np.testing.assert_allclose(actual[1], finite, rtol=2e-6, atol=2e-7)

    current_design = design(0.4)
    actual = jax.jit(lambda value: rust_whiten(kf, value))(current_design)
    expected = innovation_whiten(kf, current_design)
    for a, e in zip(actual, expected, strict=True):
        np.testing.assert_allclose(a, e, rtol=1e-10, atol=1e-10)
    np.testing.assert_array_equal(np.asarray(actual[0])[~np.asarray(mask)], 0.0)
    np.testing.assert_array_equal(np.asarray(actual[1])[~np.asarray(mask)], 0.0)

    def design_objective(current_design, whiten):
        return 0.5 * jnp.sum(whiten(kf, current_design)[1] ** 2)

    design_gradient = jax.jit(jax.grad(design_objective), static_argnums=(1,))
    actual_bar = design_gradient(current_design, rust_whiten)
    expected_bar = design_gradient(current_design, innovation_whiten)
    np.testing.assert_allclose(actual_bar, expected_bar, rtol=2e-6, atol=2e-7)
    np.testing.assert_array_equal(np.asarray(actual_bar)[~np.asarray(mask)], 0.0)


def test_full_likelihood_cli_and_sampler_accounting(tmp_path, monkeypatch, driver):
    native = pytest.importorskip("psrspin_core")
    if not hasattr(native, "ffi_registrations"):
        pytest.skip("requires the native ffi feature")
    script = Path(driver.__file__)
    output = tmp_path / "full.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(script),
            "--cases",
            "small",
            "--repeat",
            "3",
            "--warmup",
            "4",
            "--draws",
            "3",
            "--max-depth",
            "2",
            "--output",
            str(output),
        ],
    )
    driver.main()
    saved = output.read_bytes()
    report = json.loads(saved)
    assert report["schema_version"] == 2
    (result,) = report["results"]
    backends = {"jax", "rust_callback", "rust_ffi"}
    for field in (
        "configs",
        "preparation_s",
        "compile_s",
        "numpyro_initialization_s",
        "whitening_calls",
        "nuts",
    ):
        assert set(result[field]) == backends
    for backend in backends:
        assert result["configs"][backend]["backend"]["whitening"] == backend
        for field in ("preparation_s", "compile_s", "numpyro_initialization_s"):
            assert np.isfinite(result[field][backend])
            assert result[field][backend] > 0.0
    assert result["whitening_calls"]["jax"] == {"pure_callback": 0, "ffi_call": 0}
    assert result["whitening_calls"]["rust_callback"]["pure_callback"] > 0
    assert result["whitening_calls"]["rust_callback"]["ffi_call"] == 0
    assert result["whitening_calls"]["rust_ffi"]["ffi_call"] > 0
    assert result["whitening_calls"]["rust_ffi"]["pure_callback"] == 0
    assert not {"common_preparation_s", "rust_preparation_s", "config"} & result.keys()
    for relative in (
        "src/psrspin/statespace/filtering/_kalman_core.py",
        "src/psrspin/statespace/filtering/rust_whitening.py",
        "rust_core/src/observation.rs",
        "rust_core/src/native_whitening.rs",
        "rust_core/src/native_whitening/ffi.rs",
        "rust_core/src/ffi/handlers.cc",
    ):
        assert str(driver.whitening.ROOT / relative) in report["source_sha256"]
    assert len(result["sampled_parameters"]) == 9
    assert result["n_proper_columns"] == 4
    assert result["n_flat_columns"] == 3
    assert len(result["checks"]) == 4
    for backend in ("rust_callback", "rust_ffi"):
        assert sum(check["backend"] == backend for check in result["checks"]) == 2
    for check in result["checks"]:
        np.testing.assert_allclose(
            check["value"], check["jax_value"], rtol=1e-10, atol=1e-8
        )
        np.testing.assert_allclose(
            check["rust_gradient"], check["jax_gradient"], rtol=2e-6, atol=2e-7
        )
        np.testing.assert_allclose(
            check["rust_gradient"],
            check["finite_difference_gradient"],
            rtol=2e-4,
            atol=2e-4,
        )
    targets = {"value", "value_and_grad", "potential_and_grad"}
    assert set(result["timings"]) == {
        f"{backend}_{target}" for backend in backends for target in targets
    }
    for timing in result["timings"].values():
        assert len(timing["samples_ms"]) == 3
        assert np.isfinite(timing["samples_ms"]).all()
        assert np.all(np.asarray(timing["samples_ms"]) > 0.0)
    for backend in backends:
        chain = result["nuts"][backend]
        assert len(chain["transition"]["samples_ms"]) == 3
        assert len(chain["unconstrained_samples"]) == 3
        assert chain["total_leapfrog_steps"] == sum(chain["num_steps"])
        assert chain["wall_ms_per_leapfrog"] == pytest.approx(
            1e3 * chain["sampling_s"] / sum(chain["num_steps"])
        )
        assert chain["divergence_count"] == sum(chain["diverging"])
    with pytest.raises(SystemExit):
        driver.main()
    assert output.read_bytes() == saved
