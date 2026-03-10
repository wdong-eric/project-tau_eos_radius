from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Literal, Mapping, Any

import jax
import jax.numpy as jnp


@dataclass(frozen=True)
class NUTSResult:
    samples: Any
    logdensity: jnp.ndarray
    acceptance_rate: jnp.ndarray
    backend: str = "blackjax"


def _evaluate_logdensity_in_chunks(
    logdensity_fn: Callable[[jnp.ndarray], jnp.ndarray],
    samples: jnp.ndarray,
    *,
    chunk_size: int = 64,
) -> jnp.ndarray:
    """Evaluate logdensity with bounded peak memory when bulk vmaps are too expensive."""
    arr = jnp.asarray(samples, dtype=jnp.float64)
    if arr.ndim not in (2, 3):
        raise ValueError(f"Unexpected sample shape {arr.shape}; expected 2D or 3D array")

    if arr.ndim == 3:
        n_chain, n_draw, n_dim = arr.shape
        flat = arr.reshape((n_chain * n_draw, n_dim))
    else:
        n_chain, n_draw = 1, arr.shape[0]
        flat = arr

    n_total = int(flat.shape[0])
    parts: list[jnp.ndarray] = []
    for i in range(0, n_total, int(chunk_size)):
        parts.append(jax.vmap(logdensity_fn)(flat[i : i + int(chunk_size)]))
    out = jnp.concatenate(parts, axis=0) if parts else jnp.empty((0,), dtype=jnp.float64)

    if arr.ndim == 3:
        return out.reshape((n_chain, n_draw))
    return out


def inference_loop_blackjax(rng_key, kernel, initial_state, num_samples):
    @jax.jit
    def one_step(carry, key):
        state, info = kernel(key, carry)
        info = {
            "logdensity": state.logdensity,
            "acceptance_rate": getattr(info, "acceptance_rate", jnp.nan),
        }
        return state, (state.position, info)

    keys = jax.random.split(rng_key, num_samples)
    _, (positions, infos) = jax.lax.scan(one_step, initial_state, keys)
    return positions, infos


def run_blackjax_nuts(
    logdensity_fn: Callable[[jnp.ndarray], jnp.ndarray],
    initial_position,
    *,
    num_warmup: int = 1000,
    num_samples: int = 1000,
    seed: int = 0,
) -> NUTSResult:
    """Run NUTS with BlackJAX.

    Requirements:
    - ``blackjax`` installed
    - ``logdensity_fn`` differentiable by JAX

    This helper intentionally keeps a compact API and returns stacked samples.
    See https://blackjax-devs.github.io/blackjax/examples/quickstart.html for usage examples.
    """
    try:
        import blackjax
    except Exception as exc:
        raise ImportError(
            "blackjax is required for run_blackjax_nuts. Install it with: pip install blackjax"
        ) from exc

    rng = jax.random.PRNGKey(seed)
    init_pos = jnp.asarray(initial_position)

    warmup = blackjax.window_adaptation(blackjax.nuts, logdensity_fn)
    rng, warmup_key, sample_key = jax.random.split(rng, 3)
    (state, params), _ = warmup.run(warmup_key, init_pos, num_steps=num_warmup)

    kernel = blackjax.nuts(logdensity_fn, **params).step

    positions, infos = inference_loop_blackjax(sample_key, kernel, state, num_samples)

    return NUTSResult(
        samples=positions,
        logdensity=infos["logdensity"],
        acceptance_rate=infos["acceptance_rate"],
        backend="blackjax",
    )


def run_numpyro_nuts(
    logdensity_fn: Callable[[jnp.ndarray], jnp.ndarray],
    initial_position,
    *,
    num_warmup: int = 1000,
    num_samples: int = 1000,
    num_chains: int = 1,
    chain_method: Literal["parallel", "sequential", "vectorized"] = "parallel",
    group_by_chain: bool = True,
    seed: int = 0,
) -> NUTSResult:
    """Run NUTS via NumPyro using a potential function.

    The potential is ``-logdensity_fn(theta)``, where ``theta`` is an unconstrained
    parameter vector.
    """
    try:
        import numpyro
        from numpyro.infer import MCMC, NUTS
    except Exception as exc:
        raise ImportError(
            "numpyro is required for run_numpyro_nuts. Install it with: pip install numpyro"
        ) from exc

    if num_chains <= 0:
        raise ValueError("num_chains must be positive")
    if num_warmup < 0:
        raise ValueError("num_warmup must be non-negative")
    if num_samples <= 0:
        raise ValueError("num_samples must be positive")

    numpyro.enable_x64()
    numpyro.set_host_device_count(int(num_chains))
    init_pos = jnp.asarray(initial_position, dtype=jnp.float64)
    if init_pos.ndim == 1 and num_chains > 1:
        init_pos = jnp.tile(init_pos[None, :], (num_chains, 1))
    elif init_pos.ndim == 2 and init_pos.shape[0] != num_chains:
        raise ValueError(
            f"init_position has shape {init_pos.shape}; expected first dimension "
            f"to match num_chains={num_chains}"
        )
    rng = jax.random.PRNGKey(seed)

    kernel = NUTS(potential_fn=lambda theta: -logdensity_fn(theta))
    mcmc = MCMC(
        kernel,
        num_warmup=num_warmup,
        num_samples=num_samples,
        num_chains=num_chains,
        chain_method=chain_method,
        progress_bar=True,
    )
    # Request diagnostics directly from NumPyro to avoid expensive post-hoc
    # re-evaluation of logdensity over all samples (can OOM on large jobs).
    mcmc.run(
        rng,
        init_params=init_pos,
        extra_fields=("potential_energy", "accept_prob"),
    )
    mcmc.print_summary()

    samples = mcmc.get_samples(group_by_chain=group_by_chain)
    if isinstance(samples, dict):
        # Defensive handling for future API shape changes.
        samples = samples.get("theta", next(iter(samples.values())))
    samples = jnp.asarray(samples, dtype=jnp.float64)

    extra = mcmc.get_extra_fields(group_by_chain=group_by_chain)
    potential_energy = extra.get("potential_energy", None)
    if potential_energy is None:
        # Compatibility fallback for older NumPyro behavior.
        logdensity = _evaluate_logdensity_in_chunks(logdensity_fn, samples)
    else:
        logdensity = -jnp.asarray(potential_energy, dtype=jnp.float64)

    accept_prob = extra.get("accept_prob", None)
    if accept_prob is None:
        acceptance_rate = jnp.full_like(logdensity, jnp.nan, dtype=jnp.float64)
    else:
        acceptance_rate = jnp.asarray(accept_prob, dtype=jnp.float64)

    return NUTSResult(
        samples=samples,
        logdensity=logdensity,
        acceptance_rate=acceptance_rate,
        backend="numpyro",
    )


def run_nuts(
    *,
    logdensity_fn: Callable[[jnp.ndarray], jnp.ndarray] | None = None,
    initial_position=None,
    backend: Literal["blackjax", "numpyro", "numpyro_model"] = "blackjax",
    num_warmup: int = 1000,
    num_samples: int = 1000,
    num_chains: int = 1,
    chain_method: Literal["parallel", "sequential", "vectorized"] = "parallel",
    group_by_chain: bool = True,
    seed: int = 0,
    model_fn: Callable[..., Any] | None = None,
    model_args: tuple[Any, ...] = (),
    model_kwargs: Mapping[str, Any] | None = None,
    init_values: Mapping[str, Any] | None = None,
    progress_bar: bool = True,
) -> NUTSResult:
    """Unified NUTS entrypoint with pluggable backend.

    For backend='numpyro', ``chain_method`` and ``group_by_chain`` control
    multi-chain execution and output shape.
    """
    if backend == "blackjax":
        if logdensity_fn is None:
            raise ValueError("logdensity_fn is required for backend='blackjax'")
        return run_blackjax_nuts(
            logdensity_fn=logdensity_fn,
            initial_position=initial_position,
            num_warmup=num_warmup,
            num_samples=num_samples,
            seed=seed,
        )
    if backend == "numpyro":
        if logdensity_fn is None:
            raise ValueError("logdensity_fn is required for backend='numpyro'")
        return run_numpyro_nuts(
            logdensity_fn=logdensity_fn,
            initial_position=initial_position,
            num_warmup=num_warmup,
            num_samples=num_samples,
            num_chains=num_chains,
            chain_method=chain_method,
            group_by_chain=group_by_chain,
            seed=seed,
        )
    if backend == "numpyro_model":
        if model_fn is None:
            raise ValueError("model_fn is required for backend='numpyro_model'")
        return run_numpyro_model_nuts(
            model_fn=model_fn,
            model_args=model_args,
            model_kwargs=model_kwargs,
            init_values=init_values,
            num_warmup=num_warmup,
            num_samples=num_samples,
            num_chains=num_chains,
            seed=seed,
            progress_bar=progress_bar,
        )
    raise ValueError(
        f"Unsupported NUTS backend '{backend}' (expected blackjax|numpyro|numpyro_model)"
    )


def run_numpyro_model_nuts(
    model_fn: Callable[..., Any],
    *,
    model_args: tuple[Any, ...] = (),
    model_kwargs: Mapping[str, Any] | None = None,
    init_values: Mapping[str, Any] | None = None,
    num_warmup: int = 1000,
    num_samples: int = 1000,
    num_chains: int = 1,
    seed: int = 0,
    progress_bar: bool = True,
) -> NUTSResult:
    """Run NUTS with a declarative NumPyro model.

    Notes:
    - ``model_fn`` should define priors via ``numpyro.sample`` and inject custom
      likelihood terms via ``numpyro.factor`` when needed.
    - ``init_values`` should be provided in sampled-space variable names.
    """
    try:
        import numpyro
        from numpyro.infer import MCMC, NUTS
        from numpyro.infer.initialization import init_to_value
    except Exception as exc:
        raise ImportError(
            "numpyro is required for run_numpyro_model_nuts. Install it with: pip install numpyro"
        ) from exc

    numpyro.enable_x64()
    if model_kwargs is None:
        model_kwargs = {}

    kernel_kwargs = {}
    if init_values is not None:
        # Keep init values in JAX float64 where possible for consistency with
        # KF log-likelihood numerics.
        init_vals = {k: jnp.asarray(v, dtype=jnp.float64) for k, v in init_values.items()}
        kernel_kwargs["init_strategy"] = init_to_value(values=init_vals)

    kernel = NUTS(model_fn, **kernel_kwargs)
    mcmc = MCMC(
        kernel,
        num_warmup=num_warmup,
        num_samples=num_samples,
        num_chains=num_chains,
        progress_bar=progress_bar,
    )
    rng = jax.random.PRNGKey(seed)
    mcmc.run(
        rng,
        *model_args,
        extra_fields=("potential_energy", "accept_prob"),
        **model_kwargs,
    )
    mcmc.print_summary()

    samples = mcmc.get_samples(group_by_chain=False)
    samples = {k: jnp.asarray(v, dtype=jnp.float64) for k, v in samples.items()}

    extra = mcmc.get_extra_fields(group_by_chain=False)
    n_draw = next(iter(samples.values())).shape[0] if samples else num_samples
    accept_prob = extra.get("accept_prob", None)
    if accept_prob is None:
        acceptance_rate = jnp.full((n_draw,), jnp.nan, dtype=jnp.float64)
    else:
        acceptance_rate = jnp.asarray(accept_prob, dtype=jnp.float64).reshape(-1)

    potential_energy = extra.get("potential_energy", None)
    if potential_energy is None:
        logdensity = jnp.full((n_draw,), jnp.nan, dtype=jnp.float64)
    else:
        logdensity = -jnp.asarray(potential_energy, dtype=jnp.float64).reshape(-1)

    return NUTSResult(
        samples=samples,
        logdensity=logdensity,
        acceptance_rate=acceptance_rate,
        backend="numpyro_model",
    )
