from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Literal

import jax
import jax.numpy as jnp


@dataclass(frozen=True)
class NUTSResult:
    samples: jnp.ndarray
    logdensity: jnp.ndarray
    acceptance_rate: jnp.ndarray
    backend: str = "blackjax"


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

    numpyro.enable_x64()
    init_pos = jnp.asarray(initial_position, dtype=jnp.float64)
    rng = jax.random.PRNGKey(seed)

    kernel = NUTS(potential_fn=lambda theta: -logdensity_fn(theta))
    mcmc = MCMC(
        kernel,
        num_warmup=num_warmup,
        num_samples=num_samples,
        num_chains=num_chains,
        progress_bar=True,
    )
    mcmc.run(rng, init_params=init_pos)

    samples = mcmc.get_samples(group_by_chain=False)
    if isinstance(samples, dict):
        # Defensive handling for future API shape changes.
        samples = samples.get("theta", next(iter(samples.values())))
    samples = jnp.asarray(samples, dtype=jnp.float64)
    logdensity = jax.vmap(logdensity_fn)(samples)

    return NUTSResult(
        samples=samples,
        logdensity=logdensity,
        acceptance_rate=jnp.full((samples.shape[0],), jnp.nan, dtype=jnp.float64),
        backend="numpyro",
    )


def run_nuts(
    logdensity_fn: Callable[[jnp.ndarray], jnp.ndarray],
    initial_position,
    *,
    backend: Literal["blackjax", "numpyro"] = "blackjax",
    num_warmup: int = 1000,
    num_samples: int = 1000,
    num_chains: int = 1,
    seed: int = 0,
) -> NUTSResult:
    """Unified NUTS entrypoint with pluggable backend."""
    if backend == "blackjax":
        return run_blackjax_nuts(
            logdensity_fn=logdensity_fn,
            initial_position=initial_position,
            num_warmup=num_warmup,
            num_samples=num_samples,
            seed=seed,
        )
    if backend == "numpyro":
        return run_numpyro_nuts(
            logdensity_fn=logdensity_fn,
            initial_position=initial_position,
            num_warmup=num_warmup,
            num_samples=num_samples,
            num_chains=num_chains,
            seed=seed,
        )
    raise ValueError(
        f"Unsupported NUTS backend '{backend}' (expected blackjax|numpyro)"
    )
