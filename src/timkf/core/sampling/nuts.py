from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import jax
import jax.numpy as jnp


@dataclass(frozen=True)
class NUTSResult:
    samples: jnp.ndarray
    logdensity: jnp.ndarray
    acceptance_rate: jnp.ndarray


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

    def one_step(carry, key):
        state, info = kernel(key, carry)
        info = {
            "logdensity": state.logdensity,
            "acceptance_rate": getattr(info, "acceptance_rate", jnp.nan),
        }
        return state, (state.position, info)

    keys = jax.random.split(sample_key, num_samples)
    _, (positions, infos) = jax.lax.scan(one_step, state, keys)

    return NUTSResult(
        samples=positions,
        logdensity=infos["logdensity"],
        acceptance_rate=infos["acceptance_rate"],
    )
