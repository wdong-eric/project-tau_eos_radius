"""Experimental Pathfinder starting points for the existing NumPyro NUTS runner."""

from collections.abc import Callable
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
from numpyro.infer.util import initialize_model


class PathfinderInitialization(NamedTuple):
    """Unconstrained NUTS starts and diagnostics from one path per chain."""

    init_params: dict[str, jax.Array]
    elbo_by_chain: tuple[float, ...]
    potential_energy_by_chain: tuple[float, ...]


def pathfinder_initial_params(
    model: Callable[[], None],
    *,
    rng_key: jax.Array,
    num_chains: int,
    maxiter: int = 30,
    num_elbo_draws: int = 16,
) -> PathfinderInitialization:
    """Draw one start per independent Pathfinder path without changing the target.

    ``model`` is the same zero-argument registry model passed to NUTS. NumPyro
    owns its priors, conditional supports, and transform Jacobians; Pathfinder
    sees exactly ``-potential_fn``. The caller must use a separate NUTS random
    key and retain warmup. This does not initialize the NUTS mass matrix.

    Each path starts from NumPyro's default unconstrained initialization. A
    failed approximation or nonfinite candidate raises rather than silently
    changing initialization methods. Single-chain results have no chain axis;
    multi-chain leaves have a leading chain axis, as required by ``MCMC.run``.
    Returned draws are starting points, not posterior inference results.
    """
    if num_chains < 1 or maxiter < 1 or num_elbo_draws < 1:
        raise ValueError("num_chains, maxiter, and num_elbo_draws must be positive")

    try:
        from blackjax.vi import pathfinder
    except ImportError as exc:
        raise ImportError(
            "Install the pathfinder extra: uv sync --extra pathfinder"
        ) from exc

    numpyro.enable_x64()
    start_key, fit_key, draw_key = jax.random.split(rng_key, 3)
    info = initialize_model(jax.random.split(start_key, num_chains), model)

    @jax.jit
    def fit(key, position):
        state, _ = pathfinder.approximate(
            key,
            lambda z: -info.potential_fn(z),
            position,
            num_samples=num_elbo_draws,
            maxiter=maxiter,
        )
        return state

    value_and_grad = jax.jit(jax.value_and_grad(info.potential_fn))
    starts = []
    elbos = []
    energies = []
    fit_keys = jax.random.split(fit_key, num_chains)
    draw_keys = jax.random.split(draw_key, num_chains)
    # Sequential paths avoid multiplying the likelihood's memory by chain count.
    for chain in range(num_chains):
        position = jax.tree.map(lambda x: x[chain], info.param_info.z)
        state = fit(fit_keys[chain], position)
        if not np.isfinite(float(state.elbo)):
            raise RuntimeError(
                f"Pathfinder chain {chain}: no finite ELBO approximation"
            )
        candidate, _ = pathfinder.sample(draw_keys[chain], state)
        energy, gradient = value_and_grad(candidate)
        checked = (candidate, energy, gradient)
        if not all(np.isfinite(np.asarray(x)).all() for x in jax.tree.leaves(checked)):
            raise RuntimeError(
                f"Pathfinder chain {chain}: nonfinite start, energy, or gradient"
            )
        starts.append(candidate)
        elbos.append(float(state.elbo))
        energies.append(float(energy))

    init_params = (
        starts[0]
        if num_chains == 1
        else jax.tree.map(lambda *xs: jnp.stack(xs), *starts)
    )
    return PathfinderInitialization(init_params, tuple(elbos), tuple(energies))
