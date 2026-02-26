from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)


@dataclass(frozen=True)
class PriorSpec:
    """Normalized prior description for a single parameter."""

    kind: str
    low: float | None = None
    high: float | None = None
    value: float | None = None


def create_prior_specs(
    prior_dists: dict[str, tuple], fixed_params: dict[str, float] | None = None
) -> dict[str, PriorSpec]:
    """Create backend-agnostic prior specs.

    Input distribution aliases:
    - delta: ["delta", "diracdelta", "del"]
    - uniform: ["uniform", "unif", "u"]
    - loguniform: ["loguniform", "logunif", "logu"]
    """
    allowed = {
        "delta": {"delta", "diracdelta", "del"},
        "uniform": {"uniform", "unif", "u"},
        "loguniform": {"loguniform", "logunif", "logu"},
    }

    specs: dict[str, PriorSpec] = {}

    if fixed_params is not None:
        for name, value in fixed_params.items():
            specs[name] = PriorSpec(kind="delta", value=float(value))

    for name, tup in prior_dists.items():
        dist = str(tup[0]).lower()
        if dist in allowed["delta"]:
            specs[name] = PriorSpec(kind="delta", value=float(tup[1]))
        elif dist in allowed["uniform"]:
            specs[name] = PriorSpec(kind="uniform", low=float(tup[1]), high=float(tup[2]))
        elif dist in allowed["loguniform"]:
            specs[name] = PriorSpec(kind="loguniform", low=float(tup[1]), high=float(tup[2]))
        else:
            raise ValueError(
                f"Unsupported distribution '{dist}' for parameter '{name}'. "
                f"Supported: delta/uniform/loguniform"
            )

    return specs


def make_log_prior_fn(
    prior_specs: dict[str, PriorSpec],
    sampled_param_names: tuple[str, ...],
) -> Callable[[jnp.ndarray], jnp.ndarray]:
    """Build a JAX-friendly log-prior over a sampled parameter vector."""
    sampled_specs = [prior_specs[name] for name in sampled_param_names]

    kinds = [s.kind for s in sampled_specs]
    lows = jnp.asarray(
        [(-jnp.inf if s.low is None else s.low) for s in sampled_specs], dtype=jnp.float64
    )
    highs = jnp.asarray(
        [(jnp.inf if s.high is None else s.high) for s in sampled_specs], dtype=jnp.float64
    )

    def log_prior(theta: jnp.ndarray) -> jnp.ndarray:
        x = jnp.asarray(theta, dtype=jnp.float64)
        if x.shape[-1] != len(sampled_param_names):
            raise ValueError(
                f"Expected theta with last dimension {len(sampled_param_names)}, got {x.shape}"
            )

        lp = jnp.array(0.0, dtype=jnp.float64)
        finite = jnp.array(True)

        for i, kind in enumerate(kinds):
            xi = x[i]
            lo = lows[i]
            hi = highs[i]

            if kind == "uniform":
                inside = (xi >= lo) & (xi <= hi)
                finite = finite & inside
                lp = lp - jnp.log(hi - lo)
            elif kind == "loguniform":
                inside = (xi >= lo) & (xi <= hi) & (xi > 0)
                finite = finite & inside
                lp = lp - jnp.log(xi) - jnp.log(jnp.log(hi / lo))
            elif kind == "delta":
                # Delta parameters should generally not be sampled.
                finite = finite & jnp.isfinite(xi)
            else:
                raise ValueError(f"Unknown prior kind: {kind}")

        return jnp.where(finite, lp, -jnp.inf)

    return log_prior


def sample_initial_position(
    prior_specs: dict[str, PriorSpec],
    sampled_param_names: tuple[str, ...],
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Draw one initial position vector from prior supports."""
    if rng is None:
        rng = np.random.default_rng()

    x0 = []
    for name in sampled_param_names:
        spec = prior_specs[name]
        if spec.kind == "uniform":
            x0.append(rng.uniform(spec.low, spec.high))
        elif spec.kind == "loguniform":
            x0.append(np.exp(rng.uniform(np.log(spec.low), np.log(spec.high))))
        elif spec.kind == "delta":
            x0.append(spec.value)
        else:
            raise ValueError(f"Unknown prior kind: {spec.kind}")

    return np.asarray(x0, dtype=np.float64)
