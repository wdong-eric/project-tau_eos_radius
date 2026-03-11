from __future__ import annotations

import ast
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


_PRIOR_ALIASES = {
    "delta": {"delta", "diracdelta", "del", "fixed"},
    "uniform": {"uniform", "unif", "u"},
    "loguniform": {"loguniform", "logunif", "logu"},
}


def _split_prior_specs(
    prior_specs: dict[str, PriorSpec],
) -> tuple[tuple[str, ...], dict[str, float]]:
    """Split prior specs into sampled names (non-delta) and fixed values (delta)."""
    sampled = tuple(name for name, spec in prior_specs.items() if spec.kind != "delta")
    fixed = {
        name: float(spec.value)
        for name, spec in prior_specs.items()
        if spec.kind == "delta"
    }
    return sampled, fixed


def get_sampled_param_names(prior_specs: dict[str, PriorSpec]) -> tuple[str, ...]:
    """Return sampled parameter names (non-delta priors)."""
    sampled, _ = _split_prior_specs(prior_specs)
    return sampled


def get_fixed_param_values(prior_specs: dict[str, PriorSpec]) -> dict[str, float]:
    """Return fixed parameter values from delta priors."""
    _, fixed = _split_prior_specs(prior_specs)
    return fixed


def create_prior_specs(
    prior_dists: dict[str, tuple],
) -> dict[str, PriorSpec]:
    """Create backend-agnostic prior specs.

    Input distribution aliases:
    - delta: ["delta", "diracdelta", "del", "fixed"]
    - uniform: ["uniform", "unif", "u"]
    - loguniform: ["loguniform", "logunif", "logu"]
    """
    specs: dict[str, PriorSpec] = {}

    for name, tup in prior_dists.items():
        dist = str(tup[0]).lower()
        if dist in _PRIOR_ALIASES["delta"]:
            specs[name] = PriorSpec(kind="delta", value=float(tup[1]))
        elif dist in _PRIOR_ALIASES["uniform"]:
            specs[name] = PriorSpec(kind="uniform", low=float(tup[1]), high=float(tup[2]))
        elif dist in _PRIOR_ALIASES["loguniform"]:
            specs[name] = PriorSpec(kind="loguniform", low=float(tup[1]), high=float(tup[2]))
        else:
            raise ValueError(
                f"Unsupported distribution '{dist}' for parameter '{name}'. "
                f"Supported: delta/uniform/loguniform"
            )

    return specs


def parse_prior_section(
    config,
    *,
    section: str = "priors",
    name_map: dict[str, str] | None = None,
) -> dict[str, tuple]:
    """Parse `[priors]` into `create_prior_specs` input tuples."""
    if not config.has_section(section):
        return {}

    # Optional compact mode:
    # [priors]
    # spec = {"x": ("u", -1, 1), "y": ("fixed", 0.0)}
    if config.has_option(section, "spec"):
        literal = ast.literal_eval(config.get(section, "spec"))
        out = {
            (name_map.get(k.lower(), k) if name_map is not None else k): tuple(v)
            for k, v in dict(literal).items()
        }
        return out

    parsed: dict[str, tuple] = {}
    for raw_name, raw_value in config.items(section):
        if raw_name.lower() == "spec":
            continue
        name_key = raw_name.strip()
        if not name_key:
            continue
        name = (
            name_map.get(name_key.lower(), name_key)
            if name_map is not None
            else name_key
        )
        parts = [p.strip() for p in str(raw_value).split(",") if p.strip()]
        if not parts:
            continue
        kind = parts[0]
        vals = [ast.literal_eval(v) for v in parts[1:]]
        parsed[name] = (kind, *vals)

    return parsed


def make_log_prior_fn(
    prior_specs: dict[str, PriorSpec],
) -> Callable[[jnp.ndarray], jnp.ndarray]:
    """Build a JAX-friendly log-prior over a sampled parameter vector."""
    sampled_param_names = get_sampled_param_names(prior_specs)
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
            else:
                raise ValueError(f"Unknown prior kind: {kind}")

        return jnp.where(finite, lp, -jnp.inf)

    return log_prior


def sample_initial_position(
    prior_specs: dict[str, PriorSpec],
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Draw one initial position vector from prior supports."""
    sampled_param_names = get_sampled_param_names(prior_specs)
    if rng is None:
        rng = np.random.default_rng()

    x0 = []
    for name in sampled_param_names:
        spec = prior_specs[name]
        if spec.kind == "uniform":
            x0.append(rng.uniform(spec.low, spec.high))
        elif spec.kind == "loguniform":
            x0.append(np.exp(rng.uniform(np.log(spec.low), np.log(spec.high))))
        else:
            raise ValueError(f"Unknown prior kind: {spec.kind}")

    return np.asarray(x0, dtype=np.float64)


def make_numpyro_model_fn(
    *,
    prior_specs: dict[str, PriorSpec],
    loglike_fn: Callable[[dict[str, jnp.ndarray]], jnp.ndarray],
    transform_fn: Callable[[dict[str, jnp.ndarray]], dict[str, jnp.ndarray]] | None = None,
    weak_prior_regularizer_fn: Callable[
        [dict[str, jnp.ndarray], dict[str, jnp.ndarray]], jnp.ndarray
    ]
    | None = None,
) -> Callable[[], None]:
    """Build a NumPyro model with named sample sites from prior specs.

    Behavior:
    - One `numpyro.sample(name, dist)` per non-delta prior.
    - Delta priors are injected as fixed values.
    - Optionally applies `transform_fn` before likelihood evaluation.
    - Adds `numpyro.factor("loglike", ...)` for likelihood.
    - Emits deterministic `theta` in sampled-parameter order for downstream
      vector-style diagnostics compatibility.
    """
    sampled_param_names, fixed = _split_prior_specs(prior_specs)
    sampled_specs = {name: prior_specs[name] for name in sampled_param_names}

    def _model():
        import numpyro
        import numpyro.distributions as dist

        sampled: dict[str, jnp.ndarray] = {}
        for name in sampled_param_names:
            spec = sampled_specs[name]
            if spec.kind == "uniform":
                sampled[name] = numpyro.sample(
                    name,
                    dist.Uniform(
                        jnp.asarray(spec.low, dtype=jnp.float64),
                        jnp.asarray(spec.high, dtype=jnp.float64),
                    ),
                )
            elif spec.kind == "loguniform":
                sampled[name] = numpyro.sample(
                    name,
                    dist.LogUniform(
                        jnp.asarray(spec.low, dtype=jnp.float64),
                        jnp.asarray(spec.high, dtype=jnp.float64),
                    ),
                )
            else:
                raise ValueError(
                    f"Unsupported sampled prior kind '{spec.kind}' for '{name}'. "
                    "Expected uniform or loguniform."
                )

        latent = {k: jnp.asarray(v, dtype=jnp.float64) for k, v in fixed.items()}
        latent.update(sampled)
        params = latent if transform_fn is None else transform_fn(latent)

        if sampled_param_names:
            theta = jnp.stack(
                [jnp.asarray(sampled[name], dtype=jnp.float64) for name in sampled_param_names]
            )
        else:
            theta = jnp.zeros((0,), dtype=jnp.float64)
        numpyro.deterministic("theta", theta)

        if weak_prior_regularizer_fn is not None:
            pr = jnp.asarray(weak_prior_regularizer_fn(sampled, params), dtype=jnp.float64)
            numpyro.factor("prior_reg", pr)
        ll = jnp.asarray(loglike_fn(params), dtype=jnp.float64)
        numpyro.factor("loglike", ll)

    return _model
