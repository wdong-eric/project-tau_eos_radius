from __future__ import annotations

import ast
from dataclasses import dataclass
from typing import Callable
import configparser

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
from jax.scipy.special import logit

jax.config.update("jax_enable_x64", True)


@dataclass(frozen=True)
class PriorSpec:
    """Normalized prior description for a single parameter."""

    kind: str
    low: float | None = None
    high: float | None = None
    value: float | None = None


_PRIOR_ALIASES = {
    "delta": {"delta", "diracdelta", "d", "fixed"},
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


def get_fixed_param_items(prior_specs: dict[str, PriorSpec]) -> dict[str, float]:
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
            specs[name] = PriorSpec(
                kind="uniform", low=float(tup[1]), high=float(tup[2])
            )
        elif dist in _PRIOR_ALIASES["loguniform"]:
            specs[name] = PriorSpec(
                kind="loguniform", low=float(tup[1]), high=float(tup[2])
            )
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
        return {
            (name_map.get(k.lower(), k) if name_map is not None else k): tuple(v)
            for k, v in dict(literal).items()
        }

    parsed: dict[str, tuple] = {}
    for raw_name, raw_value in config.items(section):
        if raw_name.lower() == "spec":
            continue
        key = raw_name.strip()
        if not key:
            continue
        name = name_map.get(key.lower(), key) if name_map is not None else key
        parts = [part.strip() for part in str(raw_value).split(",") if part.strip()]
        if not parts:
            continue
        parsed[name] = (parts[0], *(ast.literal_eval(v) for v in parts[1:]))
    return parsed


def load_prior_dict_from_config(
    cfg: configparser.ConfigParser,
    *,
    default_prior_dict: dict[str, tuple] | None = None,
    section: str = "priors",
    name_map: dict[str, str] | None = None,
) -> dict[str, tuple]:
    """Load priors from config section; fall back to provided defaults."""
    parsed = parse_prior_section(cfg, section=section, name_map=name_map)
    if parsed:
        return parsed
    return {} if default_prior_dict is None else dict(default_prior_dict)


def persist_priors_to_config(
    cfg: configparser.ConfigParser,
    prior_dict: dict[str, tuple],
    *,
    section: str = "priors",
) -> None:
    """Persist effective priors into config, replacing old section contents."""
    if cfg.has_section(section):
        cfg.remove_section(section)
    cfg.add_section(section)
    for name, spec in prior_dict.items():
        cfg.set(section, name, ", ".join(str(v) for v in spec))


def sample_initial_values(
    prior_specs: dict[str, PriorSpec],
    rng: np.random.Generator | None = None,
) -> dict[str, np.float64]:
    """Draw one initial sampled-parameter dictionary from prior supports."""
    sampled_param_names = get_sampled_param_names(prior_specs)
    if rng is None:
        rng = np.random.default_rng()

    out: dict[str, np.float64] = {}
    for name in sampled_param_names:
        spec = prior_specs[name]
        if spec.kind == "uniform":
            out[name] = np.float64(rng.uniform(spec.low, spec.high))
        elif spec.kind == "loguniform":
            out[name] = np.float64(
                np.exp(rng.uniform(np.log(spec.low), np.log(spec.high)))
            )
        else:
            raise ValueError(f"Unknown prior kind: {spec.kind}")
    return out


def _sample_latent_parameters(
    sampled_param_names: tuple[str, ...],
    sampled_specs: dict[str, PriorSpec],
) -> dict[str, jnp.ndarray]:
    """Sample non-delta parameters from declared prior specs."""
    import numpyro
    import numpyro.distributions as dist

    sampled: dict[str, jnp.ndarray] = {}
    for name in sampled_param_names:
        spec = sampled_specs[name]
        if spec.kind in _PRIOR_ALIASES["uniform"]:
            sampled[name] = numpyro.sample(
                name,
                dist.Uniform(
                    jnp.asarray(spec.low, dtype=jnp.float64),
                    jnp.asarray(spec.high, dtype=jnp.float64),
                ),
            )
        elif spec.kind in _PRIOR_ALIASES["loguniform"]:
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
    return sampled


def build_two_component_dm_transform_fn(
    *,
    omgc0_scale: float,
    omgc_dot_scale: float,
):
    """Create latent->physical transform for two-component+DM model."""
    required_keys = (
        "delta_omgc_0",
        "delta_omgc_dot",
        "tau",
        "x_s",
        "Qtot",
        "fqs",
        "Qdm",
        "EFAC",
        "EQUAD",
        "jitter",
        "lag",
    )

    omgc0_scale = jnp.asarray(omgc0_scale, dtype=jnp.float64)
    omgc_dot_scale = jnp.asarray(omgc_dot_scale, dtype=jnp.float64)

    def _transform_fn(latent: dict[str, jnp.ndarray]) -> dict[str, jnp.ndarray]:
        p = {k: jnp.asarray(v, dtype=jnp.float64) for k, v in dict(latent).items()}
        # Handle log10 aliases:
        for key in list(p.keys()):
            if "log10" in key:
                key_without_log10 = key.replace("log10", "")
                p[key_without_log10] = jnp.power(10.0, p.pop(key))

        if "z_delta_omgc0" in p:
            p["delta_omgc_0"] = omgc0_scale * p.pop("z_delta_omgc0")
        elif "delta_omgc_0" in p:
            p["delta_omgc_0"] = jnp.asarray(p["delta_omgc_0"], dtype=jnp.float64)
        else:
            raise ValueError(
                "Missing omgc_0 parameter. Provide either z_delta_omgc0 or delta_omgc_0 in priors."
            )

        if "z_delta_omgc_dot" in p:
            p["delta_omgc_dot"] = omgc_dot_scale * p.pop("z_delta_omgc_dot")
        elif "delta_omgc_dot" in p:
            p["delta_omgc_dot"] = jnp.asarray(p["delta_omgc_dot"], dtype=jnp.float64)
        else:
            raise ValueError(
                "Missing omgc_dot parameter. Provide either z_delta_omgc_dot or delta_omgc_dot in priors."
            )
        # alternate alias for ratio/xs:
        ratio_keys = [k for k in ("ratio", "x_s") if k in p]
        if len(ratio_keys) > 1:
            raise ValueError(
                "Provide only one of ratio/log10ratio/x_s/log10x_s in priors."
            )
        if "ratio" in p:
            ratio = p.pop("ratio")
            p["x_s"] = 1.0 / (ratio + 1.0)

        # alternate alias for fqs:
        fqs_keys = [k for k in ("fqs", "eta") if k in p]
        if len(fqs_keys) > 1:
            raise ValueError(
                "Provide only one of fqs/log10fqs/eta/log10eta in priors. eta = logit(fqs) - logit(x_s), it lives in an unconstrained space and can be more convenient to sample without caring about bounds due to x_s dependency, if d = fqs - x_s is sampled. Cautious with prior mismatch."
            )
        if "eta" in p:
            eta = p.pop("eta")
            x_s = p.get("x_s")
            fqs = jax.nn.sigmoid(eta + logit(x_s))
            p["fqs"] = fqs

        missing = [k for k in required_keys if k not in p]
        if missing:
            raise ValueError(
                "Missing required physical parameters after transform: "
                + ", ".join(missing)
                + ". Declare them in [priors] (sampled or fixed/delta)."
            )
        return p

    return _transform_fn


def make_numpyro_model_fn(
    *,
    prior_specs: dict[str, PriorSpec],
    loglike_fn: Callable[[dict[str, jnp.ndarray]], jnp.ndarray],
    transform_fn: Callable[[dict[str, jnp.ndarray]], dict[str, jnp.ndarray]],
    weak_prior_regularizer_fn: Callable[
        [dict[str, jnp.ndarray], dict[str, jnp.ndarray]], jnp.ndarray
    ]
    | None = None,
) -> Callable[[], None]:
    """Build a NumPyro model with canonical named sites from prior specs."""
    sampled_param_names, fixed = _split_prior_specs(prior_specs)
    sampled_specs = {name: prior_specs[name] for name in sampled_param_names}
    fixed_params = {
        name: jnp.asarray(value, dtype=jnp.float64) for name, value in fixed.items()
    }

    def _model():

        sampled = _sample_latent_parameters(sampled_param_names, sampled_specs)
        theta = fixed_params.copy()
        theta.update(transform_fn({**sampled, **fixed_params}))

        if weak_prior_regularizer_fn is not None:
            numpyro.factor(
                "prior_reg",
                jnp.asarray(
                    weak_prior_regularizer_fn(sampled, theta), dtype=jnp.float64
                ),
            )
        numpyro.factor("loglike", jnp.asarray(loglike_fn(theta), dtype=jnp.float64))

    return _model
