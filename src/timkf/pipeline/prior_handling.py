from __future__ import annotations

import configparser
import ast
from dataclasses import dataclass
from typing import Callable, Literal

import jax
import jax.numpy as jnp
import numpy as np
import numpyro

from ..constants import Z_OMGC0, Z_OMGC_DOT
from ..models.two_component.param_maps import ParamSet2C
from .toa_proproc.toa_preprocessing import normalize_system_tag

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
_WIDEBAND_BASE_PRIOR_NAME_MAP = {
    "EFAC".lower(): "EFAC",
    "EQUAD".lower(): "EQUAD",
    "log10EQUAD".lower(): "log10EQUAD",
    "DMEFAC".lower(): "DMEFAC",
    "DMEQUAD".lower(): "DMEQUAD",
    "log10DMEQUAD".lower(): "log10DMEQUAD",
}

_BASE_PRIOR_NAME_MAP = {
    **_WIDEBAND_BASE_PRIOR_NAME_MAP,
    "Qc".lower(): "Qc",
    "Qs".lower(): "Qs",
    "Q_xitot".lower(): "Q_xitot",
    "Qxitot".lower(): "Q_xitot",
    "p_xic".lower(): "p_xic",
    "pxic".lower(): "p_xic",
    "Qdm".lower(): "Qdm",
    "Qtot".lower(): "Qtot",
    "jitter".lower(): "jitter",
    "log10jitter": "log10jitter",
    "log10qdm": "log10Qdm",
    "log10qc": "log10Qc",
    "log10qs": "log10Qs",
    "log10q_xitot": "log10Q_xitot",
    "log10qxitot": "log10Q_xitot",
    "log10qtot": "log10Qtot",
}
_SYSTEM_PRIOR_PREFIXES = {
    "efac_": "EFAC_",
    "equad_": "EQUAD_",
    "log10equad_": "log10EQUAD_",
    "dmefac_": "DMEFAC_",
    "dmequad_": "DMEQUAD_",
    "log10dmequad_": "log10DMEQUAD_",
    "jitter_": "jitter_",
    "log10jitter_": "log10jitter_",
}


def canonicalize_prior_name(name: str) -> str:
    """Canonicalize config prior keys after ConfigParser lowercases them."""
    raw = str(name).strip()
    key = raw.lower()
    if key in _BASE_PRIOR_NAME_MAP:
        return _BASE_PRIOR_NAME_MAP[key]
    for prefix, canonical_prefix in _SYSTEM_PRIOR_PREFIXES.items():
        if key.startswith(prefix):
            # Per-system prior names arrive lowercased from ConfigParser, so rebuild
            # the canonical mixed-case parameter name before anything downstream uses it.
            suffix = normalize_system_tag(key[len(prefix) :])
            return f"{canonical_prefix}{suffix}"
    return raw


def _canonicalize_config_name(
    key: str, name_map: dict[str, str] | Callable[[str], str] | None
) -> str:
    if name_map is None:
        return key
    if callable(name_map):
        return name_map(key)
    return name_map.get(key.lower(), key)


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
    name_map: dict[str, str] | Callable[[str], str] | None = None,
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
            _canonicalize_config_name(k, name_map): tuple(v)
            for k, v in dict(literal).items()
        }

    parsed: dict[str, tuple] = {}
    for raw_name, raw_value in config.items(section):
        if raw_name.lower() == "spec":
            continue
        key = raw_name.strip()
        if not key:
            continue
        name = _canonicalize_config_name(key, name_map)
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
    name_map: dict[str, str] | Callable[[str], str] | None = None,
) -> dict[str, tuple]:
    """Load priors from config section; fall back to provided defaults."""
    parsed = parse_prior_section(cfg, section=section, name_map=name_map)
    if parsed:
        return parsed
    return {} if default_prior_dict is None else dict(default_prior_dict)


def expand_noise_priors_by_system(
    prior_dict: dict[str, tuple],
    data_mode: str = "nb",
    *,
    system_tags_unique: tuple[str, ...],
) -> dict[str, tuple]:
    """Expand shared noise priors across discovered systems for a given data mode."""
    out = dict(prior_dict)
    if data_mode == "nb":
        shared_to_per_system = {
            "EFAC": "EFAC",
            "EQUAD": "EQUAD",
            "log10EQUAD": "log10EQUAD",
            "jitter": "jitter",
            "log10jitter": "log10jitter",
        }
    elif data_mode == "wb":
        shared_to_per_system = {
            "EFAC": "EFAC",
            "EQUAD": "EQUAD",
            "log10EQUAD": "log10EQUAD",
            "DMEFAC": "DMEFAC",
            "DMEQUAD": "DMEQUAD",
            "log10DMEQUAD": "log10DMEQUAD",
        }
    else:
        raise ValueError(f"Unknown data mode: {data_mode}")
    for shared_name, prefix in shared_to_per_system.items():
        if shared_name not in out:
            continue
        spec = out.pop(shared_name)
        # Shared priors act as defaults; explicit per-system priors still win.
        for system_tag in system_tags_unique:
            out.setdefault(f"{prefix}_{system_tag}", spec)
    return out


def _materialize_log10_parameters(
    p: dict[str, jnp.ndarray],
) -> dict[str, jnp.ndarray]:
    """Convert sampled log10 parameters to their physical-space names."""
    out = dict(p)
    for key in list(out.keys()):
        if "log10" not in key:
            continue
        key_without_log10 = key.replace("log10", "", 1)
        if key_without_log10 in out:
            raise ValueError(
                f"Provide only one of {key} and {key_without_log10} in priors."
            )
        out[key_without_log10] = jnp.power(10.0, out.pop(key))
    return out


def _materialize_two_component_xi_parameters(
    p: dict[str, jnp.ndarray],
) -> dict[str, jnp.ndarray]:
    """Canonicalize supported two-component noise bases to the xi basis."""
    out = dict(p)
    rejected = [key for key in ("x_s", "Qtot", "fqs", "eta") if key in out]
    if rejected:
        raise ValueError(
            "Two-component models no longer accept "
            + ", ".join(rejected)
            + ". Use canonical Q_xitot/p_xic/ratio, or legacy Qc/Qs/ratio "
            "only for old production cross-checks."
        )

    has_canonical = "Q_xitot" in out or "p_xic" in out
    has_legacy = "Qc" in out or "Qs" in out
    if has_canonical and has_legacy:
        raise ValueError(
            "Do not mix canonical Q_xitot/p_xic parameters with legacy Qc/Qs "
            "parameters for a two-component model."
        )

    if has_canonical:
        missing = [key for key in ("ratio", "Q_xitot", "p_xic") if key not in out]
        if missing:
            raise ValueError(
                "Canonical two-component xi parameterisation requires "
                "ratio, Q_xitot, and p_xic; missing " + ", ".join(missing) + "."
            )
        params = ParamSet2C.from_xi_fraction(
            ratio=out["ratio"],
            Q_xitot=out["Q_xitot"],
            p_xic=out["p_xic"],
        )
        out["x_c"] = params.x_c
        out["x_s"] = params.x_s
        return out

    if has_legacy:
        missing = [key for key in ("Qc", "Qs", "ratio") if key not in out]
        if missing:
            raise ValueError(
                "Legacy two-component Qc/Qs compatibility requires Qc, Qs, "
                "and ratio; missing " + ", ".join(missing) + "."
            )
        params = ParamSet2C.from_legacy_qc_qs_ratio(
            Qc=out.pop("Qc"),
            Qs=out.pop("Qs"),
            ratio=out["ratio"],
        )
        out["Q_xitot"] = params.Q_xitot
        out["p_xic"] = params.p_xic
        out["x_c"] = params.x_c
        out["x_s"] = params.x_s

    return out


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
    data_mode: str = "nb",
    system_tags_unique: tuple[str, ...] = (),
    dm_process: Literal["rw", "ou"] = "ou",
    tie_initial_spin_offsets: bool = True,
):
    """Create latent->physical transform for two-component+DM model."""
    # These are required after accepted input bases have been canonicalized.
    # User priors may specify either Q_xitot/p_xic/ratio or legacy Qc/Qs/ratio.
    required_physical_keys = [
        "delta_omgc_0",
        "delta_omgc_dot",
        "tau",
        "ratio",
        "Q_xitot",
        "p_xic",
        "Qdm",
        "lag",
    ]
    if dm_process == "ou":
        required_physical_keys.append("tau_dm")
    elif dm_process != "rw":
        raise ValueError("dm_process must be one of {'rw', 'ou'}")
    if not tie_initial_spin_offsets:
        required_physical_keys.append("delta_omgs_0")
    # Seperate noise by backend system tags
    for system_tag in system_tags_unique:
        required_physical_keys.extend((f"EFAC_{system_tag}", f"EQUAD_{system_tag}"))
    if data_mode == "wb":
        for system_tag in system_tags_unique:
            required_physical_keys.extend(
                (f"DMEFAC_{system_tag}", f"DMEQUAD_{system_tag}")
            )
    required_physical_keys = tuple(required_physical_keys)

    omgc0_scale = jnp.asarray(Z_OMGC0, dtype=jnp.float64)
    omgc_dot_scale = jnp.asarray(Z_OMGC_DOT, dtype=jnp.float64)

    def _transform_fn(latent: dict[str, jnp.ndarray]) -> dict[str, jnp.ndarray]:
        p = {k: jnp.asarray(v, dtype=jnp.float64) for k, v in dict(latent).items()}
        missing_scaled = [
            key for key in ("z_delta_omgc_0", "z_delta_omgc_dot") if key not in p
        ]
        if missing_scaled:
            raise ValueError(
                "Missing required scaled spin priors: "
                + ", ".join(missing_scaled)
                + ". Declare them explicitly, or enable derive_missing_spin_priors."
            )
        # The sampler may expose positive parameters in log10-space, but the
        # Kalman/model code only consumes physical-space parameter names.
        p = _materialize_log10_parameters(p)

        p["delta_omgc_0"] = omgc0_scale * p.pop("z_delta_omgc_0")
        p["delta_omgc_dot"] = omgc_dot_scale * p.pop("z_delta_omgc_dot")
        p = _materialize_two_component_xi_parameters(p)

        if tie_initial_spin_offsets and "delta_omgs_0" in p:
            raise ValueError(
                "tie_initial_spin_offsets=True forbids delta_omgs_0 in the physical parameter set."
            )

        missing = [k for k in required_physical_keys if k not in p]
        if missing:
            raise ValueError(
                "Missing required physical parameters after transform: "
                + ", ".join(missing)
                + ". Declare them in [priors] (sampled or fixed/delta)."
            )
        return p

    return _transform_fn


def build_two_component_phase_transform_fn(
    *,
    system_tags_unique: tuple[str, ...] = (),
    tie_initial_spin_offsets: bool = True,
):
    """Create latent->physical transform for the phase-only two-component model."""
    # These are required after accepted input bases have been canonicalized.
    # User priors may specify either Q_xitot/p_xic/ratio or legacy Qc/Qs/ratio.
    required_physical_keys = [
        "delta_phic_0",
        "delta_phis_0",
        "delta_omgc_0",
        "delta_omgc_dot",
        "tau",
        "ratio",
        "Q_xitot",
        "p_xic",
        "lag",
    ]
    if not tie_initial_spin_offsets:
        required_physical_keys.append("delta_omgs_0")
    for system_tag in system_tags_unique:
        required_physical_keys.extend(
            (
                f"EFAC_{system_tag}",
                f"EQUAD_{system_tag}",
                f"jitter_{system_tag}",
            )
        )
    required_physical_keys = tuple(required_physical_keys)

    omgc0_scale = jnp.asarray(Z_OMGC0, dtype=jnp.float64)
    omgc_dot_scale = jnp.asarray(Z_OMGC_DOT, dtype=jnp.float64)

    def _transform_fn(latent: dict[str, jnp.ndarray]) -> dict[str, jnp.ndarray]:
        p = {k: jnp.asarray(v, dtype=jnp.float64) for k, v in dict(latent).items()}
        missing_scaled = [
            key for key in ("z_delta_omgc_0", "z_delta_omgc_dot") if key not in p
        ]
        if missing_scaled:
            raise ValueError(
                "Missing required scaled spin priors: "
                + ", ".join(missing_scaled)
                + ". Declare them explicitly, or enable derive_missing_spin_priors."
            )

        p = _materialize_log10_parameters(p)
        p["delta_omgc_0"] = omgc0_scale * p.pop("z_delta_omgc_0")
        p["delta_omgc_dot"] = omgc_dot_scale * p.pop("z_delta_omgc_dot")
        p = _materialize_two_component_xi_parameters(p)

        if tie_initial_spin_offsets and "delta_omgs_0" in p:
            raise ValueError(
                "tie_initial_spin_offsets=True forbids delta_omgs_0 in the physical parameter set."
            )

        missing = [k for k in required_physical_keys if k not in p]
        if missing:
            raise ValueError(
                "Missing required physical parameters after transform: "
                + ", ".join(missing)
                + ". Declare them in [priors] (sampled or fixed/delta)."
            )
        return p

    return _transform_fn


def _build_one_component_phase_transform_fn(
    *,
    model_name: str,
    system_tags_unique: tuple[str, ...] = (),
    require_qc: bool,
):
    required_keys = [
        "delta_phic_0",
        "delta_omgc_0",
        "delta_omgc_dot",
    ]
    if require_qc:
        required_keys.append("Qc")
    for system_tag in system_tags_unique:
        required_keys.extend(
            (
                f"EFAC_{system_tag}",
                f"EQUAD_{system_tag}",
                f"jitter_{system_tag}",
            )
        )
    required_keys = tuple(required_keys)

    omgc0_scale = jnp.asarray(Z_OMGC0, dtype=jnp.float64)
    omgc_dot_scale = jnp.asarray(Z_OMGC_DOT, dtype=jnp.float64)

    def _transform_fn(latent: dict[str, jnp.ndarray]) -> dict[str, jnp.ndarray]:
        p = {k: jnp.asarray(v, dtype=jnp.float64) for k, v in dict(latent).items()}
        if not require_qc:
            qc_keys = [key for key in ("Qc", "log10Qc") if key in p]
            if qc_keys:
                raise ValueError(
                    f"model='{model_name}' fixes Qc=0; omit Qc/log10Qc priors."
                )

        missing_scaled = [
            key for key in ("z_delta_omgc_0", "z_delta_omgc_dot") if key not in p
        ]
        if missing_scaled:
            raise ValueError(
                "Missing required scaled spin priors: "
                + ", ".join(missing_scaled)
                + ". Declare them explicitly, or enable derive_missing_spin_priors."
            )

        p = _materialize_log10_parameters(p)
        for scaled_name, physical_name, scale in (
            ("z_delta_omgc_0", "delta_omgc_0", omgc0_scale),
            ("z_delta_omgc_dot", "delta_omgc_dot", omgc_dot_scale),
        ):
            if physical_name in p:
                raise ValueError(
                    f"Provide {scaled_name}, not both {scaled_name} and {physical_name}."
                )
            p[physical_name] = scale * p.pop(scaled_name)

        missing = [k for k in required_keys if k not in p]
        if missing:
            raise ValueError(
                "Missing required physical parameters after transform: "
                + ", ".join(missing)
                + ". Declare them in [priors] (sampled or fixed/delta)."
            )
        return p

    return _transform_fn


def build_one_component_strn_transform_fn(
    *,
    system_tags_unique: tuple[str, ...] = (),
):
    """Create latent->physical transform for the one-component STRN model."""
    return _build_one_component_phase_transform_fn(
        model_name="strn1c",
        system_tags_unique=system_tags_unique,
        require_qc=True,
    )


def build_one_component_wtn_transform_fn(
    *,
    system_tags_unique: tuple[str, ...] = (),
):
    """Create latent->physical transform for the deterministic one-component WTN model."""
    return _build_one_component_phase_transform_fn(
        model_name="wtn1c",
        system_tags_unique=system_tags_unique,
        require_qc=False,
    )


def make_numpyro_model_fn(
    *,
    prior_specs: dict[str, PriorSpec],
    loglike_fn: Callable[[dict[str, jnp.ndarray]], jnp.ndarray],
    transform_fn: Callable[[dict[str, jnp.ndarray]], dict[str, jnp.ndarray]]
    | None = None,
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
    if transform_fn is None:

        def transform_fn(x):
            return x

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
