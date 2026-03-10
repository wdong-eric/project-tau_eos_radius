from __future__ import annotations

import jax.numpy as jnp


def build_two_component_dm_transform_fn(
    *,
    omgc0_ref: float,
    omgc_dot_ref: float,
    omgc0_scale: float,
    omgc_dot_scale: float,
):
    """Create latent->physical transform for two-component+DM model."""
    log10_map = {
        "log10tau": "tau",
        "log10Qc": "Qc",
        "log10Qs": "Qs",
        "log10Qdm": "Qdm",
        "log10EQUAD": "EQUAD",
        "log10jitter": "jitter",
    }
    required_keys = (
        "omgc_0",
        "omgc_dot",
        "tau",
        "ratio",
        "Qc",
        "Qs",
        "Qdm",
        "EFAC",
        "EQUAD",
        "jitter",
    )

    def _transform_fn(latent: dict[str, jnp.ndarray]) -> dict[str, jnp.ndarray]:
        p = {k: jnp.asarray(v, dtype=jnp.float64) for k, v in dict(latent).items()}

        if "z_delta_omgc0" in p:
            p["omgc_0"] = jnp.asarray(omgc0_ref, dtype=jnp.float64) + jnp.asarray(
                omgc0_scale, dtype=jnp.float64
            ) * p.pop("z_delta_omgc0")
        elif "omgc_0" in p:
            p["omgc_0"] = jnp.asarray(p["omgc_0"], dtype=jnp.float64)
        else:
            p["omgc_0"] = jnp.asarray(omgc0_ref, dtype=jnp.float64)

        if "z_delta_omgc_dot" in p:
            p["omgc_dot"] = jnp.asarray(omgc_dot_ref, dtype=jnp.float64) + jnp.asarray(
                omgc_dot_scale, dtype=jnp.float64
            ) * p.pop("z_delta_omgc_dot")
        elif "omgc_dot" in p:
            p["omgc_dot"] = jnp.asarray(p["omgc_dot"], dtype=jnp.float64)
        else:
            p["omgc_dot"] = jnp.asarray(omgc_dot_ref, dtype=jnp.float64)

        for src, dst in log10_map.items():
            if src in p:
                p[dst] = jnp.power(jnp.asarray(10.0, dtype=jnp.float64), p.pop(src))

        ratio_keys = [k for k in ("ratio", "log10ratio", "xs", "log10xs") if k in p]
        if len(ratio_keys) > 1:
            raise ValueError("Provide only one of ratio/log10ratio/xs/log10xs in priors.")
        if "log10ratio" in p:
            p["ratio"] = jnp.power(
                jnp.asarray(10.0, dtype=jnp.float64), p.pop("log10ratio")
            )
        elif "log10xs" in p:
            xs = jnp.power(jnp.asarray(10.0, dtype=jnp.float64), p.pop("log10xs"))
            p["ratio"] = (jnp.asarray(1.0, dtype=jnp.float64) / xs) - jnp.asarray(
                1.0, dtype=jnp.float64
            )
        elif "xs" in p:
            xs = p.pop("xs")
            p["ratio"] = (jnp.asarray(1.0, dtype=jnp.float64) / xs) - jnp.asarray(
                1.0, dtype=jnp.float64
            )

        missing = [k for k in required_keys if k not in p]
        if missing:
            raise ValueError(
                "Missing required physical parameters after transform: "
                + ", ".join(missing)
                + ". Declare them in [priors] (sampled or fixed/delta)."
            )
        return p

    return _transform_fn
