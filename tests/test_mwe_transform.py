from __future__ import annotations

import pytest
import jax.numpy as jnp

from timkf.pipeline.transforms import build_two_component_dm_transform_fn


def _base_latent():
    return {
        "tau": jnp.array(1.0, dtype=jnp.float64),
        "Qc": jnp.array(1e-20, dtype=jnp.float64),
        "Qs": jnp.array(1e-20, dtype=jnp.float64),
        "Qdm": jnp.array(1e-12, dtype=jnp.float64),
        "EFAC": jnp.array(1.0, dtype=jnp.float64),
        "EQUAD": jnp.array(0.0, dtype=jnp.float64),
        "jitter": jnp.array(0.0, dtype=jnp.float64),
    }


def test_build_transform_fn_supports_xs_parameterization():
    tf = build_two_component_dm_transform_fn(
        omgc0_ref=100.0,
        omgc_dot_ref=-1.0e-10,
        omgc0_scale=1e-9,
        omgc_dot_scale=1e-18,
    )
    latent = _base_latent()
    latent["xs"] = jnp.array(0.25, dtype=jnp.float64)
    out = tf(latent)
    assert out["ratio"] == pytest.approx(3.0)


def test_build_transform_fn_rejects_ratio_xs_conflict():
    tf = build_two_component_dm_transform_fn(
        omgc0_ref=100.0,
        omgc_dot_ref=-1.0e-10,
        omgc0_scale=1e-9,
        omgc_dot_scale=1e-18,
    )
    latent = _base_latent()
    latent["ratio"] = jnp.array(2.0, dtype=jnp.float64)
    latent["xs"] = jnp.array(0.5, dtype=jnp.float64)
    with pytest.raises(ValueError, match="only one of ratio/log10ratio/xs/log10xs"):
        _ = tf(latent)
