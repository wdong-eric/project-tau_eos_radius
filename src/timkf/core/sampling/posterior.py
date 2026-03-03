from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Mapping

import jax.numpy as jnp
from ..kalman import KalmanFilterStandard


Array = jnp.ndarray


@dataclass(frozen=True)
class KFPosterior:
    """Lightweight adapter from vector parameters to KF log posterior.

    Notes:
    - This adapter handles parameter bookkeeping and prior/loglike composition.
    - For gradient-based samplers (NUTS), ``log_prior_fn`` and model/KF loglike path
      must be differentiable in JAX.
    """

    model: object
    param_names: tuple[str, ...]
    fixed_params: Mapping[str, float] | None = None
    log_prior_fn: Callable[[Array], Array] | Callable[[Mapping[str, Array]], Array] | None = None

    def vector_to_params(self, theta) -> dict[str, Array]:
        # Keep values as JAX scalars; avoid Python float conversion so this stays
        # valid under JAX tracing/JIT.
        arr = jnp.asarray(theta, dtype=jnp.float64)
        if arr.shape[-1] != len(self.param_names):
            raise ValueError(
                f"Expected theta with last dimension {len(self.param_names)}, got {arr.shape}"
            )

        params = {name: arr[i] for i, name in enumerate(self.param_names)}
        if self.fixed_params is not None:
            params.update(
                {
                    k: jnp.asarray(v, dtype=jnp.float64)
                    for k, v in dict(self.fixed_params).items()
                }
            )
        return params

    def log_prior(self, theta) -> Array:
        if self.log_prior_fn is None:
            return jnp.array(0.0)
        # Prefer vector-form prior functions (JAX-native path), but keep a
        # mapping fallback for explicit dict-based prior callables.
        try:
            return jnp.asarray(self.log_prior_fn(jnp.asarray(theta, dtype=jnp.float64)))
        except Exception:
            params = self.vector_to_params(theta)
            return jnp.asarray(self.log_prior_fn(params))

    def log_likelihood(self, theta, *, use_jax_scan: bool | None = None) -> Array:
        if use_jax_scan is None:
            use_jax_scan = getattr(self.model, "numeric_impl", "numpy") == "jax"
        params = self.vector_to_params(theta)
        kf = KalmanFilterStandard(self.model)
        if use_jax_scan:
            return jnp.asarray(kf.get_likelihood_jaxscan(params=params))
        return jnp.asarray(kf.get_likelihood(params=params))

    def log_posterior(self, theta, *, use_jax_scan: bool | None = None) -> Array:
        lp = self.log_prior(theta)
        if not jnp.isfinite(lp):
            return jnp.array(-jnp.inf)
        return lp + self.log_likelihood(theta, use_jax_scan=use_jax_scan)
