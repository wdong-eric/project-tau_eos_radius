from __future__ import annotations

from configparser import ConfigParser
from typing import Callable, Literal

import jax.numpy as jnp
import numpy as np

from ..sampling import run_nuts
from .prior_handling import (
    create_prior_specs,
    get_sampled_param_names,
    make_logdensity_fn,
    sample_initial_position,
)


class AnalysisRunner:
    """High-level orchestration for modern parameter estimation workflows.

    This runner is NUTS-first and does not depend on Bilby.
    """

    def __init__(self, src_config: ConfigParser):
        self.sampler_config = (
            src_config["sampler_config"] if "sampler_config" in src_config else {}
        )
        self.prior_specs = None

    def setup_priors(
        self,
        prior_dict_input: dict,
        tempo_psr: Literal["libstempo.tempopulsar"],
        omgc_0_ref,
        omgc_dot_ref,
        fixed_params: dict[str, float] | None = None,
        *,
        spin_prior_space: Literal["scaled", "raw"] = "scaled",
        omgc0_scale: float = 1e-9,
        omgc_dot_scale: float = 1e-15,
        omgc0_scaled_name: str = "z_delta_omgc0",
        omgc_dot_scaled_name: str = "z_delta_omgc_dot",
    ) -> dict:
        """Configure native prior specs while auto-filling spin and white-noise defaults.

        Spin prior auto-fill supports two spaces:
        - ``spin_prior_space="scaled"`` (default):
          auto-build priors for ``omgc0_scaled_name`` and ``omgc_dot_scaled_name``.
          The implied transform is typically:
          ``omgc_0 = omgc_0_ref + omgc0_scale * z_delta_omgc0``
          ``omgc_dot = omgc_dot_ref + omgc_dot_scale * z_delta_omgc_dot``
        - ``spin_prior_space="raw"``:
          auto-build priors directly for ``omgc_0`` and ``omgc_dot``.
        """
        prior_dict = dict(prior_dict_input)
        fixed = {} if fixed_params is None else dict(fixed_params)

        assert (set(prior_dict.keys()) & set(fixed.keys())) == set(), (
            "Priors and fixed parameters have overlapping keys. Please check the input."
        )

        std_factor = 1e3
        defined = set(prior_dict.keys()) | set(fixed.keys())
        omgc0_err = tempo_psr["F0"].err * 2 * np.pi * std_factor
        omgc_dot_err = tempo_psr["F1"].err * 2 * np.pi * std_factor

        if spin_prior_space == "raw":
            if "omgc_0" not in defined:
                prior_dict["omgc_0"] = (
                    "u",
                    np.float64(omgc_0_ref - omgc0_err),
                    np.float64(omgc_0_ref + omgc0_err),
                )
            if "omgc_dot" not in defined:
                prior_dict["omgc_dot"] = (
                    "u",
                    np.float64(omgc_dot_ref - omgc_dot_err),
                    np.float64(omgc_dot_ref + omgc_dot_err),
                )
        elif spin_prior_space == "scaled":
            if omgc0_scale <= 0 or omgc_dot_scale <= 0:
                raise ValueError("omgc0_scale and omgc_dot_scale must be positive.")
            if omgc0_scaled_name not in defined and "omgc_0" not in defined:
                z0_half_width = np.float64(omgc0_err / omgc0_scale)
                prior_dict[omgc0_scaled_name] = (
                    "u",
                    -z0_half_width,
                    z0_half_width,
                )
            if omgc_dot_scaled_name not in defined and "omgc_dot" not in defined:
                z1_half_width = np.float64(omgc_dot_err / omgc_dot_scale)
                prior_dict[omgc_dot_scaled_name] = (
                    "u",
                    -z1_half_width,
                    z1_half_width,
                )
        else:
            raise ValueError("spin_prior_space must be either 'scaled' or 'raw'.")

        defined = set(prior_dict.keys()) | set(fixed.keys())
        if "EFAC" not in defined:
            fixed["EFAC"] = 1.0
        if "EQUAD" not in defined:
            fixed["EQUAD"] = 0.0

        self.prior_specs = create_prior_specs(prior_dict, fixed)
        return self.prior_specs

    def draw_initial_position(
        self,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        """Sample one NUTS initial position from non-delta priors."""
        if self.prior_specs is None:
            raise RuntimeError("Priors not configured. Call setup_priors first.")
        return sample_initial_position(self.prior_specs, rng=rng)

    def get_sampled_param_names(self) -> tuple[str, ...]:
        """Return sampled parameter names in theta-vector order."""
        if self.prior_specs is None:
            raise RuntimeError("Priors not configured. Call setup_priors first.")
        return get_sampled_param_names(self.prior_specs)

    def build_logdensity(
        self,
        *,
        loglike_fn: Callable[[dict], jnp.ndarray],
        transform_fn: Callable[[dict[str, jnp.ndarray]], dict[str, jnp.ndarray]]
        | None = None,
        prior_regularizer_fn: Callable[
            [dict[str, jnp.ndarray], dict[str, jnp.ndarray]], jnp.ndarray
        ]
        | None = None,
    ) -> Callable[[jnp.ndarray], jnp.ndarray]:
        """Build logdensity(theta) from configured priors + user likelihood callback."""
        if self.prior_specs is None:
            raise RuntimeError("Priors not configured. Call setup_priors first.")
        return make_logdensity_fn(
            prior_specs=self.prior_specs,
            loglike_fn=loglike_fn,
            transform_fn=transform_fn,
            prior_regularizer_fn=prior_regularizer_fn,
        )

    def run_nuts(
        self,
        *,
        initial_position=None,
        logdensity_fn: Callable | None = None,
        backend: Literal["blackjax", "numpyro"] = "blackjax",
        num_warmup: int = 1000,
        num_samples: int = 1000,
        num_chains: int = 1,
        chain_method: Literal["parallel", "sequential", "vectorized"] = "parallel",
        group_by_chain: bool = True,
        seed: int = 0,
    ):
        """Run NUTS via selected backend.

        `logdensity_fn(theta)` must be JAX-differentiable.
        """
        return run_nuts(
            logdensity_fn=logdensity_fn,
            initial_position=initial_position,
            backend=backend,
            num_warmup=num_warmup,
            num_samples=num_samples,
            num_chains=num_chains,
            chain_method=chain_method,
            group_by_chain=group_by_chain,
            seed=seed,
        )
