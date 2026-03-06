from __future__ import annotations

from configparser import ConfigParser
from typing import Callable, Literal

import jax.numpy as jnp
import numpy as np

from ..core.sampling import run_nuts
from .prior_handling import (
    create_prior_specs,
    get_sampled_param_names,
    make_log_prior_fn,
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
    ) -> dict:
        """Configure native prior specs while auto-filling key spin parameters."""
        if fixed_params is None:
            fixed_params = {}

        assert (set(prior_dict_input.keys()) & set(fixed_params.keys())) == set(), (
            "Priors and fixed parameters have overlapping keys. Please check the input."
        )

        std_factor = 1e3
        defined = set(prior_dict_input.keys()) | set(fixed_params.keys())

        if "omgc_0" not in defined:
            omgc0_err = tempo_psr["F0"].err * 2 * np.pi * std_factor
            prior_dict_input["omgc_0"] = (
                "u",
                np.float64(omgc_0_ref - omgc0_err),
                np.float64(omgc_0_ref + omgc0_err),
            )

        if "omgc_dot" not in defined:
            omgc_dot_err = tempo_psr["F1"].err * 2 * np.pi * std_factor
            prior_dict_input["omgc_dot"] = (
                "u",
                np.float64(omgc_dot_ref - omgc_dot_err),
                np.float64(omgc_dot_ref + omgc_dot_err),
            )

        if "EFAC" not in defined:
            fixed_params["EFAC"] = 1.0
        if "EQUAD" not in defined:
            fixed_params["EQUAD"] = 0.0

        self.prior_specs = create_prior_specs(prior_dict_input, fixed_params)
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
            seed=seed,
        )
