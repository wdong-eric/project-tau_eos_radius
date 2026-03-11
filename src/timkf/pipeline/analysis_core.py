from __future__ import annotations

from configparser import ConfigParser
from typing import Callable, Literal

import arviz as az
import jax.numpy as jnp
import numpy as np

from ..sampling import run_numpyro_model_nuts
from .prior_handling import (
    create_prior_specs,
    get_sampled_param_names,
    make_numpyro_model_fn,
    sample_initial_values,
)


class AnalysisRunner:
    """Small helper for prior setup and NumPyro execution."""

    def __init__(self, src_config: ConfigParser):
        self.sampler_config = (
            src_config["sampler_config"] if "sampler_config" in src_config else {}
        )
        self.prior_specs = None

    def setup_priors(
        self,
        prior_dict_input: dict,
        tempo_psr: Literal["libstempo.tempopulsar"],
        *,
        std_factor: float = 1e3,
        omgc0_scale: float = 1e-9,
        omgc_dot_scale: float = 1e-15,
        omgc0_scaled_name: str = "z_delta_omgc0",
        omgc_dot_scaled_name: str = "z_delta_omgc_dot",
    ) -> dict:
        prior_dict = dict(prior_dict_input)
        defined = set(prior_dict)

        omgc0_err = tempo_psr["F0"].err * 2 * np.pi * std_factor
        omgc_dot_err = tempo_psr["F1"].err * 2 * np.pi * std_factor

        z0_half_width = np.float64(omgc0_err / omgc0_scale)
        z1_half_width = np.float64(omgc_dot_err / omgc_dot_scale)
        if omgc0_scaled_name not in defined:
            prior_dict[omgc0_scaled_name] = ("u", -z0_half_width, z0_half_width)
        if omgc_dot_scaled_name not in defined:
            prior_dict[omgc_dot_scaled_name] = ("u", -z1_half_width, z1_half_width)

        self.prior_specs = create_prior_specs(prior_dict)
        return self.prior_specs

    def draw_initial_values(
        self,
        rng: np.random.Generator | None = None,
    ) -> dict[str, np.float64]:
        if self.prior_specs is None:
            raise RuntimeError("Priors not configured. Call setup_priors first.")
        return sample_initial_values(self.prior_specs, rng=rng)

    def get_sampled_param_names(self) -> tuple[str, ...]:
        if self.prior_specs is None:
            raise RuntimeError("Priors not configured. Call setup_priors first.")
        return get_sampled_param_names(self.prior_specs)

    def build_numpyro_model(
        self,
        *,
        loglike_fn: Callable[[dict[str, jnp.ndarray]], jnp.ndarray],
        transform_fn: Callable[[dict[str, jnp.ndarray]], dict[str, jnp.ndarray]],
        weak_prior_regularizer_fn: Callable[
            [dict[str, jnp.ndarray], dict[str, jnp.ndarray]], jnp.ndarray
        ]
        | None = None,
    ) -> Callable[[], None]:
        if self.prior_specs is None:
            raise RuntimeError("Priors not configured. Call setup_priors first.")
        return make_numpyro_model_fn(
            prior_specs=self.prior_specs,
            loglike_fn=loglike_fn,
            transform_fn=transform_fn,
            weak_prior_regularizer_fn=weak_prior_regularizer_fn,
        )

    def run_nuts(
        self,
        *,
        model_fn: Callable[..., object],
        init_params: dict[str, object] | None = None,
        num_warmup: int = 1000,
        num_samples: int = 1000,
        num_chains: int = 1,
        chain_method: Literal["parallel", "sequential", "vectorized"] = "parallel",
        seed: int = 0,
        acceptance_prob: float | None = None,
        model_args: tuple[object, ...] = (),
        model_kwargs: dict[str, object] | None = None,
        init_values: dict[str, object] | None = None,
        progress_bar: bool = True,
    ) -> az.InferenceData:
        return run_numpyro_model_nuts(
            model_fn=model_fn,
            init_params=init_params,
            num_warmup=num_warmup,
            num_samples=num_samples,
            num_chains=num_chains,
            chain_method=chain_method,
            seed=seed,
            acceptance_prob=acceptance_prob,
            model_args=model_args,
            model_kwargs=model_kwargs,
            init_values=init_values,
            progress_bar=progress_bar,
        )
