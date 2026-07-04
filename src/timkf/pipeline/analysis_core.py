from __future__ import annotations

from typing import Callable, Literal

import arviz as az
import jax.numpy as jnp
import numpy as np

from ..sampling import run_numpyro_model_nested, run_numpyro_model_nuts
from .prior_handling import (
    create_prior_specs,
    get_sampled_param_names,
    make_numpyro_model_fn,
    sample_initial_values,
)
from ..constants import Z_OMGC0, Z_OMGC_DOT
from timkf import NP_LONGDOUBLE_TYPE


class AnalysisRunner:
    """Small helper for prior setup and NumPyro execution."""

    def __init__(self):
        self.prior_specs = None

    def setup_priors(
        self,
        prior_dict_input: dict,
        tempo_psr: Literal["libstempo.tempopulsar"] = None,
        *,
        std_factor: float = 1e3,
        omgc0_scaled_name: str = "z_delta_omgc_0",
        omgc_dot_scaled_name: str = "z_delta_omgc_dot",
        derive_missing_spin_priors: bool = True,
    ) -> dict:
        prior_dict = dict(prior_dict_input)
        defined = set(prior_dict)
        missing_scaled = [
            name
            for name in (omgc0_scaled_name, omgc_dot_scaled_name)
            if name not in defined
        ]
        if missing_scaled and not derive_missing_spin_priors:
            raise ValueError(
                "Missing required scaled spin priors: "
                + ", ".join(missing_scaled)
                + ". Declare them explicitly or set derive_missing_spin_priors=True."
            )

        if derive_missing_spin_priors:
            if tempo_psr is None:
                raise ValueError(
                    "derive_missing_spin_priors=True requires tempo_psr when "
                    f"'{', '.join(missing_scaled)}' is not declared."
                )
            # If the user did not declare scaled spin priors explicitly, derive weak
            # defaults from the timing-model uncertainties so the sampler still has a sane box.
            if omgc0_scaled_name not in defined:
                if "delta_omgc_0" in defined:
                    _do0_low, _do0_high = prior_dict["delta_omgc_0"][1:3]
                    prior_dict[omgc0_scaled_name] = (
                        "u",
                        _do0_low / Z_OMGC0,
                        _do0_high / Z_OMGC0,
                    )
                else:
                    omgc0_err = tempo_psr["F0"].err * 2 * np.pi * std_factor
                    z0_half_width = NP_LONGDOUBLE_TYPE(omgc0_err / Z_OMGC0)
                    prior_dict[omgc0_scaled_name] = (
                        "u",
                        -z0_half_width,
                        z0_half_width,
                    )

            if omgc_dot_scaled_name not in defined:
                if "delta_omgc_dot" in defined:
                    _dod_low, _dod_high = prior_dict["delta_omgc_dot"][1:3]
                    prior_dict[omgc_dot_scaled_name] = (
                        "u",
                        _dod_low / Z_OMGC_DOT,
                        _dod_high / Z_OMGC_DOT,
                    )
                else:
                    omgc_dot_err = tempo_psr["F1"].err * 2 * np.pi * std_factor
                    z1_half_width = NP_LONGDOUBLE_TYPE(omgc_dot_err / Z_OMGC_DOT)
                    prior_dict[omgc_dot_scaled_name] = (
                        "u",
                        -z1_half_width,
                        z1_half_width,
                    )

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

    def run_nested(
        self,
        *,
        model_fn: Callable[..., object],
        num_samples: int | None = 1000,
        posterior_resample_count: int | str | None = None,
        seed: int = 0,
        model_args: tuple[object, ...] = (),
        model_kwargs: dict[str, object] | None = None,
        constructor_kwargs: dict[str, object] | None = None,
        termination_kwargs: dict[str, object] | None = None,
        results_path: str | None = None,
    ) -> az.InferenceData:
        return run_numpyro_model_nested(
            model_fn=model_fn,
            num_samples=num_samples,
            posterior_resample_count=posterior_resample_count,
            seed=seed,
            model_args=model_args,
            model_kwargs=model_kwargs,
            constructor_kwargs=constructor_kwargs,
            termination_kwargs=termination_kwargs,
            results_path=results_path,
        )
