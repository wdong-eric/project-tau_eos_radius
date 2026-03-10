from __future__ import annotations

from typing import Callable, Literal, Mapping, Any, Sequence

import arviz as az
import jax
import jax.numpy as jnp
import numpy as np
import xarray as xr


def _resolve_param_names(
    sampled_names: Sequence[str] | None, n_dim: int
) -> list[str]:
    if sampled_names is None:
        return [f"theta_{i}" for i in range(int(n_dim))]
    names = [str(v) for v in sampled_names]
    if len(names) != int(n_dim):
        raise ValueError(
            f"sampled_names length ({len(names)}) does not match theta dimension ({n_dim})"
        )
    return names


def _normalize_numpyro_vector_idata(
    idata: az.InferenceData, *, sampled_names: Sequence[str] | None = None
) -> az.InferenceData:
    if not hasattr(idata, "posterior") or len(idata.posterior.data_vars) == 0:
        raise ValueError("NumPyro InferenceData is missing posterior samples.")

    posterior_vars = list(idata.posterior.data_vars)
    source_name = "theta" if "theta" in posterior_vars else posterior_vars[0]
    source = idata.posterior[source_name]
    values = np.asarray(source.values, dtype=np.float64)
    if values.ndim == 2:
        values = values[:, :, None]
    elif values.ndim != 3:
        raise ValueError(
            f"Unexpected vector posterior shape {values.shape}; expected 2D or 3D."
        )

    param_names = _resolve_param_names(sampled_names, int(values.shape[2]))
    idata.posterior = xr.Dataset(
        {
            "theta": xr.DataArray(
                values,
                dims=("chain", "draw", "param"),
                coords={"param": np.asarray(param_names, dtype=object)},
            )
        }
    )
    if not hasattr(idata, "sample_stats"):
        raise ValueError("NumPyro InferenceData is missing sample_stats.")
    if "lp" not in idata.sample_stats:
        raise ValueError("NumPyro InferenceData sample_stats is missing 'lp'.")
    if "acceptance_rate" not in idata.sample_stats:
        raise ValueError(
            "NumPyro InferenceData sample_stats is missing 'acceptance_rate'."
        )
    idata.attrs["backend"] = "numpyro"
    return idata


def _normalize_numpyro_model_idata(idata: az.InferenceData) -> az.InferenceData:
    if not hasattr(idata, "sample_stats"):
        raise ValueError("NumPyro model InferenceData is missing sample_stats.")
    if "lp" not in idata.sample_stats:
        raise ValueError("NumPyro model InferenceData sample_stats is missing 'lp'.")
    if "acceptance_rate" not in idata.sample_stats:
        raise ValueError(
            "NumPyro model InferenceData sample_stats is missing 'acceptance_rate'."
        )
    idata.attrs["backend"] = "numpyro_model"
    return idata


def run_numpyro_nuts(
    logdensity_fn: Callable[[jnp.ndarray], jnp.ndarray],
    initial_position,
    *,
    num_warmup: int = 1000,
    num_samples: int = 1000,
    num_chains: int = 1,
    chain_method: Literal["parallel", "sequential", "vectorized"] = "parallel",
    group_by_chain: bool = True,
    seed: int = 0,
    sampled_names: Sequence[str] | None = None,
) -> az.InferenceData:
    """Run NUTS via NumPyro using a potential function.

    The potential is ``-logdensity_fn(theta)``, where ``theta`` is an unconstrained
    parameter vector.
    """
    try:
        import numpyro
        from numpyro.infer import MCMC, NUTS
    except Exception as exc:
        raise ImportError(
            "numpyro is required for run_numpyro_nuts. Install it with: pip install numpyro"
        ) from exc

    if num_chains <= 0:
        raise ValueError("num_chains must be positive")
    if num_warmup < 0:
        raise ValueError("num_warmup must be non-negative")
    if num_samples <= 0:
        raise ValueError("num_samples must be positive")

    numpyro.enable_x64()
    numpyro.set_host_device_count(int(num_chains))
    init_pos = jnp.asarray(initial_position, dtype=jnp.float64)
    if init_pos.ndim == 1 and num_chains > 1:
        init_pos = jnp.tile(init_pos[None, :], (num_chains, 1))
    elif init_pos.ndim == 2 and init_pos.shape[0] != num_chains:
        raise ValueError(
            f"init_position has shape {init_pos.shape}; expected first dimension "
            f"to match num_chains={num_chains}"
        )
    rng = jax.random.PRNGKey(seed)

    kernel = NUTS(potential_fn=lambda params: -logdensity_fn(params["theta"]))
    mcmc = MCMC(
        kernel,
        num_warmup=num_warmup,
        num_samples=num_samples,
        num_chains=num_chains,
        chain_method=chain_method,
        progress_bar=True,
    )
    # Request diagnostics directly from NumPyro to avoid expensive post-hoc
    # re-evaluation of logdensity over all samples (can OOM on large jobs).
    mcmc.run(
        rng,
        init_params={"theta": init_pos},
        extra_fields=("potential_energy", "accept_prob"),
    )
    mcmc.print_summary()

    idata = az.from_numpyro(
        mcmc,
        log_likelihood=False,
    )
    return _normalize_numpyro_vector_idata(idata, sampled_names=sampled_names)


def run_nuts(
    *,
    logdensity_fn: Callable[[jnp.ndarray], jnp.ndarray] | None = None,
    initial_position=None,
    backend: Literal["numpyro", "numpyro_model"] = "numpyro",
    num_warmup: int = 1000,
    num_samples: int = 1000,
    num_chains: int = 1,
    chain_method: Literal["parallel", "sequential", "vectorized"] = "parallel",
    group_by_chain: bool = True,
    seed: int = 0,
    model_fn: Callable[..., Any] | None = None,
    model_args: tuple[Any, ...] = (),
    model_kwargs: Mapping[str, Any] | None = None,
    init_values: Mapping[str, Any] | None = None,
    progress_bar: bool = True,
    sampled_names: Sequence[str] | None = None,
) -> az.InferenceData:
    """Unified NUTS entrypoint with pluggable backend.

    For backend='numpyro', ``chain_method`` and ``group_by_chain`` control
    multi-chain execution and output shape.
    """
    if backend == "numpyro":
        if logdensity_fn is None:
            raise ValueError("logdensity_fn is required for backend='numpyro'")
        return run_numpyro_nuts(
            logdensity_fn=logdensity_fn,
            initial_position=initial_position,
            num_warmup=num_warmup,
            num_samples=num_samples,
            num_chains=num_chains,
            chain_method=chain_method,
            group_by_chain=group_by_chain,
            seed=seed,
            sampled_names=sampled_names,
        )
    if backend == "numpyro_model":
        if model_fn is None:
            raise ValueError("model_fn is required for backend='numpyro_model'")
        return run_numpyro_model_nuts(
            model_fn=model_fn,
            model_args=model_args,
            model_kwargs=model_kwargs,
            init_values=init_values,
            num_warmup=num_warmup,
            num_samples=num_samples,
            num_chains=num_chains,
            seed=seed,
            progress_bar=progress_bar,
        )
    raise ValueError(
        f"Unsupported NUTS backend '{backend}' (expected numpyro|numpyro_model)"
    )


def run_numpyro_model_nuts(
    model_fn: Callable[..., Any],
    *,
    model_args: tuple[Any, ...] = (),
    model_kwargs: Mapping[str, Any] | None = None,
    init_values: Mapping[str, Any] | None = None,
    num_warmup: int = 1000,
    num_samples: int = 1000,
    num_chains: int = 1,
    seed: int = 0,
    progress_bar: bool = True,
) -> az.InferenceData:
    """Run NUTS with a declarative NumPyro model.

    Notes:
    - ``model_fn`` should define priors via ``numpyro.sample`` and inject custom
      likelihood terms via ``numpyro.factor`` when needed.
    - ``init_values`` should be provided in sampled-space variable names.
    """
    try:
        import numpyro
        from numpyro.infer import MCMC, NUTS
        from numpyro.infer.initialization import init_to_value
    except Exception as exc:
        raise ImportError(
            "numpyro is required for run_numpyro_model_nuts. Install it with: pip install numpyro"
        ) from exc

    numpyro.enable_x64()
    if model_kwargs is None:
        model_kwargs = {}

    kernel_kwargs = {}
    if init_values is not None:
        # Keep init values in JAX float64 where possible for consistency with
        # KF log-likelihood numerics.
        init_vals = {k: jnp.asarray(v, dtype=jnp.float64) for k, v in init_values.items()}
        kernel_kwargs["init_strategy"] = init_to_value(values=init_vals)

    kernel = NUTS(model_fn, **kernel_kwargs)
    mcmc = MCMC(
        kernel,
        num_warmup=num_warmup,
        num_samples=num_samples,
        num_chains=num_chains,
        progress_bar=progress_bar,
    )
    rng = jax.random.PRNGKey(seed)
    mcmc.run(
        rng,
        *model_args,
        extra_fields=("potential_energy", "accept_prob"),
        **model_kwargs,
    )
    mcmc.print_summary()

    idata = az.from_numpyro(
        mcmc,
        log_likelihood=False,
    )
    return _normalize_numpyro_model_idata(idata)
