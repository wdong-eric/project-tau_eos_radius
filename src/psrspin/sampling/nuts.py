from collections.abc import Callable, Mapping
from typing import Any, Literal

import arviz as az
import jax
import jax.numpy as jnp
import numpy as np


def _normalize_numpyro_model_idata(idata: az.InferenceData) -> az.InferenceData:
    if not hasattr(idata, "sample_stats"):
        raise ValueError("NumPyro model InferenceData is missing sample_stats.")
    if "lp" not in idata.sample_stats:
        raise ValueError("NumPyro model InferenceData sample_stats is missing 'lp'.")
    if "acceptance_rate" not in idata.sample_stats:
        raise ValueError(
            "NumPyro model InferenceData sample_stats is missing 'acceptance_rate'."
        )
    idata.attrs["backend"] = "numpyro"
    return idata


def summarize_nuts_diagnostics(
    idata: az.InferenceData,
) -> dict[str, float | int | None]:
    """Summarize posterior convergence and NUTS trajectory diagnostics."""
    out: dict[str, float | int | None] = {
        "acceptance_rate_mean": None,
        "divergence_count": None,
        "divergence_rate": None,
        "n_steps_median": None,
        "n_steps_p90": None,
        "n_steps_max": None,
        "r_hat_max": None,
        "ess_bulk_min": None,
        "ess_tail_min": None,
    }

    if hasattr(idata, "sample_stats"):
        stats = idata.sample_stats

        if "acceptance_rate" in stats:
            acc = np.asarray(stats["acceptance_rate"].values, dtype=np.float64)
            out["acceptance_rate_mean"] = float(np.mean(acc))

        if "diverging" in stats:
            div = np.asarray(stats["diverging"].values, dtype=np.int32)
            out["divergence_count"] = int(np.sum(div))
            out["divergence_rate"] = float(np.mean(div))

        n_steps_key = (
            "n_steps"
            if "n_steps" in stats
            else "num_steps"
            if "num_steps" in stats
            else None
        )
        if n_steps_key is not None:
            n_steps = np.asarray(stats[n_steps_key].values, dtype=np.float64)
            out["n_steps_median"] = float(np.median(n_steps))
            out["n_steps_p90"] = float(np.percentile(n_steps, 90.0))
            out["n_steps_max"] = int(np.max(n_steps))

    if hasattr(idata, "posterior") and idata.posterior.data_vars:
        convergence = az.summary(idata, kind="diagnostics", round_to="none")
        for column, key, reduction in (
            ("r_hat", "r_hat_max", np.max),
            ("ess_bulk", "ess_bulk_min", np.min),
            ("ess_tail", "ess_tail_min", np.min),
        ):
            if column in convergence:
                values = np.asarray(convergence[column], dtype=np.float64)
                finite_values = values[np.isfinite(values)]
                if finite_values.size:
                    out[key] = float(reduction(finite_values))

    return out


def format_nuts_diagnostics_summary(
    idata: az.InferenceData,
    *,
    prefix: str = "NUTS diagnostics",
) -> str:
    """Format a compact one-line NUTS diagnostics summary."""
    s = summarize_nuts_diagnostics(idata)

    def _fmt_num(val, *, digits: int = 3) -> str:
        if val is None:
            return "NA"
        return f"{float(val):.{digits}g}"

    def _fmt_int(val) -> str:
        if val is None:
            return "NA"
        return str(int(val))

    return (
        f"{prefix}: "
        f"accept_mean={_fmt_num(s['acceptance_rate_mean'])}, "
        f"divergences={_fmt_int(s['divergence_count'])}, "
        f"n_steps(med/p90/max)="
        f"{_fmt_num(s['n_steps_median'])}/"
        f"{_fmt_num(s['n_steps_p90'])}/"
        f"{_fmt_int(s['n_steps_max'])}, "
        f"r_hat_max={_fmt_num(s['r_hat_max'])}, "
        f"ess_bulk_min={_fmt_num(s['ess_bulk_min'])}, "
        f"ess_tail_min={_fmt_num(s['ess_tail_min'])}"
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
    chain_method: Literal["parallel", "sequential", "vectorized"] = "parallel",
    seed: int = 0,
    progress_bar: bool = True,
    init_params: Mapping[str, Any] | None = None,
    acceptance_prob: float | None = None,
) -> az.InferenceData:
    """Run NUTS with a declarative NumPyro model.

    Notes:
    - ``model_fn`` should define priors via ``numpyro.sample`` and inject custom
      likelihood terms via ``numpyro.factor`` when needed.
    - ``init_values`` should be provided in sampled-space variable names.
    - ``init_params`` can be provided directly to `MCMC.run` (for chain-shaped
      initialization); this is mutually exclusive with ``init_values``.
    """
    try:
        import numpyro
        from numpyro.infer import MCMC, NUTS
        from numpyro.infer.initialization import init_to_value
    except ImportError as exc:
        raise ImportError(
            "numpyro is required for run_numpyro_model_nuts. Install it with: pip install numpyro"
        ) from exc

    numpyro.enable_x64()
    if num_chains <= 0:
        raise ValueError("num_chains must be positive")
    if num_warmup < 0:
        raise ValueError("num_warmup must be non-negative")
    if num_samples <= 0:
        raise ValueError("num_samples must be positive")
    if acceptance_prob is not None and not (0.0 < float(acceptance_prob) < 1.0):
        raise ValueError("acceptance_prob must be between 0 and 1 (exclusive)")
    local_device_count = jax.local_device_count()
    if chain_method == "parallel" and local_device_count < num_chains:
        raise ValueError(
            "chain_method='parallel' requires at least one local JAX device per "
            f"chain; requested {num_chains} chains but found {local_device_count} devices."
        )

    if model_kwargs is None:
        model_kwargs = {}
    if init_values is not None and init_params is not None:
        raise ValueError("Provide only one of init_values or init_params.")

    kernel_kwargs = {}
    if acceptance_prob is not None:
        kernel_kwargs["target_accept_prob"] = float(acceptance_prob)
    if init_values is not None:
        # Keep init values in JAX float64 where possible for consistency with
        # KF log-likelihood numerics.
        init_vals = {
            k: jnp.asarray(v, dtype=jnp.float64) for k, v in init_values.items()
        }
        kernel_kwargs["init_strategy"] = init_to_value(values=init_vals)

    kernel = NUTS(model_fn, **kernel_kwargs)
    mcmc = MCMC(
        kernel,
        num_warmup=num_warmup,
        num_samples=num_samples,
        num_chains=num_chains,
        chain_method=chain_method,
        progress_bar=progress_bar,
    )
    rng = jax.random.PRNGKey(seed)
    run_kwargs = dict(model_kwargs)
    if init_params is not None:
        if "init_params" in run_kwargs:
            raise ValueError(
                "init_params was provided both as an explicit argument and inside model_kwargs."
            )
        run_kwargs["init_params"] = {
            k: jnp.asarray(v, dtype=jnp.float64) for k, v in init_params.items()
        }
    mcmc.run(
        rng,
        *model_args,
        extra_fields=("potential_energy", "accept_prob", "num_steps"),
        **run_kwargs,
    )
    mcmc.print_summary()

    sampled_param_names = tuple(
        getattr(model_fn, "_psrspin_sampled_param_names", ())
    )
    coords = {"param": list(sampled_param_names)} if sampled_param_names else None
    dims = {"theta": ["param"]} if sampled_param_names else None
    idata = az.from_numpyro(
        mcmc,
        log_likelihood=False,
        coords=coords,
        dims=dims,
    )
    out = _normalize_numpyro_model_idata(idata)
    out.attrs["chain_method"] = chain_method
    out.attrs["num_chains"] = int(num_chains)
    out.attrs["local_device_count"] = int(local_device_count)
    return out
