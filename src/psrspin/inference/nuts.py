import pickle
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, Literal, NamedTuple, cast

import arviz as az
import jax
import jax.numpy as jnp
import numpy as np

from psrspin.io import atomic_destination


class NUTSCheckpointMetadata(NamedTuple):
    """Metadata for a NUTS checkpoint file."""

    num_warmup: int
    num_samples_per_chain: int
    num_chains: int
    chain_method: Literal["parallel", "sequential", "vectorized"]
    seed: int
    acceptance_prob: float | None
    sampled_param_names: tuple[str, ...]
    dense_mass: bool = False


class NUTSCheckpoint(NamedTuple):
    """A checkpoint of a NUTS run, including the MCMC state and metadata."""

    metadata: NUTSCheckpointMetadata
    last_state: Any
    idata: az.InferenceData


def _save_nuts_checkpoint(
    checkpoint: NUTSCheckpoint,
    checkpoint_path: Path,
) -> None:
    with atomic_destination(checkpoint_path) as dest, open(dest, "wb") as f:
        pickle.dump(checkpoint, f)


def _load_nuts_checkpoint(checkpoint_path: Path) -> NUTSCheckpoint:
    with open(checkpoint_path, "rb") as f:
        checkpoint = pickle.load(f)
    if not isinstance(checkpoint, NUTSCheckpoint):
        raise TypeError(
            f"Checkpoint file {checkpoint_path} does not contain a valid NUTSCheckpoint."
        )
    return checkpoint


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


def run_numpyro_model_nuts(
    model_fn: Callable[..., Any],
    *,
    model_args: tuple[Any, ...] = (),
    model_kwargs: Mapping[str, Any] | None = None,
    init_values: Mapping[str, Any] | None = None,
    num_warmup: int = 1000,
    num_samples_per_chain: int = 1000,
    num_chains: int = 1,
    chain_method: Literal["parallel", "sequential", "vectorized"] = "parallel",
    seed: int = 0,
    progress_bar: bool = True,
    init_params: Mapping[str, Any] | None = None,
    acceptance_prob: float | None = None,
    dense_mass: bool = False,
    checkpoint_path: Path | None = None,
    checkpoint_every: int | None = None,
) -> az.InferenceData:
    """Run NUTS with a declarative NumPyro model.

    Notes:
    - ``model_fn`` should define priors via ``numpyro.sample`` and inject custom
      likelihood terms via ``numpyro.factor`` when needed.
    - ``num_samples_per_chain`` must be positive; configured runs validate this
      in ``NUTSSamplerConfig`` before calling this function.
    - ``init_values`` should be provided in sampled-space variable names.
    - ``init_params`` can be provided directly to `MCMC.run` (for chain-shaped
      initialization); this is mutually exclusive with ``init_values``.
    - ``dense_mass=True`` adapts a full mass matrix during normal warmup.
      Checkpoints must use the same mass-matrix setting when resumed.
    """
    try:
        import numpyro
        from numpyro.infer import MCMC, NUTS
        from numpyro.infer.initialization import init_to_value
    except ImportError as exc:
        raise ImportError("numpyro is required for run_numpyro_model_nuts.") from exc

    numpyro.enable_x64()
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

    if checkpoint_every is None:
        checkpoint_every = num_samples_per_chain

    sampled_param_names = tuple(getattr(model_fn, "_psrspin_sampled_param_names", ()))
    metadata = NUTSCheckpointMetadata(
        num_warmup=num_warmup,
        num_samples_per_chain=num_samples_per_chain,
        num_chains=num_chains,
        chain_method=chain_method,
        seed=seed,
        acceptance_prob=acceptance_prob,
        sampled_param_names=sampled_param_names,
        dense_mass=dense_mass,
    )

    idata = None
    last_state = None
    completed = 0

    if checkpoint_path is not None and checkpoint_path.exists():
        checkpoint = _load_nuts_checkpoint(checkpoint_path)
        if checkpoint.metadata != metadata:
            raise ValueError(
                f"Checkpoint file {checkpoint_path} has incompatible metadata. "
                f"Expected {metadata}, found {checkpoint.metadata}."
            )
        last_state = checkpoint.last_state
        idata = checkpoint.idata
        completed = idata["posterior"].sizes["draw"]
        if completed > num_samples_per_chain:
            raise ValueError(
                f"Checkpoint file {checkpoint_path} contains more samples "
                f"({completed}) than requested ({num_samples_per_chain})."
            )

    prepared_init_params = None
    if init_params is not None:
        if "init_params" in model_kwargs:
            raise ValueError(
                "init_params was provided both as an explicit argument and inside model_kwargs."
            )
        prepared_init_params = {
            name: jnp.asarray(value, dtype=jnp.float64)
            for name, value in init_params.items()
        }

    remaining_samples = num_samples_per_chain - completed
    if remaining_samples > 0:
        kernel = NUTS(model_fn, dense_mass=dense_mass, **kernel_kwargs)

        first_chunk_size = min(remaining_samples, checkpoint_every)
        sampler = MCMC(
            kernel,
            num_warmup=num_warmup,
            num_samples=first_chunk_size,
            num_chains=num_chains,
            chain_method=chain_method,
            progress_bar=progress_bar,
        )

        while remaining_samples > 0:
            samples_this_checkpoint = min(checkpoint_every, remaining_samples)
            sampler.num_samples = samples_this_checkpoint

            if last_state is None:
                chunk_rng = jax.random.PRNGKey(seed)
                chunk_init_params = prepared_init_params
            else:
                sampler.post_warmup_state = last_state
                chunk_rng = last_state.rng_key
                chunk_init_params = None

            sampler.run(
                chunk_rng,
                *model_args,
                extra_fields=("potential_energy", "accept_prob", "num_steps"),
                init_params=chunk_init_params,
                **model_kwargs,
            )
            chunk_idata = az.from_numpyro(sampler, log_likelihood=False)
            idata = (
                chunk_idata
                if idata is None
                else az.concat(idata, chunk_idata, dim="draw", inplace=False)
            )
            last_state = sampler.last_state
            remaining_samples -= samples_this_checkpoint

            if checkpoint_path is not None:
                _save_nuts_checkpoint(
                    NUTSCheckpoint(
                        metadata=metadata, last_state=last_state, idata=idata
                    ),
                    checkpoint_path,
                )

    # A positive sample target supplies idata through the checkpoint or loop;
    # mypy cannot infer that relationship across the conditional sampling loop.
    idata = cast(az.InferenceData, idata)
    idata.attrs["backend"] = "numpyro"
    idata.attrs["chain_method"] = chain_method
    idata.attrs["num_chains"] = int(num_chains)
    idata.attrs["local_device_count"] = int(local_device_count)
    return idata
