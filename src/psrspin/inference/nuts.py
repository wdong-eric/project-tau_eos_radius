from __future__ import annotations

import pickle
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, NamedTuple, assert_never

import arviz as az
import jax
import jax.numpy as jnp
import numpy as np
from tqdm.auto import tqdm

from psrspin.io import atomic_destination

if TYPE_CHECKING:
    from numpyro.infer import NUTS
    from numpyro.infer.hmc import HMCState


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


class NUTSWarmupCheckpoint(NamedTuple):
    metadata: NUTSCheckpointMetadata
    last_state: HMCState


class NUTSCheckpoint(NamedTuple):
    """A posterior sampling checkpoint."""

    metadata: NUTSCheckpointMetadata
    last_state: HMCState
    idata: az.InferenceData


Checkpoint = NUTSWarmupCheckpoint | NUTSCheckpoint


def _save_nuts_checkpoint(
    checkpoint: Checkpoint,
    checkpoint_path: Path,
) -> None:
    with atomic_destination(checkpoint_path) as dest, open(dest, "wb") as f:
        # Protocol 5 writes contiguous NumPy buffers without an intermediate
        # bytes copy. Keep one atomic file; pickle.load also accepts older files.
        pickle.dump(checkpoint, f, protocol=5)


def _load_nuts_checkpoint(checkpoint_path: Path) -> Checkpoint:
    with open(checkpoint_path, "rb") as f:
        checkpoint = pickle.load(f)
    if not isinstance(checkpoint, (NUTSWarmupCheckpoint, NUTSCheckpoint)):
        raise TypeError(
            f"Checkpoint file {checkpoint_path} does not contain a valid NUTS checkpoint."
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


def _initialize_warmup_state(
    kernel: NUTS,
    *,
    num_warmup: int,
    num_chains: int,
    seed: int,
    init_params: Mapping[str, jax.Array] | None,
    model_args: tuple[Any, ...],
    model_kwargs: Mapping[str, Any],
) -> HMCState:
    key = jax.random.PRNGKey(seed)
    chain_keys = (key,) if num_chains == 1 else jax.random.split(key, num_chains)

    if num_chains > 1 and init_params is not None:
        for name, value in init_params.items():
            if value.shape[:1] != (num_chains,):
                raise ValueError(
                    f"init_params[{name}] has shape {value.shape}, but num_chains={num_chains}."
                )

    initial_states: list[HMCState] = []
    for chain_idx, chain_key in enumerate(chain_keys):
        chain_init_params = init_params
        if num_chains > 1 and init_params is not None:
            chain_init_params = {
                name: value[chain_idx] for name, value in init_params.items()
            }
        state = kernel.init(
            chain_key,
            num_warmup=num_warmup,
            init_params=chain_init_params,
            model_args=model_args,
            model_kwargs=model_kwargs,
        )
        initial_states.append(state)

    if num_chains == 1:
        return initial_states[0]
    return jax.tree.map(lambda *leaves: jnp.stack(leaves), *initial_states)


def _make_warmup_runner(
    kernel: NUTS,
    model_args: tuple[Any, ...],
    model_kwargs: Mapping[str, Any],
    *,
    num_chains: int,
    chain_method: Literal["parallel", "sequential", "vectorized"],
) -> Callable[[HMCState, int], HMCState]:
    """Build a compiled chunk runner for an initialized single-chain kernel."""

    def advance(state: HMCState, num_transitions: int) -> HMCState:
        return jax.lax.fori_loop(
            0,
            num_transitions,
            lambda _, curr: kernel.sample(curr, model_args, model_kwargs),
            state,
        )

    if num_chains == 1:
        return jax.jit(advance)

    match chain_method:
        case "sequential":

            def advance_sequential(states: HMCState, num_transitions: int) -> HMCState:
                return jax.lax.map(
                    lambda state: advance(state, num_transitions),
                    states,
                )

            return jax.jit(advance_sequential)
        case "parallel":
            return jax.pmap(advance, in_axes=(0, None))
        case "vectorized":
            return jax.jit(jax.vmap(advance, in_axes=(0, None)))
        case _:
            assert_never(chain_method)


def _run_warmup(
    kernel: NUTS,
    metadata: NUTSCheckpointMetadata,
    checkpoint: NUTSWarmupCheckpoint | None,
    *,
    init_params: Mapping[str, jax.Array] | None,
    model_args: tuple[Any, ...],
    model_kwargs: Mapping[str, Any],
    checkpoint_every: int,
    checkpoint_path: Path | None,
    progress_bar: bool,
) -> NUTSWarmupCheckpoint:
    """Initialize the kernel and finish only the remaining adaptation steps."""
    # Initialization constructs NumPyro's transition functions even on resume.
    # The saved HMC state, including adaptation and RNG state, stays authoritative.
    initial_state = _initialize_warmup_state(
        kernel,
        num_warmup=metadata.num_warmup,
        num_chains=metadata.num_chains,
        seed=metadata.seed,
        init_params=init_params,
        model_args=model_args,
        model_kwargs=model_kwargs,
    )
    if checkpoint is None:
        checkpoint = NUTSWarmupCheckpoint(metadata, initial_state)
    advance_warmup = _make_warmup_runner(
        kernel,
        model_args,
        model_kwargs,
        num_chains=metadata.num_chains,
        chain_method=metadata.chain_method,
    )
    warmup_completed = (
        int(checkpoint.last_state.i)
        if metadata.num_chains == 1
        else int(checkpoint.last_state.i[0])
    )
    with tqdm(
        total=metadata.num_warmup,
        initial=warmup_completed,
        desc="NUTS warmup",
        disable=not progress_bar,
    ) as pbar:
        while warmup_completed < metadata.num_warmup:
            num_transitions = min(
                checkpoint_every, metadata.num_warmup - warmup_completed
            )
            last_state = jax.block_until_ready(
                advance_warmup(checkpoint.last_state, num_transitions)
            )
            checkpoint = NUTSWarmupCheckpoint(metadata, last_state)
            if checkpoint_path is not None:
                _save_nuts_checkpoint(
                    checkpoint._replace(last_state=jax.device_get(last_state)),
                    checkpoint_path,
                )
            warmup_completed += num_transitions
            pbar.update(num_transitions)
    # Keep the compiled warmup loop and discarded initial states scoped to this
    # phase; posterior collection needs only the initialized kernel and HMC state.
    return checkpoint


def _sample_posterior(
    kernel: NUTS,
    checkpoint: Checkpoint,
    *,
    model_args: tuple[Any, ...],
    model_kwargs: Mapping[str, Any],
    checkpoint_every: int,
    checkpoint_path: Path | None,
    progress_bar: bool,
) -> az.InferenceData:
    """Continue from a complete warmup or a partial posterior checkpoint."""
    from numpyro.infer import MCMC

    metadata = checkpoint.metadata
    match checkpoint:
        case NUTSWarmupCheckpoint():
            completed = 0
        case NUTSCheckpoint():
            completed = checkpoint.idata["posterior"].sizes["draw"]
            # Reopening a completed run must neither sample nor rewrite its file.
            if completed >= metadata.num_samples_per_chain:
                return checkpoint.idata
        case _:
            assert_never(checkpoint)

    sampler = MCMC(
        kernel,
        num_warmup=metadata.num_warmup,
        num_samples=min(checkpoint_every, metadata.num_samples_per_chain - completed),
        num_chains=metadata.num_chains,
        chain_method=metadata.chain_method,
        progress_bar=progress_bar,
    )
    # A positive sample target and the completed-run return guarantee at least
    # one chunk. Each iteration leaves one complete, publishable posterior state.
    while True:
        sampler.num_samples = min(
            checkpoint_every, metadata.num_samples_per_chain - completed
        )
        # NumPyro's public continuation API preserves the saved position,
        # adaptation state and RNG stream without repeating warmup.
        sampler.post_warmup_state = checkpoint.last_state
        sampler.run(
            checkpoint.last_state.rng_key,
            *model_args,
            extra_fields=("potential_energy", "accept_prob", "num_steps"),
            init_params=None,
            **model_kwargs,
        )
        chunk_idata = az.from_numpyro(sampler, log_likelihood=False)
        match checkpoint:
            case NUTSWarmupCheckpoint():
                idata = chunk_idata
            case NUTSCheckpoint():
                idata = az.concat(checkpoint.idata, chunk_idata, dim="draw", inplace=False)
            case _:
                assert_never(checkpoint)
        checkpoint = NUTSCheckpoint(metadata, sampler.last_state, idata)
        if checkpoint_path is not None:
            _save_nuts_checkpoint(checkpoint, checkpoint_path)
        completed += sampler.num_samples
        if completed == metadata.num_samples_per_chain:
            return checkpoint.idata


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
    - ``init_values`` maps latent sample-site names to starting values in their
      declared support (constrained model space). NumPyro transforms these to
      its internal coordinates. The supplied values are shared across chains;
      omitted sites use NumPyro's ``init_to_uniform`` strategy.
    - ``init_params`` supplies a complete set of unconstrained latent starting
      positions to warmup initialization. For multiple chains, each array has
      leading dimension ``num_chains``; for one chain, omit that extra axis.
    - Both initialization arguments are optional and mutually exclusive.
      Omitting both uses NumPyro's default ``init_to_uniform`` strategy.
      On resume, the saved sampler state supplies the continuing position.
    - ``dense_mass=True`` adapts a full mass matrix during normal warmup.
      Checkpoints must use the same mass-matrix setting when resumed.
    """
    try:
        import numpyro
        from numpyro.infer import NUTS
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

    # The checkpoint variant owns the phase: no separate nullable posterior,
    # HMC state and draw counter need to be kept in agreement during resume.
    checkpoint: Checkpoint | None = None
    if checkpoint_path is not None and checkpoint_path.exists():
        checkpoint = _load_nuts_checkpoint(checkpoint_path)
        if checkpoint.metadata != metadata:
            raise ValueError(
                f"Checkpoint file {checkpoint_path} has incompatible metadata. "
                f"Expected {metadata}, found {checkpoint.metadata}."
            )
        checkpoint = checkpoint._replace(
            last_state=jax.tree.map(jnp.asarray, checkpoint.last_state)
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

    kernel = NUTS(model_fn, dense_mass=dense_mass, **kernel_kwargs)
    match checkpoint:
        case NUTSWarmupCheckpoint() | None:
            checkpoint = _run_warmup(
                kernel,
                metadata,
                checkpoint,
                init_params=prepared_init_params,
                model_args=model_args,
                model_kwargs=model_kwargs,
                checkpoint_every=checkpoint_every,
                checkpoint_path=checkpoint_path,
                progress_bar=progress_bar,
            )
            # Reuse the initialized kernel instead of tracing the model again.
            # Multi-chain vectorized MCMC initializes a batched transition;
            # warmup uses a single-chain kernel mapped externally, so that mode
            # still needs its own kernel initialized by NumPyro.
            if num_chains > 1 and chain_method == "vectorized":
                kernel = NUTS(model_fn, dense_mass=dense_mass, **kernel_kwargs)
        case NUTSCheckpoint():
            pass
        case _:
            assert_never(checkpoint)

    idata = _sample_posterior(
        kernel,
        checkpoint,
        model_args=model_args,
        model_kwargs=model_kwargs,
        checkpoint_every=checkpoint_every,
        checkpoint_path=checkpoint_path,
        progress_bar=progress_bar,
    )
    idata.attrs["backend"] = "numpyro"
    idata.attrs["chain_method"] = chain_method
    idata.attrs["num_chains"] = int(num_chains)
    idata.attrs["local_device_count"] = int(local_device_count)
    return idata
