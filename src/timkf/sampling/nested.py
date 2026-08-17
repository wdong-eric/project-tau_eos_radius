import math
import os
import tempfile
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, Literal, NamedTuple

import arviz as az
import jax
import jax.numpy as jnp
import numpyro
import tensorflow_probability.substrates.jax as tfp
from numpyro.handlers import reparam, seed, trace
from numpyro.infer import Predictive
from numpyro.infer.util import _guess_max_plate_nesting, _validate_model, log_density

try:
    from jaxns import Model, Prior
    from jaxns.nested_samplers.common.types import (
        LivePointCollection,
        NestedSamplerResults,
        NestedSamplerState,
        TerminationCondition,
        TerminationRegister,
    )
    from jaxns.public import DefaultNestedSampler
    from jaxns.utils import (
        load_pytree,
        load_results,
        resample,
        save_pytree,
        save_results,
    )
    from numpyro.contrib.nested_sampling import UniformReparam

except ImportError as exc:
    raise ImportError(
        "nested sampling module requires numpyro.contrib.nested_sampling and jaxns."
    ) from exc

tfpd = tfp.distributions


_CHECKPOINT_SCHEMA_VERSION = 2
_TERMINATION_DLOGZ = 4


class NSCheckpointMetadata(NamedTuple):
    schema_version: int
    seed: int
    phase: str
    param_names: list[str]
    u_ndims: int
    constructor_kwargs: dict[str, Any]
    termination_kwargs: dict[str, Any]
    num_live_points: int
    max_samples: int
    num_devices: int
    run_identity: str | None = None


class NSCheckpoint(NamedTuple):
    metadata: NSCheckpointMetadata
    live_point_collection: LivePointCollection
    state: NestedSamplerState
    termination_register: TerminationRegister
    termination_reason: int


class _NSExecutionContext(NamedTuple):
    model: Any
    reparam_model: Callable[..., Any]
    param_names: tuple[str, ...]
    base_names: tuple[str, ...]
    deterministics: tuple[str, ...]


def _default_nested_devices(devices: tuple[Any, ...] | None = None) -> tuple[Any, ...]:
    """Choose a stable default device set for jaxns.

    jaxns' sharded static nested sampler uses collectives across the provided devices.
    On CPU clusters those devices are often synthetic host devices created via XLA flags for other workflows, and sharding nested sampling across them can hang in CPU collectives. Prefer all visible GPUs when available, otherwise default to a single CPU device.
    """
    resolved_devices = tuple(jax.devices() if devices is None else devices)
    gpu_devices = tuple(
        device
        for device in resolved_devices
        if getattr(device, "platform", None) == "gpu"
    )
    if gpu_devices:
        return gpu_devices
    cpu_devices = tuple(
        device
        for device in resolved_devices
        if getattr(device, "platform", None) == "cpu"
    )
    if cpu_devices:
        return (cpu_devices[0],)
    return (resolved_devices[0],)


def _default_checkpoint_path(
    *, results_path: str | None, checkpoint_path: str | None
) -> Path:
    """Determine the checkpoint path based on results_path and checkpoint_path:
    - Use checkpoint_path if provided
    - Otherwise, if results_path is provided, use the same directory with name "nested_checkpoint.json"
    - Otherwise, use "nested_checkpoint.json" in the current directory
    """
    if checkpoint_path is not None:
        return Path(checkpoint_path)
    if results_path is not None:
        return Path(results_path).with_name("nested_checkpoint.json")
    return Path("nested_checkpoint.json")


def _save_nested_checkpoint(checkpoint: NSCheckpoint, checkpoint_path: Path) -> None:
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        prefix=f".{checkpoint_path.name}.",
        suffix=".tmp",
        dir=checkpoint_path.parent,
        delete=False,
    ) as tmp_file:
        tmp_path = Path(tmp_file.name)
    try:
        save_pytree(checkpoint, str(tmp_path))
        os.replace(tmp_path, checkpoint_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _save_nested_results(results: NestedSamplerResults, results_path: Path) -> None:
    results_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        prefix=f".{results_path.stem}.",
        suffix=".tmp.json",
        dir=results_path.parent,
        delete=False,
    ) as tmp_file:
        tmp_path = Path(tmp_file.name)
    try:
        save_results(results, str(tmp_path))
        os.replace(tmp_path, results_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def load_nested_checkpoint(
    checkpoint_path: str = "nested_checkpoint.json",
) -> NSCheckpoint:
    checkpoint = load_pytree(str(Path(checkpoint_path)))
    if not isinstance(checkpoint, NSCheckpoint):
        raise TypeError(
            f"Expected a NSCheckpoint at {checkpoint_path}, got {type(checkpoint)}."
        )
    return checkpoint


def _build_checkpoint_metadata(
    *,
    seed: int,
    phase: str,
    param_names: tuple[str, ...],
    u_ndims: int,
    constructor_kwargs: Mapping[str, Any],
    termination_kwargs: Mapping[str, Any],
    num_live_points: int,
    max_samples: int,
    num_devices: int,
    run_identity: str | None,
) -> NSCheckpointMetadata:
    constructor_config = dict(constructor_kwargs)
    constructor_config.pop("devices", None)
    constructor_config.pop("verbose", None)
    return NSCheckpointMetadata(
        schema_version=_CHECKPOINT_SCHEMA_VERSION,
        seed=seed,
        phase=phase,
        param_names=list(param_names),
        u_ndims=u_ndims,
        constructor_kwargs=constructor_config,
        termination_kwargs=dict(termination_kwargs),
        num_live_points=num_live_points,
        max_samples=max_samples,
        num_devices=num_devices,
        run_identity=run_identity,
    )


def _validate_checkpoint(
    checkpoint: NSCheckpoint, expected: NSCheckpointMetadata
) -> None:
    metadata = checkpoint.metadata
    if metadata.schema_version != _CHECKPOINT_SCHEMA_VERSION:
        raise ValueError(
            "Checkpoint schema version mismatch: "
            f"expected {_CHECKPOINT_SCHEMA_VERSION}, got {metadata.schema_version}."
        )
    if metadata.seed != expected.seed:
        raise ValueError(
            f"Incompatible checkpoint seed: expected {expected.seed}, got {metadata.seed}."
        )
    if metadata.param_names != expected.param_names:
        raise ValueError(
            "Incompatible checkpoint parameter names: "
            f"expected {expected.param_names}, got {metadata.param_names}."
        )
    if metadata.u_ndims != expected.u_ndims:
        raise ValueError(
            f"Incompatible checkpoint dimensionality: expected {expected.u_ndims}, got {metadata.u_ndims}."
        )
    saved_constructor_kwargs = dict(metadata.constructor_kwargs)
    saved_constructor_kwargs.pop("verbose", None)
    if saved_constructor_kwargs != expected.constructor_kwargs:
        raise ValueError(
            "Incompatible checkpoint constructor kwargs: "
            f"expected {expected.constructor_kwargs}, got {saved_constructor_kwargs}."
        )
    if metadata.termination_kwargs != expected.termination_kwargs:
        raise ValueError(
            "Incompatible checkpoint termination kwargs: "
            f"expected {expected.termination_kwargs}, got {metadata.termination_kwargs}."
        )
    if metadata.num_live_points != expected.num_live_points:
        raise ValueError(
            "Incompatible checkpoint live-point count: "
            f"expected {expected.num_live_points}, got {metadata.num_live_points}."
        )
    if metadata.max_samples != expected.max_samples:
        raise ValueError(
            "Incompatible checkpoint max_samples: "
            f"expected {expected.max_samples}, got {metadata.max_samples}."
        )
    if metadata.num_devices != expected.num_devices:
        raise ValueError(
            "Incompatible checkpoint device count: "
            f"expected {expected.num_devices}, got {metadata.num_devices}."
        )
    if (
        expected.run_identity is not None
        and metadata.run_identity != expected.run_identity
    ):
        raise ValueError(
            "Incompatible checkpoint run identity: "
            f"expected {expected.run_identity!r}, got {metadata.run_identity!r}."
        )


def _build_ns_execution_context_from_numpyro_model(
    model_fn: Callable[..., Any],
    *,
    model_args: tuple[Any, ...],
    model_kwargs: Mapping[str, Any],
    rng_key: jax.Array,
) -> _NSExecutionContext:
    # reparam the model so that latent sites have Uniform(0, 1) priors
    prototype_trace = trace(seed(model_fn, rng_key)).get_trace(
        *model_args, **model_kwargs
    )
    param_names = [
        site["name"]
        for site in prototype_trace.values()
        if site["type"] == "sample"
        and not site["is_observed"]
        and site["infer"].get("enumerate", "") != "parallel"
    ]
    deterministics = [
        site["name"]
        for site in prototype_trace.values()
        if site["type"] == "deterministic"
    ]
    reparam_model = reparam(
        model_fn, config={name: UniformReparam() for name in param_names}
    )

    # enable enumerate if needed
    has_enum = any(
        site["type"] == "sample" and site["infer"].get("enumerate", "") == "parallel"
        for site in prototype_trace.values()
    )
    if has_enum:
        from numpyro.contrib.funsor import enum
        from numpyro.contrib.funsor import log_density as log_density_

        max_plate_nesting = _guess_max_plate_nesting(prototype_trace)
        _validate_model(prototype_trace)
        reparam_model = enum(reparam_model, -max_plate_nesting - 1)
    else:
        log_density_ = log_density

    # Jaxns requires an explicit Python signature. NumPyro site names are not
    # necessarily valid identifiers (Discovery names contain '+'), so bridge
    # them through positional names that are safe in generated source.
    base_names = tuple(f"u{index}" for index in range(len(param_names)))
    local_dict: dict[str, Any] = {}
    loglik_fn_def = """def loglik_fn({}):\n
    \tparams = {{{}}}\n
    \treturn log_density_(reparam_model, model_args, model_kwargs, params)[0]
    """.format(
        ", ".join(base_names),
        ", ".join(
            f"{f'{name}_base'!r}: {base_name}"
            for name, base_name in zip(param_names, base_names)
        ),
    )
    exec(loglik_fn_def, locals(), local_dict)
    loglik_fn = local_dict["loglik_fn"]

    # use NestedSampler with identity prior chain
    def prior_model():
        params = []
        for name, base_name in zip(param_names, base_names):
            shape = prototype_trace[name]["fn"].shape()
            param = yield Prior(
                tfpd.Uniform(low=jnp.zeros(shape), high=jnp.ones(shape)),
                name=base_name,
            )
            params.append(param)
        return tuple(params)

    model = Model(prior_model=prior_model, log_likelihood=loglik_fn)
    return _NSExecutionContext(
        model=model,
        reparam_model=reparam_model,
        param_names=param_names,
        base_names=base_names,
        deterministics=deterministics,
    )


def _transform_results_samples(
    *,
    reparam_model,
    results: NestedSamplerResults,
    param_names: list,
    base_names: list,
    deterministics: list,
    rng_key: jax.Array,
    model_args: tuple[Any, ...],
    model_kwargs: Mapping[str, Any],
) -> NestedSamplerResults:
    """Transform base samples back to original domains.
    - Here we only transform the first valid num_samples samples. NB: the number of weighted samples obtained from jaxns is results.num_samples and only the first num_samples values of results.samples are valid.
    """
    # num_samples = results.total_num_samples
    samples = {
        f"{name}_base": results.samples[base_name]
        for name, base_name in zip(param_names, base_names)
    }
    predictive = Predictive(
        reparam_model,
        samples,
        return_sites=list(param_names) + list(deterministics),
    )
    samples = predictive(rng_key, *model_args, **model_kwargs)
    # replace base samples in jaxns results by transformed samples
    return results._replace(samples=samples)


def _run_chunk(
    *,
    nested_sampler: Any,
    live_point_collection: LivePointCollection,
    state: NestedSamplerState,
    termination_register: TerminationRegister,
    phase_stop_condition: TerminationCondition,
    sampler: Any,
    chunk_max_samples: int,
    mesh: Any,
) -> tuple[LivePointCollection, NestedSamplerState, TerminationRegister]:
    from jaxns.internals.mixed_precision import mp_policy
    from jaxns.nested_samplers.sharded.sharded_static import _main_ns_thread

    chunk_stop_condition = phase_stop_condition._replace(
        max_samples=jnp.asarray(chunk_max_samples, mp_policy.count_dtype)
    )
    live_point_collection, state, termination_register, _ = _main_ns_thread(
        mesh=mesh,
        live_point_collection=live_point_collection,
        state=state,
        termination_register=termination_register,
        termination_cond=chunk_stop_condition,
        sampler=sampler,
        num_discards_per_iteration=1,
        shell_fraction=nested_sampler.shell_fraction,
        verbose=nested_sampler.verbose,
    )
    return live_point_collection, state, termination_register


def _run_resumable_nested_sampler(
    *,
    default_ns: DefaultNestedSampler,
    seed: int,
    param_names: tuple[str, ...],
    constructor_kwargs: Mapping[str, Any],
    termination_kwargs: Mapping[str, Any],
    checkpoint_path: Path,
    checkpoint_every: int,
    run_identity: str | None,
) -> tuple[NestedSamplerState, int, bool]:
    from jaxns.internals.maps import create_mesh
    from jaxns.internals.mixed_precision import mp_policy
    from jaxns.nested_samplers.common.initialisation import (
        create_init_state,
        create_init_termination_register,
    )
    from jaxns.nested_samplers.common.termination import determine_termination
    from jaxns.nested_samplers.sharded.sharded_static import (
        _add_samples_to_state,
        _dynamic_posterior_refinement_iteration,
    )
    from jaxns.samplers.uniform_samplers import UniformSampler

    nested_sampler = default_ns.nested_sampler
    mesh = create_mesh(
        (len(nested_sampler.devices),), ("shard",), devices=nested_sampler.devices
    )
    checkpoint_metadata = _build_checkpoint_metadata(
        seed=seed,
        phase="initial_uniform"
        if nested_sampler.init_efficiency_threshold > 0.0
        else "main_nested_sampling",
        param_names=param_names,
        u_ndims=default_ns.model.U_ndims,
        constructor_kwargs=constructor_kwargs,
        termination_kwargs=termination_kwargs,
        num_live_points=int(nested_sampler.num_live_points),
        max_samples=int(nested_sampler.max_samples),
        num_devices=len(nested_sampler.devices),
        run_identity=run_identity,
    )

    resumed_from_checkpoint = False
    if checkpoint_path.exists():
        checkpoint = load_nested_checkpoint(str(checkpoint_path))
        _validate_checkpoint(checkpoint, checkpoint_metadata)
        phase = checkpoint.metadata.phase
        live_point_collection = checkpoint.live_point_collection
        state = checkpoint.state
        termination_register = checkpoint.termination_register
        termination_reason = int(checkpoint.termination_reason)
        resumed_from_checkpoint = True
        if default_ns.verbose:
            jax.debug.print(
                "Resumed from checkpoint at {path} with phase '{phase}' and {num_samples} samples used.",
                path=str(checkpoint_path),
                phase=phase,
                num_samples=int(termination_register.num_samples_used),
            )
    else:
        rng_sampling, _ = jax.random.split(jax.random.PRNGKey(seed))
        live_point_collection, state = create_init_state(
            key=rng_sampling,
            num_live_points=nested_sampler.num_live_points,
            max_samples=nested_sampler.max_samples,
            model=default_ns.model,
            mesh=mesh,
        )
        termination_register = create_init_termination_register()
        phase = checkpoint_metadata.phase
        termination_reason = 0
        if default_ns.verbose:
            jax.debug.print(
                "No checkpoint found at {path}. Starting nested sampling from scratch with phase '{phase}'.",
                path=str(checkpoint_path),
                phase=phase,
            )

    last_checkpoint_samples = int(termination_register.num_samples_used)
    warmup_stop_condition = TerminationCondition(
        efficiency_threshold=jnp.asarray(
            nested_sampler.init_efficiency_threshold, mp_policy.measure_dtype
        ),
        dlogZ=jnp.asarray(0.0, mp_policy.measure_dtype),
        max_samples=jnp.asarray(nested_sampler.max_samples, mp_policy.count_dtype),
    )
    effective_main_termination_kwargs = dict(termination_kwargs)
    effective_main_termination_kwargs.setdefault("dlogZ", 1e-4)
    if effective_main_termination_kwargs.get("max_samples") is None:
        effective_main_termination_kwargs["max_samples"] = nested_sampler.max_samples
    else:
        effective_main_termination_kwargs["max_samples"] = min(
            int(effective_main_termination_kwargs["max_samples"]),
            nested_sampler.max_samples,
        )
    main_stop_condition = TerminationCondition(**effective_main_termination_kwargs)
    if default_ns.verbose:
        jax.debug.print(
            "Running until termination condition: {term_cond}",
            term_cond=main_stop_condition,
        )

    while phase != "complete":
        progress_now = int(termination_register.num_samples_used)
        chunk_max_samples = min(
            progress_now + checkpoint_every, nested_sampler.max_samples
        )
        if phase == "initial_uniform":
            if default_ns.verbose:
                jax.debug.print(
                    "Phase: {phase}. Running uniform sampling until efficiency drops below {eff_threshold}.",
                    phase=phase,
                    eff_threshold=nested_sampler.init_efficiency_threshold,
                )
            live_point_collection, state, termination_register = _run_chunk(
                nested_sampler=nested_sampler,
                live_point_collection=live_point_collection,
                state=state,
                termination_register=termination_register,
                phase_stop_condition=warmup_stop_condition,
                sampler=UniformSampler(model=default_ns.model),
                chunk_max_samples=chunk_max_samples,
                mesh=mesh,
            )
            warmup_finished, _ = determine_termination(
                warmup_stop_condition, termination_register
            )
            if bool(warmup_finished):
                phase = "main_nested_sampling"
        else:
            live_point_collection, state, termination_register = _run_chunk(
                nested_sampler=nested_sampler,
                live_point_collection=live_point_collection,
                state=state,
                termination_register=termination_register,
                phase_stop_condition=main_stop_condition,
                sampler=nested_sampler.sampler,
                chunk_max_samples=chunk_max_samples,
                mesh=mesh,
            )
            main_run_finished, main_run_reason = determine_termination(
                main_stop_condition, termination_register
            )
            if bool(main_run_finished):
                termination_reason = int(main_run_reason)
                state = _add_samples_to_state(
                    sample_collection=live_point_collection,
                    state=state,
                    is_phantom=False,
                )
                if nested_sampler.num_dynamic_refinement_iterations > 0:

                    def body(i, body_state):
                        return _dynamic_posterior_refinement_iteration(
                            mesh=mesh,
                            state=body_state,
                            sampler=nested_sampler.sampler,
                            termination_register=termination_register,
                            refine_threshold=nested_sampler.refine_threshold,
                            num_live_points=nested_sampler.num_live_points,
                        )

                    state = jax.lax.fori_loop(
                        0, nested_sampler.num_dynamic_refinement_iterations, body, state
                    )
                phase = "complete"

        progress_after = int(termination_register.num_samples_used)
        if (
            progress_after - last_checkpoint_samples >= checkpoint_every
            or phase == "complete"
        ):
            _save_nested_checkpoint(
                NSCheckpoint(
                    metadata=checkpoint_metadata._replace(phase=phase),
                    live_point_collection=live_point_collection,
                    state=state,
                    termination_register=termination_register,
                    termination_reason=termination_reason,
                ),
                checkpoint_path,
            )
            if default_ns.verbose:
                jax.debug.print(
                    "Checkpoint saved at {path} after {num_samples} samples.",
                    path=str(checkpoint_path),
                    num_samples=progress_after,
                )
            last_checkpoint_samples = progress_after

    return state, termination_reason, resumed_from_checkpoint


def run_numpyro_model_nested(
    model_fn: Callable[..., Any],
    *,
    model_args: tuple[Any, ...] = (),
    model_kwargs: Mapping[str, Any] | None = None,
    num_samples: int | None = 1000,
    posterior_resample_count: int | Literal["ess"] | str | None = None,
    seed: int = 0,
    constructor_kwargs: Mapping[str, Any] | None = None,
    termination_kwargs: Mapping[str, Any] | None = None,
    results_path: str | None = "ns_results.json",
    checkpoint_path: str | None = None,
    checkpoint_every: int = 250,
    run_identity: str | None = None,
) -> az.InferenceData:
    """Run NumPyro's nested sampler on an existing NumPyro model."""
    numpyro.enable_x64()
    if checkpoint_every <= 0:
        raise ValueError(f"checkpoint_every must be > 0, got {checkpoint_every}.")
    if model_kwargs is None:
        model_kwargs = {}
    rng_key = jax.random.PRNGKey(seed)
    _, rng_predictive = jax.random.split(rng_key)
    execution_context = _build_ns_execution_context_from_numpyro_model(
        model_fn,
        model_args=model_args,
        model_kwargs=model_kwargs,
        rng_key=rng_key,
    )
    # set up jaxns DefaultNestedSampler
    constructor_kwargs = {} if constructor_kwargs is None else dict(constructor_kwargs)
    constructor_kwargs.setdefault("devices", _default_nested_devices())
    constructor_kwargs.setdefault("verbose", True)
    constructor_kwargs.setdefault("max_samples", 1e6)
    constructor_kwargs.setdefault("difficult_model", True)
    constructor_kwargs.setdefault(
        "num_live_points", execution_context.model.U_ndims * 25
    )
    termination_kwargs = {} if termination_kwargs is None else dict(termination_kwargs)
    termination_kwargs.setdefault("dlogZ", 1e-4)
    if constructor_kwargs["verbose"]:
        jax.debug.print(
            "Nested sampling constructor kwargs: {constructor_kwargs}",
            constructor_kwargs=constructor_kwargs,
        )
    default_ns = DefaultNestedSampler(
        model=execution_context.model,
        **constructor_kwargs,
    )

    checkpoint_file = _default_checkpoint_path(
        results_path=results_path, checkpoint_path=checkpoint_path
    )
    state, termination_reason, resumed_from_checkpoint = _run_resumable_nested_sampler(
        default_ns=default_ns,
        seed=seed,
        param_names=execution_context.param_names,
        constructor_kwargs=constructor_kwargs,
        termination_kwargs=termination_kwargs,
        checkpoint_path=checkpoint_file,
        checkpoint_every=checkpoint_every,
        run_identity=run_identity,
    )
    resolved_results_path = Path(results_path) if results_path is not None else None
    reuse_saved_results = (
        resolved_results_path is not None and resolved_results_path.exists()
    )
    if reuse_saved_results:
        results = load_nested_results(str(resolved_results_path))
    else:
        results = default_ns.to_results(
            termination_reason=termination_reason,
            state=state,
            trim=True,
        )
        # transform base samples back to original domains
        results = _transform_results_samples(
            reparam_model=execution_context.reparam_model,
            results=results,
            param_names=execution_context.param_names,
            base_names=execution_context.base_names,
            deterministics=execution_context.deterministics,
            rng_key=rng_predictive,
            model_args=model_args,
            model_kwargs=model_kwargs,
        )
    # Print summary of the result.
    default_ns.summary(results)
    # Save nested sampling results.
    # Note that the samples are weighted samples and not directly usable as posterior samples until we resample them.
    if resolved_results_path is not None and not reuse_saved_results:
        _save_nested_results(results, resolved_results_path)
    # Draw posterior samples by resampling from the weighted samples obtained from jaxns.
    resolved_posterior_resample_count, posterior_resample_count_source = (
        _resolve_posterior_resample_count(
            posterior_resample_count=posterior_resample_count,
            num_samples=num_samples,
            ess=results.ESS,
        )
    )
    samples = draw_from_nested_results(
        results,
        num_samples=resolved_posterior_resample_count,
        seed=seed + 1,
        group_by_chain=True,
    )
    # Convert samples to ArviZ InferenceData and attach metadata about the nested sampling run in the attrs.
    # Note that the samples here are resampled posterior samples, not the original weighted samples from jaxns results.
    idata = az.from_dict(posterior=samples)
    idata.attrs["backend"] = "numpyro_nested"
    idata.attrs["nested_checkpoint_path"] = str(checkpoint_file)
    # NetCDF attributes cannot use boolean dtype with h5netcdf engine,
    # store checkpoint-resume state as an integer flag instead.
    idata.attrs["nested_resumed_from_checkpoint"] = int(resumed_from_checkpoint)
    if results_path is not None:
        idata.attrs["nested_results_path"] = str(Path(results_path))
    idata.attrs["log_z_mean"] = float(results.log_Z_mean)
    idata.attrs["log_z_uncert"] = float(results.log_Z_uncert)
    idata.attrs["ess"] = float(results.ESS)
    idata.attrs["posterior_resample_count"] = int(resolved_posterior_resample_count)
    idata.attrs["posterior_resample_count_source"] = posterior_resample_count_source
    # jaxns stores H_mean with the opposite sign from the conventional
    # posterior information E_post[log L] - log Z.
    idata.attrs["information"] = -float(results.H_mean)
    idata.attrs["total_num_samples"] = int(results.total_num_samples)
    idata.attrs["total_num_likelihood_evaluations"] = int(
        results.total_num_likelihood_evaluations
    )
    termination_reason = int(results.termination_reason)
    idata.attrs["termination_reason"] = termination_reason
    idata.attrs["converged"] = int(bool(termination_reason & _TERMINATION_DLOGZ))
    if run_identity is not None:
        idata.attrs["run_identity"] = run_identity
    return idata


def _resolve_posterior_resample_count(
    *,
    posterior_resample_count: int | Literal["ess"] | str | None,
    num_samples: int | None,
    ess: Any,
) -> tuple[int, str]:
    if posterior_resample_count is None:
        if num_samples is None:
            raise ValueError(
                "Nested posterior resampling requires either num_samples or "
                "posterior_resample_count."
            )
        return _parse_positive_resample_count(num_samples), "num_samples"

    if isinstance(posterior_resample_count, str):
        value = posterior_resample_count.strip().lower()
        if value == "ess":
            ess_value = float(ess)
            if not math.isfinite(ess_value) or ess_value < 1.0:
                raise ValueError(
                    "Cannot use posterior_resample_count='ess' because nested ESS "
                    f"is not finite and at least 1: {ess_value}."
                )
            return round(ess_value), "ess"
        return _parse_positive_resample_count(value), "posterior_resample_count"

    return (
        _parse_positive_resample_count(posterior_resample_count),
        "posterior_resample_count",
    )


def _parse_positive_resample_count(value: int | str) -> int:
    if isinstance(value, bool):
        raise TypeError("posterior_resample_count must be a positive integer or 'ess'.")
    if isinstance(value, int):
        count = value
    elif isinstance(value, str):
        try:
            count = int(value)
        except ValueError as exc:
            raise ValueError(
                "posterior_resample_count must be a positive integer or 'ess'."
            ) from exc
    else:
        raise TypeError("posterior_resample_count must be a positive integer or 'ess'.")
    if count <= 0:
        raise ValueError("posterior_resample_count must be positive.")
    return count


def load_nested_results(results_path: str = "ns_results.json") -> NestedSamplerResults:
    """Load saved jaxns nested-sampler results. Wrapper around jaxns.utils.load_results."""
    path = Path(results_path)
    try:
        return load_results(str(path))
    except Exception as exc:
        raise ValueError(
            f"Could not read nested-sampler results at {path}; "
            "the file may be incomplete or corrupted."
        ) from exc


def draw_from_nested_results(
    nested_results: NestedSamplerResults,
    *,
    num_samples: int = 1000,
    seed: int = 0,
    group_by_chain: bool = True,
):
    """Draw equal-weight posterior samples from saved weighted nested results."""
    samples = resample(
        jax.random.PRNGKey(seed),
        nested_results.samples,
        nested_results.log_dp_mean,
        S=num_samples,
        replace=True,
    )
    if group_by_chain:
        samples = jax.tree.map(lambda x: x[None, ...], samples)
    return samples
