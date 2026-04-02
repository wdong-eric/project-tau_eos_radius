from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Mapping

import arviz as az
import jax
from jaxns.nested_samplers.common.types import NestedSamplerResults


def run_numpyro_model_nested(
    model_fn: Callable[..., Any],
    *,
    model_args: tuple[Any, ...] = (),
    model_kwargs: Mapping[str, Any] | None = None,
    num_samples: int = 1000,
    seed: int = 0,
    constructor_kwargs: Mapping[str, Any] | None = None,
    termination_kwargs: Mapping[str, Any] | None = None,
    results_path: str | None = "ns_results.json",
) -> az.InferenceData:
    """Run NumPyro's nested sampler on an existing NumPyro model."""
    try:
        import numpyro
        from numpyro.contrib.nested_sampling import NestedSampler
        from jaxns.utils import save_results
    except ImportError as exc:
        raise ImportError(
            "numpyro nested sampling requires numpyro.contrib.nested_sampling and jaxns."
        ) from exc

    numpyro.enable_x64()
    if model_kwargs is None:
        model_kwargs = {}
    constructor_kwargs = {} if constructor_kwargs is None else dict(constructor_kwargs)
    constructor_kwargs.setdefault("verbose", True)
    constructor_kwargs.setdefault("max_samples", 100000)
    # more robust default settings
    constructor_kwargs.setdefault("difficult_model", True)
    termination_kwargs = {} if termination_kwargs is None else dict(termination_kwargs)

    ns = NestedSampler(
        model_fn,
        constructor_kwargs=constructor_kwargs,
        termination_kwargs=termination_kwargs,
    )
    ns.run(jax.random.PRNGKey(seed), *model_args, **model_kwargs)
    ns.print_summary()
    results = getattr(ns, "_results", None)
    if results_path is not None and results is not None:
        resolved = Path(results_path)
        resolved.parent.mkdir(parents=True, exist_ok=True)
        save_results(results, str(resolved))
    samples = ns.get_samples(
        jax.random.PRNGKey(seed + 1),
        num_samples=num_samples,
        group_by_chain=True,
    )
    idata = az.from_dict(posterior=samples)
    idata.attrs["backend"] = "numpyro_nested"
    if results_path is not None and results is not None:
        idata.attrs["nested_results_path"] = str(Path(results_path))
    if results is not None:
        idata.attrs["log_z_mean"] = float(results.log_Z_mean)
        idata.attrs["log_z_uncert"] = float(results.log_Z_uncert)
        idata.attrs["ess"] = float(results.ESS)
        idata.attrs["information"] = float(results.H_mean)
        idata.attrs["total_num_samples"] = int(results.total_num_samples)
        idata.attrs["total_num_likelihood_evaluations"] = int(
            results.total_num_likelihood_evaluations
        )
    return idata


def load_nested_results(results_path: str = "ns_results.json") -> NestedSamplerResults:
    """Load saved raw nested-sampler results from disk."""
    from jaxns.utils import load_results

    return load_results(str(Path(results_path)))


def draw_from_nested_results(
    nested_results: NestedSamplerResults,
    *,
    num_samples: int = 1000,
    seed: int = 0,
    group_by_chain: bool = True,
):
    """Draw equal-weight posterior samples from saved weighted nested results."""
    from jaxns.utils import resample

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
