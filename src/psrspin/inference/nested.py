"""Native JAXNS sampling, checkpoint continuation, and posterior resampling."""

import logging
from pathlib import Path
from typing import Literal

import arviz as az
import jax
from jaxns.core import NestedSampler
from jaxns.depth_condition import DepthCondition
from jaxns.model import Model
from jaxns.results import NestedSamplerResults
from jaxns.state import State

from psrspin.io import atomic_destination

logger = logging.getLogger(__name__)


def run_jaxns_model(
    model: Model,
    posterior_samples: int,
    *,
    root_alloc_degree_per_dim: int,
    allocation_target: Literal["uniform", "evidence_improving", "posterior_improving"],
    dlogz: float,
    logz_uncertainty: float,
    seed: int,
    output_dir: Path,
    checkpoint_every_s: float,
    progress_bar: bool = True,
) -> az.InferenceData:
    """Return equal-weight posterior draws and a summary of native JAXNS results.

    Reuse ``output_dir / "ns_results.pkl"`` when present; otherwise run or
    resume from ``output_dir / "nested_checkpoint"`` and publish the weighted
    results atomically. The directory is assumed to belong to this model and
    sampling configuration. ``posterior_samples`` controls resampling only.

    ArviZ attributes carry scalar evidence and sampling diagnostics for the
    caller's reports. ``converged`` compares the native result with the supplied
    uncertainty target; it does not certify scientific accuracy. The caller
    writes the returned object to NetCDF and publishes shared report files.

    Schematic example, with ``settings`` containing the sampler keyword values::

        idata = run_jaxns_model(model, 1000, output_dir=Path("run"), **settings)
        idata.posterior.sizes["draw"]
        # 1000
    """
    results_path = output_dir / "ns_results.pkl"
    checkpoint_dir = output_dir / "nested_checkpoint"
    if results_path.exists():
        logger.info(
            "jaxns results already exist at %s; loading them for this run", results_path
        )
        results = load_nested_results(results_path)
    else:
        state = _run_jaxns_model(
            model,
            root_alloc_degree_per_dim=root_alloc_degree_per_dim,
            allocation_target=allocation_target,
            dlogz=dlogz,
            logz_uncertainty=logz_uncertainty,
            seed=seed,
            checkpoint_dir=checkpoint_dir,
            checkpoint_every_s=checkpoint_every_s,
            progress_bar=progress_bar,
        )
        results = state.to_result().trim()
        with atomic_destination(results_path) as temporary:
            results.save(str(temporary))
            logger.info("saved jaxns results to %s", results_path)
    samples = draw_from_nested_results(
        results, num_samples=posterior_samples, seed=seed + 1
    )
    idata = az.from_dict(posterior=samples)
    idata.attrs["backend"] = "jaxns"
    idata.attrs["log_z_mean"] = float(results.log_Z_mean)
    idata.attrs["log_z_uncert"] = float(results.log_Z_uncert)
    idata.attrs["ess"] = float(results.ess)
    idata.attrs["information"] = float(results.H_mean)
    idata.attrs["total_num_samples"] = int(results.total_num_samples)
    idata.attrs["total_num_likelihood_evaluations"] = int(
        results.total_num_likelihood_evaluations
    )
    idata.attrs["termination_reason"] = int(results.termination_reason)
    converged = bool(
        int(results.termination_reason) == 0
        and idata.attrs["log_z_uncert"] <= logz_uncertainty
    )
    idata.attrs["converged"] = int(converged)
    return idata


def _run_jaxns_model(
    model: Model,
    *,
    root_alloc_degree_per_dim: int,
    allocation_target: Literal["uniform", "evidence_improving", "posterior_improving"],
    dlogz: float,
    logz_uncertainty: float,
    seed: int,
    checkpoint_dir: Path,
    checkpoint_every_s: float,
    progress_bar: bool = True,
) -> State:
    """Run or resume a native model to a classic log-evidence uncertainty goal.

    The initial root population is ``root_alloc_degree_per_dim`` times the
    model's sampled dimension. ``dlogz`` controls sampling depth through a
    remaining-evidence fraction; ``logz_uncertainty`` is the outer precision
    target. Native sample buffers may grow without a finite sample ceiling.

    JAXNS owns checkpoint publication and continuation in ``checkpoint_dir``.
    ``checkpoint_every_s`` is a minimum interval between periodic checkpoints
    at completed depth boundaries. A valid checkpoint restores its model and
    random stream; the caller must supply compatible sampling settings.

    Schematic example with sampler keyword values in ``settings``::

        state = _run_jaxns_model(model, checkpoint_dir=Path("checkpoints"), **settings)
        results = state.to_result().trim()

    The immediate return is native state. Weighted-result saving and ArviZ
    conversion are performed by the caller.
    """
    sampler = NestedSampler(
        model=model,
        root_allocation_degree=root_alloc_degree_per_dim * model.U_ndims(),
        depth_condition=DepthCondition(dlogZ=dlogz),
        allocation_target=allocation_target,
        unlimited_samples=True,
        verbose=progress_bar,
    )

    def precision_goal(state: State) -> bool:
        return bool(state.expected_log_Z_uncert <= logz_uncertainty)

    return sampler.run_until_goal(
        goal_cond=precision_goal,
        key=jax.random.PRNGKey(seed),
        checkpoint_dir=checkpoint_dir,
        checkpoint_cadence=checkpoint_every_s,
    )


def load_nested_results(
    results_path: str | Path = "ns_results.pkl",
) -> NestedSamplerResults:
    """Load native weighted results from a JAXNS v3 pickle file.

    The loaded object must be ``NestedSamplerResults``. Native file and pickle
    errors propagate. Loading does not resume sampling or resample weights.

    Schematic example with an existing results file::

        results = load_nested_results("ns_results.pkl")
        samples = draw_from_nested_results(results, num_samples=1000)
    """
    path = Path(results_path)
    results = NestedSamplerResults.load(str(path))
    if not isinstance(results, NestedSamplerResults):
        raise TypeError(
            f"Expected a NestedSamplerResults at {path}, got {type(results)}."
        )
    return results


def draw_from_nested_results(
    nested_results: NestedSamplerResults,
    *,
    num_samples: int = 1000,
    seed: int = 0,
    group_by_chain: bool = True,
) -> dict[str, jax.Array]:
    """Resample weighted results into a dictionary of physical parameter draws.

    Sampling uses replacement and ``seed`` determines the random draw. The
    requested count is independent of the number of nested samples and their
    effective sample size. ``group_by_chain`` prepends one axis for ArviZ; it
    does not create independent nested-sampling chains.

    Schematic example for a scalar parameter named ``Q_xitot``::

        samples = draw_from_nested_results(results, num_samples=1000)
        samples["Q_xitot"].shape
        # (1, 1000)
    """
    samples = nested_results.resample(
        num_samples, key=jax.random.PRNGKey(seed), replace=True
    ).X_samples.to_dict()

    if group_by_chain:
        samples = jax.tree.map(lambda x: x[None, ...], samples)
    return samples
