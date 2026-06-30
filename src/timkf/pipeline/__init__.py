from __future__ import annotations

from importlib import import_module
from typing import Any

_EXPORTS = {
    "AnalysisRunner": (".analysis_core", "AnalysisRunner"),
    "PipelineCLI": (".cli", "PipelineCLI"),
    "canonicalize_prior_name": (".prior_handling", "canonicalize_prior_name"),
    "load_prior_dict_from_config": (".prior_handling", "load_prior_dict_from_config"),
    "persist_priors_to_config": (".prior_handling", "persist_priors_to_config"),
    "create_prior_specs": (".prior_handling", "create_prior_specs"),
    "get_fixed_param_items": (".prior_handling", "get_fixed_param_items"),
    "get_sampled_param_names": (".prior_handling", "get_sampled_param_names"),
    "make_numpyro_model_fn": (".prior_handling", "make_numpyro_model_fn"),
    "parse_prior_section": (".prior_handling", "parse_prior_section"),
    "sample_initial_values": (".prior_handling", "sample_initial_values"),
    "build_two_component_dm_transform_fn": (
        ".prior_handling",
        "build_two_component_dm_transform_fn",
    ),
    "build_two_component_phase_transform_fn": (
        ".prior_handling",
        "build_two_component_phase_transform_fn",
    ),
    "build_one_component_strn_transform_fn": (
        ".prior_handling",
        "build_one_component_strn_transform_fn",
    ),
    "build_one_component_wtn_transform_fn": (
        ".prior_handling",
        "build_one_component_wtn_transform_fn",
    ),
    "expand_noise_priors_by_system": (".prior_handling", "expand_noise_priors_by_system"),
    "PulsarDataLoader": (".data_loader", "PulsarDataLoader"),
    "NarrowbandTOAPayload": (".toa_proproc.narrowband", "NarrowbandTOAPayload"),
    "WidebandTOAPayload": (".toa_proproc.wideband", "WidebandTOAPayload"),
    "normalize_system_tag": (".toa_proproc.toa_preprocessing", "normalize_system_tag"),
    "SbatchResult": (".slurm", "SbatchResult"),
    "render_sbatch_script": (".slurm", "render_sbatch_script"),
    "sbatch_temp_job_on_ozstar": (".slurm", "sbatch_temp_job_on_ozstar"),
}

__all__ = list(_EXPORTS)


def __getattr__(name: str) -> Any:
    try:
        module_name, attr_name = _EXPORTS[name]
    except KeyError as exc:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from exc

    value = getattr(import_module(module_name, __name__), attr_name)
    globals()[name] = value
    return value
