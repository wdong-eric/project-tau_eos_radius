from pathlib import Path

import pytest
from pydantic import ValidationError

from psrspin.config import RunConfig, load_run_config, resolved_config_toml


def _toml(*, parameter='"J1234+5678_A_efac"'):
    return f"""
schema_version = 1

[input]
parfile = "data/source.par"
timfile = "data/source.tim"
ephem = "builtin"
include_bipm = false
bipm_version = false
planets = false
backend_flag = "be"
allow_reduced_precision = true

[measurement]
equad_convention = "t2equad"
ecorr_convention = "enterprise_false_singletons"

[physical]
kind = "two_component"

[linear_components]
n_dm_fourier_modes = 2
n_chromatic_fourier_modes = 0
n_achromatic_robustness_fourier_modes = 0

[parameters.tau]
kind = "log_uniform"
low = 1.0
high = 100.0

[parameters.delta_phic_0]
kind = "fixed"
value = 0.0

[parameters.delta_omgc_0]
kind = "fixed"
value = 0.0

[parameters.delta_omgc_dot]
kind = "fixed"
value = 0.0

[parameters.delta_lag_0]
kind = "fixed"
value = 0.0

[parameters.{parameter}]
kind = "fixed"
value = 1.0

[sampler]
backend = "nuts"
seed = 4
num_warmup = 10
num_samples_per_chain = 20
num_chains = 1
chain_method = "sequential"
target_accept = 0.9
checkpoint_every = 5

[output]
directory = "results/run-a"
""".replace("bipm_version = false\n", "")


def test_toml_v1_preserves_exact_names_and_resolves_relative_paths(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text(_toml())

    config = load_run_config(path)

    assert config.input.parfile == (tmp_path / "data/source.par").resolve()
    assert config.output.directory == (tmp_path / "results/run-a").resolve()
    assert "J1234+5678_A_efac" in config.parameters
    assert config.parameter_specifications()["tau"].kind == "log_uniform"

    round_trip = RunConfig.model_validate(__import__("tomllib").loads(resolved_config_toml(config)))
    assert round_trip == config


def test_toml_without_input_is_valid_for_in_memory_assembly(tmp_path):
    document = _toml()
    document = document[: document.index("[input]")] + document[
        document.index("[measurement]") :
    ]
    path = tmp_path / "synthetic.toml"
    path.write_text(document)

    config = load_run_config(path)

    assert config.input is None
    assert config.output.directory == (tmp_path / "results/run-a").resolve()


def test_schema_rejects_removed_input_kind_selector():
    payload = __import__("tomllib").loads(_toml())
    payload["input"] = {"kind": "feather", "path": "data/timing.feather"}

    with pytest.raises(ValidationError) as error:
        RunConfig.model_validate(payload)

    assert ("input", "kind") in {item["loc"] for item in error.value.errors()}


def test_schema_rejects_wrong_version_unknown_keys_and_private_names(tmp_path):
    for replacement, message in (
        (("schema_version = 1", "schema_version = 2"), "schema_version"),
        (("[physical]", "unknown = 1\n[physical]"), "extra_forbidden"),
        (("parameters.tau", "parameters.__psrspin_private"), "invalid public"),
    ):
        path = tmp_path / f"{message}.toml"
        path.write_text(_toml().replace(*replacement))
        with pytest.raises(ValidationError, match=message):
            load_run_config(path)


def test_schema_rejects_legacy_low_rank_section():
    payload = __import__("tomllib").loads(
        _toml().replace("[linear_components]", "[low_rank]")
    )

    with pytest.raises(ValidationError) as error:
        RunConfig.model_validate(payload)

    locations = {item["loc"] for item in error.value.errors()}
    assert ("linear_components",) in locations
    assert ("low_rank",) in locations


def test_schema_rejects_legacy_fourier_component_count_names():
    payload = __import__("tomllib").loads(
        _toml().replace("n_dm_fourier_modes", "dm_fourier_components")
    )

    with pytest.raises(ValidationError) as error:
        RunConfig.model_validate(payload)

    locations = {item["loc"] for item in error.value.errors()}
    assert ("linear_components", "n_dm_fourier_modes") in locations
    assert ("linear_components", "dm_fourier_components") in locations


@pytest.mark.parametrize(
    ("physical_update", "removed_parameters", "message"),
    (
        ({}, ("delta_lag_0",), "missing explicit parameters=.*delta_lag_0"),
        (
            {"initial_delta_lag": "stationary_marginalized"},
            (),
            "declared marginalized parameters=.*delta_lag_0",
        ),
        (
            {},
            ("delta_phic_0", "delta_omgc_0", "delta_omgc_dot"),
            "missing explicit parameters=.*delta_omgc_0.*delta_omgc_dot.*delta_phic_0",
        ),
        (
            {"phase_spin_spindown": "improper_flat_marginalized"},
            (),
            "declared marginalized parameters=.*delta_omgc_0.*delta_omgc_dot.*delta_phic_0",
        ),
    ),
)
def test_physical_modes_require_explicit_and_forbid_marginalized_parameters(
    physical_update, removed_parameters, message
):
    payload = __import__("tomllib").loads(_toml())
    payload["physical"].update(physical_update)
    for name in removed_parameters:
        payload["parameters"].pop(name)

    with pytest.raises(ValidationError, match=message):
        RunConfig.model_validate(payload)


@pytest.mark.parametrize(
    "name",
    (
        "n_dm_fourier_modes",
        "n_chromatic_fourier_modes",
        "n_achromatic_robustness_fourier_modes",
    ),
)
@pytest.mark.parametrize("value", (-1, True, 1.5))
def test_linear_component_counts_are_nonnegative_strict_integers(name, value):
    payload = __import__("tomllib").loads(_toml())
    payload["linear_components"][name] = value

    with pytest.raises(ValidationError):
        RunConfig.model_validate(payload)


def test_schema_requires_explicit_pint_clock_pairing(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text(
        _toml().replace(
            "include_bipm = false",
            'include_bipm = true\nbipm_version = "BIPM2023"',
        )
    )
    assert load_run_config(path).input.bipm_version == "BIPM2023"

    path.write_text(_toml().replace("include_bipm = false", "include_bipm = true"))
    with pytest.raises(ValidationError, match="bipm_version"):
        load_run_config(path)


def test_schema_rejects_invalid_prior_and_sampler_bounds(tmp_path):
    for replacement, message in (
        (("low = 1.0", "low = 0.0"), "low > 0"),
        (("target_accept = 0.9", "target_accept = 1.0"), "less_than"),
    ):
        path = tmp_path / f"bad-{message}.toml"
        path.write_text(_toml().replace(*replacement))
        with pytest.raises(ValidationError, match=message):
            load_run_config(path)


def test_jaxns_sample_capacity_must_hold_its_live_points():
    payload = __import__("tomllib").loads(_toml())
    payload["sampler"] = {
        "backend": "jaxns",
        "seed": 4,
        "posterior_samples": 20,
        "num_live_points": 16,
        "max_samples": 15,
        "dlogz": 0.1,
        "checkpoint_every": 10,
    }

    with pytest.raises(ValidationError, match="at least num_live_points"):
        RunConfig.model_validate(payload)


def test_schema_rejects_scalar_type_coercion_and_unbounded_seeds(tmp_path):
    for replacement in (
        ("low = 1.0", "low = false"),
        ("seed = 4", 'seed = "4"'),
        ("include_bipm = false", 'include_bipm = "false"'),
        ("seed = 4", f"seed = {2**63 - 1}"),
    ):
        path = tmp_path / "coercion.toml"
        path.write_text(_toml().replace(*replacement))
        with pytest.raises(ValidationError):
            load_run_config(path)

    maximum_seed = 2**63 - 2
    accepted = tmp_path / "maximum-seed.toml"
    accepted.write_text(_toml().replace("seed = 4", f"seed = {maximum_seed}"))
    assert load_run_config(accepted).sampler.seed == maximum_seed

    payload = __import__("tomllib").loads(_toml())
    payload["sampler"] = {
        "backend": "jaxns",
        "seed": maximum_seed,
        "posterior_samples": 20,
        "num_live_points": 16,
        "max_samples": 100,
        "dlogz": 0.1,
        "checkpoint_every": 10,
    }
    assert RunConfig.model_validate(payload).sampler.seed == maximum_seed


def test_inline_timing_prior_accepts_labeled_unit_bearing_spd_covariance():
    base = RunConfig.model_validate(
        __import__("tomllib").loads(
            _toml()
            + """
[linear_components.timing_prior]
labels = ["A1", "DMX_0001"]
units = ["s / lsec", "s / (pc / cm3)"]
covariance = [[2.0, 0.5], [0.5, 1.0]]
"""
        )
    )
    assert base.linear_components.timing_prior.labels == ("A1", "DMX_0001")


@pytest.mark.parametrize(
    ("covariance", "message"),
    (
        ([[1.0]], "must match its labels"),
        ([[1.0, 0.5], [0.25, 1.0]], "must be symmetric"),
        ([[1.0, 2.0], [2.0, 1.0]], "must be SPD"),
        ([[1.0, 0.0], [0.0, float("nan")]], "finite number"),
    ),
)
def test_timing_prior_config_owns_covariance_validation(covariance, message):
    base = RunConfig.model_validate(
        __import__("tomllib").loads(
            _toml()
            + """
[linear_components.timing_prior]
labels = ["A1", "DMX_0001"]
units = ["s / lsec", "s / (pc / cm3)"]
covariance = [[2.0, 0.5], [0.5, 1.0]]
"""
        )
    )

    payload = base.model_dump()
    payload["linear_components"]["timing_prior"]["covariance"] = covariance
    with pytest.raises(ValidationError, match=message):
        RunConfig.model_validate(payload)
