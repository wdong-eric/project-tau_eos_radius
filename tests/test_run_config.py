import pytest
from pydantic import ValidationError

from psrspin.config import (
    BackendConfig,
    EcorrAllValuesSelectionConfig,
    EcorrValueSelectionConfig,
    FeatherConfig,
    MeasurementConfig,
    PartimInputConfig,
    RunConfig,
    SelectedFourierGPConfig,
    load_run_config,
    resolved_config_toml,
)
from psrspin.parameters import (
    FixedParameterSpec,
    LogUniformParameterSpec,
    UniformParameterSpec,
)


@pytest.mark.parametrize(
    "overrides",
    [
        {"name": "chromaticGP"},
        {"flag": " "},
        {"values": ()},
        {"values": ("A", "A")},
        {"values": (1,)},
        {"n_fourier_modes": 0},
    ],
)
def test_selected_fourier_config_rejects_ambiguous_or_invalid_components(overrides):
    payload = dict(name="systemGP", flag="group", values=("A",), n_fourier_modes=10)
    with pytest.raises(ValidationError):
        SelectedFourierGPConfig.model_validate({**payload, **overrides})


def test_selected_fourier_config_round_trip_and_duplicate_names(tmp_path):
    path = tmp_path / "run.toml"
    path.write_text(
        _toml()
        + """
[[linear_components.selected_fourier_gps]]
name = "lowBandGP"
flag = "B"
values = ["40CM", "uwl_40CM"]
n_fourier_modes = 20
"""
    )
    config = load_run_config(path)
    component = config.linear_components.selected_fourier_gps[0]
    assert component.values == ("40CM", "uwl_40CM")
    restored = RunConfig.model_validate(
        __import__("tomllib").loads(resolved_config_toml(config))
    )
    assert restored == config
    payload = config.model_dump()
    payload["linear_components"]["selected_fourier_gps"] *= 2
    with pytest.raises(ValidationError, match="names must be distinct"):
        RunConfig.model_validate(payload)


def _toml(*, parameter='"J1234+5678_A_efac"'):
    return f"""
schema_version = 3

[input]
kind = "partim"
timing_engine = "pint"
parfile = "data/source.par"
timfile = "data/source.tim"
feather_path = "prepared/source.feather"
allow_reduced_precision = true

[measurement]
selection_flag = "be"
equad_convention = "t2equad"
ecorr_selection = []

[physical]
kind = "two_component"

[physical.torque_noise]
covariance = [["Q_c", "0"], ["0", "0"]]

[linear_components]
n_dm_fourier_modes = 2
n_chromatic_fourier_modes = 0
n_achromatic_robustness_fourier_modes = 0

[parameters.tau]
kind = "log_uniform"
low = 1.0
high = 100.0

[parameters.Q_c]
kind = "log_uniform"
low = 1.0e-32
high = 1.0e-23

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

[measurement.parameters.{parameter}]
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
"""


@pytest.mark.parametrize("equad_convention", ["t2equad", "tnequad"])
def test_toml_v3_preserves_exact_names_and_resolves_relative_paths(
    tmp_path, equad_convention
):
    path = tmp_path / "config.toml"
    path.write_text(
        _toml().replace(
            'equad_convention = "t2equad"',
            f'equad_convention = "{equad_convention}"',
        )
    )

    config = load_run_config(path)

    assert isinstance(config.input, PartimInputConfig)
    assert config.input.parfile == (tmp_path / "data/source.par").resolve()
    assert config.input.timfile == (tmp_path / "data/source.tim").resolve()
    assert config.input.feather_path == (tmp_path / "prepared/source.feather").resolve()
    assert config.output.directory == (tmp_path / "results/run-a").resolve()
    assert config.measurement.equad_convention == equad_convention
    assert "J1234+5678_A_efac" in config.measurement.parameters
    assert config.parameters["tau"].kind == "log_uniform"

    round_trip = RunConfig.model_validate(
        __import__("tomllib").loads(resolved_config_toml(config))
    )
    assert round_trip == config


@pytest.mark.parametrize(
    ("section", "expected"),
    [
        pytest.param("", "jax", id="omitted"),
        pytest.param("\n[backend]\n", "jax", id="empty"),
        pytest.param('\n[backend]\nwhitening = "jax"\n', "jax", id="jax"),
        pytest.param(
            '\n[backend]\nwhitening = "rust_callback"\n',
            "rust_callback",
            id="rust_callback",
        ),
        pytest.param(
            '\n[backend]\nwhitening = "rust_ffi"\n', "rust_ffi", id="rust_ffi"
        ),
    ],
)
def test_whitening_backend_defaults_and_toml_round_trip(tmp_path, section, expected):
    path = tmp_path / "config.toml"
    path.write_text(_toml() + section)

    config = load_run_config(path)

    assert isinstance(config.backend, BackendConfig)
    assert config.backend.whitening == expected
    assert config.sampler.backend == "nuts"

    resolved_path = tmp_path / "resolved_config.toml"
    resolved_path.write_text(resolved_config_toml(config))
    resolved = __import__("tomllib").loads(resolved_path.read_text())
    assert resolved["backend"] == {"whitening": expected}
    assert resolved["sampler"]["backend"] == "nuts"
    assert load_run_config(resolved_path) == config


@pytest.mark.parametrize("value", ['"rust"', '"RUST_FFI"', '"nuts"', '""', "true", "1"])
def test_whitening_backend_rejects_invalid_choices(tmp_path, value):
    path = tmp_path / "config.toml"
    path.write_text(_toml() + f"\n[backend]\nwhitening = {value}\n")

    with pytest.raises(ValidationError, match=r"backend\.whitening") as error:
        load_run_config(path)

    assert error.value.errors()[0]["loc"] == ("backend", "whitening")
    assert error.value.errors()[0]["type"] == "literal_error"


@pytest.mark.parametrize("ignore_first_days", [None, 230.5])
def test_input_time_cut_is_preserved_in_resolved_toml(tmp_path, ignore_first_days):
    document = _toml()
    if ignore_first_days is not None:
        document = document.replace(
            "[input]", f"[input]\nignore_first_days = {ignore_first_days}"
        )
    path = tmp_path / "config.toml"
    path.write_text(document)

    config = load_run_config(path)
    expected_days = 0.0 if ignore_first_days is None else ignore_first_days
    assert config.input.ignore_first_days == expected_days

    resolved_path = tmp_path / "resolved_config.toml"
    resolved_path.write_text(resolved_config_toml(config))
    resolved = __import__("tomllib").loads(resolved_path.read_text())
    assert resolved["input"]["ignore_first_days"] == expected_days
    assert load_run_config(resolved_path) == config


@pytest.mark.parametrize("coordinates", [None, "phic_omgc_omgs", "phic_omgc_xsdlag"])
def test_state_coordinates_are_preserved_in_resolved_toml(tmp_path, coordinates):
    document = _toml()
    if coordinates is not None:
        document = document.replace(
            "[physical]", f'[physical]\nstate_coordinates = "{coordinates}"'
        )
    path = tmp_path / "config.toml"
    path.write_text(document)
    config = load_run_config(path)
    expected = "phic_omgc_omgs" if coordinates is None else coordinates
    assert config.physical.state_coordinates == expected

    resolved_path = tmp_path / "resolved_config.toml"
    resolved_path.write_text(resolved_config_toml(config))
    resolved = __import__("tomllib").loads(resolved_path.read_text())
    assert resolved["physical"]["state_coordinates"] == expected
    assert load_run_config(resolved_path) == config


def test_config_rejects_unknown_state_coordinates(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text(
        _toml().replace(
            "[physical]", '[physical]\nstate_coordinates = "phic_omgc_dlag"'
        )
    )
    with pytest.raises(ValidationError, match="state_coordinates"):
        load_run_config(path)


@pytest.mark.parametrize("value", ["-1.0", "nan", "inf"])
def test_input_time_cut_requires_finite_nonnegative_days(tmp_path, value):
    path = tmp_path / "config.toml"
    path.write_text(_toml().replace("[input]", f"[input]\nignore_first_days = {value}"))

    with pytest.raises(ValidationError, match="ignore_first_days") as error:
        load_run_config(path)

    assert error.value.errors()[0]["loc"] == ("input", "partim", "ignore_first_days")


def test_toml_without_input_is_valid_for_in_memory_assembly(tmp_path):
    document = _toml()
    document = (
        document[: document.index("[input]")]
        + document[document.index("[measurement]") :]
    )
    path = tmp_path / "synthetic.toml"
    path.write_text(document)

    config = load_run_config(path)

    assert config.input is None
    assert config.output.directory == (tmp_path / "results/run-a").resolve()


@pytest.mark.parametrize(
    "specification",
    [
        FixedParameterSpec(value=1.0),
        UniformParameterSpec(low=0.1, high=10.0),
        LogUniformParameterSpec(low=0.1, high=10.0),
    ],
)
@pytest.mark.parametrize("section", ["parameters", "measurement"])
def test_config_requires_raw_prior_kinds_and_serializes_constructor_defaults(
    specification, section
):
    payload = __import__("tomllib").loads(_toml())
    declarations = (
        payload["parameters"]
        if section == "parameters"
        else payload["measurement"]["parameters"]
    )
    name = "tau" if section == "parameters" else "J1234+5678_A_efac"
    declarations[name] = specification.model_dump(exclude={"kind"})

    with pytest.raises(ValidationError, match="union_tag_not_found") as error:
        RunConfig.model_validate(payload)
    expected_location = (
        ("parameters", name)
        if section == "parameters"
        else ("measurement", "parameters", name)
    )
    assert error.value.errors()[0]["loc"] == expected_location

    declarations[name] = specification
    config = RunConfig.model_validate(payload)
    resolved = __import__("tomllib").loads(resolved_config_toml(config))
    saved = (
        resolved["parameters"]
        if section == "parameters"
        else resolved["measurement"]["parameters"]
    )
    assert resolved["schema_version"] == 3
    assert saved[name] == specification.model_dump()
    assert RunConfig.model_validate(resolved) == config


def test_measurement_patterns_expand_in_name_order_and_survive_toml_round_trip():
    payload = __import__("tomllib").loads(_toml())
    declarations = {
        "*_efac": {"kind": "log_uniform", "low": 0.1, "high": 10.0},
        "J1234+5678_[AB]_log10_t2equad": {"kind": "fixed", "value": -7.0},
        "*_log10_ecorr": {"kind": "uniform", "low": -10.0, "high": -3.0},
    }
    payload["measurement"]["parameters"] = declarations
    config = RunConfig.model_validate(payload)

    names = (
        "J1234+5678_B_efac",
        "J1234+5678_be_A_log10_ecorr",
        "J1234+5678_A_efac",
        "J1234+5678_B_log10_t2equad",
        "J1234+5678_A_log10_t2equad",
        "J1234+5678_be_B_log10_ecorr",
    )
    specifications = config.measurement.parameter_specifications(names)

    assert tuple(specifications) == names
    assert (
        specifications[names[0]]
        == specifications[names[2]]
        == LogUniformParameterSpec(low=0.1, high=10.0)
    )
    assert (
        specifications[names[1]]
        == specifications[names[5]]
        == UniformParameterSpec(low=-10.0, high=-3.0)
    )
    assert (
        specifications[names[3]]
        == specifications[names[4]]
        == FixedParameterSpec(value=-7.0)
    )
    resolved = __import__("tomllib").loads(resolved_config_toml(config))

    assert resolved["measurement"]["parameters"] == declarations
    assert RunConfig.model_validate(resolved) == config
    specifications.pop(names[0])
    assert config.measurement.model_dump()["parameters"] == declarations


@pytest.mark.parametrize(
    ("patterns", "name", "message", "offending_key"),
    [
        (
            ("*_efac",),
            "J_be_A_log10_ecorr",
            "no parameter pattern matches",
            "J_be_A_log10_ecorr",
        ),
        (
            ("*_efac", "*_log10_ecorr"),
            "J_A_efac",
            "unused measurement parameter patterns",
            "*_log10_ecorr",
        ),
        (
            ("*_efac", "J_A_efac"),
            "J_A_efac",
            "multiple parameter patterns match",
            "J_A_efac",
        ),
    ],
)
def test_measurement_expansion_rejects_incomplete_or_ambiguous_declarations(
    patterns, name, message, offending_key
):
    config = MeasurementConfig(
        selection_flag="be",
        equad_convention="t2equad",
        ecorr_selection=(),
        parameters={pattern: {"kind": "fixed", "value": 1.0} for pattern in patterns},
    )
    with pytest.raises(ValueError, match=message) as error:
        config.parameter_specifications((name,))
    assert offending_key in str(error.value)


def test_feather_input_resolves_relative_path_and_round_trips(tmp_path):
    payload = __import__("tomllib").loads(_toml())
    payload["input"] = {
        "kind": "feather",
        "path": "data/timing.feather",
        "ignore_first_days": 12.5,
    }
    path = tmp_path / "run.toml"
    path.write_text(resolved_config_toml(RunConfig.model_validate(payload)))

    config = load_run_config(path)

    assert isinstance(config.input, FeatherConfig)
    assert config.input.path == (tmp_path / "data/timing.feather").resolve()
    assert config.input.ignore_first_days == 12.5
    path.write_text(resolved_config_toml(config))
    assert load_run_config(path) == config


@pytest.mark.parametrize("engine", ["pint", "tempo2"])
def test_partim_input_requires_an_explicit_timing_engine(engine):
    payload = __import__("tomllib").loads(_toml())
    payload["input"]["timing_engine"] = engine
    assert RunConfig.model_validate(payload).input.timing_engine == engine
    del payload["input"]["timing_engine"]
    with pytest.raises(ValidationError, match="timing_engine"):
        RunConfig.model_validate(payload)


@pytest.mark.parametrize(
    "source",
    [
        {"path": "timing.feather"},
        {"kind": "unknown", "path": "timing.feather"},
        {"kind": "feather", "path": "timing.feather", "parfile": "source.par"},
        {"kind": "feather", "path": "timing.feather", "allow_reduced_precision": True},
        {"kind": "feather", "path": "timing.feather", "ignore_first_days": -1.0},
        {
            "kind": "partim",
            "parfile": "source.par",
            "timfile": "source.tim",
            "timing_engine": "pint",
        },
    ],
)
def test_input_union_rejects_missing_tags_and_incompatible_fields(source):
    payload = __import__("tomllib").loads(_toml())
    payload["input"] = source

    with pytest.raises(ValidationError, match="input"):
        RunConfig.model_validate(payload)


@pytest.mark.parametrize("version", [1, 2, 4, 3.0, "3", True, None])
def test_run_schema_requires_integer_version_3(version):
    payload = __import__("tomllib").loads(_toml())
    payload["schema_version"] = version

    with pytest.raises(ValidationError, match="schema_version"):
        RunConfig.model_validate(payload)


def test_schema_rejects_unknown_keys_and_private_names(tmp_path):
    for replacement, message in (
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
    "specification",
    [
        FixedParameterSpec(value=0.0),
        LogUniformParameterSpec(low=1.0e-32, high=1.0e-23),
    ],
    ids=("fixed-zero-diffusion", "log-diffusion"),
)
def test_two_component_noise_declaration_survives_resolved_toml(specification):
    payload = __import__("tomllib").loads(_toml())
    payload["parameters"]["Q_c"] = specification.model_dump()

    config = RunConfig.model_validate(payload)
    resolved = __import__("tomllib").loads(resolved_config_toml(config))

    assert resolved["parameters"]["Q_c"] == specification.model_dump()
    assert RunConfig.model_validate(resolved) == config


@pytest.mark.parametrize("name", ["Q_total", "total_torque_power"])
@pytest.mark.parametrize(
    "specification",
    [
        UniformParameterSpec(low=1.0e-23, high=1.0e-22),
        LogUniformParameterSpec(low=1.0e-23, high=1.0e-22),
    ],
)
def test_covariance_parameters_preserve_base_prior_declarations(name, specification):
    payload = __import__("tomllib").loads(_toml())
    payload["parameters"]["ratio"] = FixedParameterSpec(value=0.25)
    payload["parameters"][name] = specification
    noise = payload["physical"]["torque_noise"]
    noise["covariance"] = [
        ["Q_c / (1 + ratio)**2", "0"],
        ["0", f"{name} - Q_c / (1 + ratio)**2"],
    ]

    config = RunConfig.model_validate(payload)
    resolved = __import__("tomllib").loads(resolved_config_toml(config))

    assert resolved["parameters"][name] == specification.model_dump()
    assert RunConfig.model_validate(resolved) == config


@pytest.mark.parametrize(
    "bounds",
    [
        None,
        {"lower": "Q_c"},
        {"upper": "1.0e-23"},
        {"lower": "Q_c", "upper": "1.0e-23"},
    ],
    ids=("omitted", "lower", "upper", "both"),
)
def test_sampling_bounds_round_trip_preserves_numeric_base_priors(bounds):
    payload = __import__("tomllib").loads(_toml())
    payload["parameters"]["Q_total"] = payload["parameters"]["Q_c"].copy()
    payload["physical"]["torque_noise"]["covariance"] = [
        ["Q_c", "0"],
        ["0", "Q_total - Q_c"],
    ]
    if bounds is not None:
        payload["sampler"]["reparameterization"] = {
            "parameter": "Q_total",
            **bounds,
        }

    config = RunConfig.model_validate(payload)
    resolved = __import__("tomllib").loads(resolved_config_toml(config))

    assert resolved["parameters"] == payload["parameters"]
    if bounds is None:
        assert "reparameterization" not in resolved["sampler"]
    else:
        assert resolved["sampler"]["reparameterization"] == {
            "parameter": "Q_total",
            **bounds,
        }
    assert RunConfig.model_validate(resolved) == config


def test_sampling_bounds_require_an_endpoint():
    payload = __import__("tomllib").loads(_toml())
    payload["sampler"]["reparameterization"] = {"parameter": "Q_c"}

    with pytest.raises(ValidationError, match="at least one of lower or upper"):
        RunConfig.model_validate(payload)


def test_covariance_accepts_nonlinear_parameter_dependence():
    payload = __import__("tomllib").loads(_toml())
    noise = payload["physical"]["torque_noise"]
    noise["covariance"] = [["Q_c**2", "0"], ["0", "0"]]

    config = RunConfig.model_validate(payload)
    assert config.physical.torque_noise.covariance == (
        ("Q_c**2", "0"),
        ("0", "0"),
    )


@pytest.mark.parametrize(
    "covariance, message",
    [
        ([["Q_c", "Q_c"], ["0", "Q_c"]], "must be symmetric"),
        (
            [["Q_c", "cross_power"], ["cross_power", "Q_c"]],
            "missing explicit parameters=.*cross_power",
        ),
    ],
    ids=("asymmetric", "undeclared-symbol"),
)
def test_covariance_requires_symmetry_and_declared_symbols(covariance, message):
    payload = __import__("tomllib").loads(_toml())
    payload["physical"]["torque_noise"]["covariance"] = covariance

    with pytest.raises(ValidationError, match=message):
        RunConfig.model_validate(payload)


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
    ("initial_delta_lag", "declarations", "message"),
    [
        (
            "explicit_parameter",
            {"initial_lag_variance_multiplier": FixedParameterSpec(value=100.0)},
            "initial_lag_variance_multiplier requires",
        ),
        (
            "stationary_marginalized",
            {"initial_lag_variance_multiplier": FixedParameterSpec(value=100.0)},
            "initial_lag_variance_multiplier requires",
        ),
        (
            "scaled_stationary_marginalized",
            {},
            "missing explicit parameters=.*initial_lag_variance_multiplier",
        ),
        (
            "scaled_stationary_marginalized",
            {
                "initial_lag_variance_multiplier": FixedParameterSpec(value=100.0),
                "delta_lag_0": FixedParameterSpec(value=0.0),
            },
            "declared marginalized parameters=.*delta_lag_0",
        ),
    ],
    ids=(
        "explicit-forbids",
        "stationary-forbids",
        "scaled-requires",
        "scaled-forbids-lag",
    ),
)
def test_initial_lag_mode_owns_multiplier_declaration(
    initial_delta_lag, declarations, message
):
    payload = __import__("tomllib").loads(_toml())
    payload["physical"]["initial_delta_lag"] = initial_delta_lag
    if initial_delta_lag != "explicit_parameter":
        payload["parameters"].pop("delta_lag_0")
    payload["parameters"].update(declarations)

    with pytest.raises(ValidationError, match=message):
        RunConfig.model_validate(payload)


@pytest.mark.parametrize(
    "specification",
    [
        FixedParameterSpec(value=100.0),
        LogUniformParameterSpec(low=1.0, high=1.0e4),
    ],
    ids=("fixed", "sampled"),
)
def test_scaled_initial_lag_mode_and_prior_survive_resolved_toml(specification):
    payload = __import__("tomllib").loads(_toml())
    payload["physical"]["initial_delta_lag"] = "scaled_stationary_marginalized"
    payload["parameters"].pop("delta_lag_0")
    payload["parameters"]["initial_lag_variance_multiplier"] = specification
    config = RunConfig.model_validate(payload)

    resolved = __import__("tomllib").loads(resolved_config_toml(config))

    assert resolved["physical"]["initial_delta_lag"] == "scaled_stationary_marginalized"
    assert (
        resolved["parameters"]["initial_lag_variance_multiplier"]
        == specification.model_dump()
    )
    assert "delta_lag_0" not in resolved["parameters"]
    assert RunConfig.model_validate(resolved) == config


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


@pytest.mark.parametrize(
    "name", ["ephem", "include_bipm", "bipm_version", "planets", "backend_flag"]
)
def test_schema_rejects_removed_pint_overrides(name):
    payload = __import__("tomllib").loads(_toml())
    payload["input"][name] = "obsolete"
    with pytest.raises(ValidationError) as error:
        RunConfig.model_validate(payload)
    assert ("input", "partim", name) in {item["loc"] for item in error.value.errors()}


@pytest.mark.parametrize("value", [None, "", " ", 4, True])
def test_measurement_selection_requires_an_exact_nonblank_string(value):
    payload = __import__("tomllib").loads(_toml())
    payload["measurement"]["selection_flag"] = value
    with pytest.raises(ValidationError, match="selection_flag"):
        RunConfig.model_validate(payload)


def test_measurement_selection_is_required_and_preserves_exact_text():
    payload = __import__("tomllib").loads(_toml())
    del payload["measurement"]["selection_flag"]
    with pytest.raises(ValidationError, match="selection_flag"):
        RunConfig.model_validate(payload)
    payload["measurement"]["selection_flag"] = " Group "
    assert RunConfig.model_validate(payload).measurement.selection_flag == " Group "


def test_ecorr_selections_parse_as_variants_and_preserve_exact_text(tmp_path):
    document = _toml().replace(
        "ecorr_selection = []",
        '''[[measurement.ecorr_selection]]
kind = "all_values"
flag = "f"

[[measurement.ecorr_selection]]
kind = "value"
flag = "fe"
value = "all"

[[measurement.ecorr_selection]]
kind = "value"
flag = " Group "
value = " UWL "''',
    )
    path = tmp_path / "config.toml"
    path.write_text(document)

    config = load_run_config(path)
    assert config.measurement.ecorr_selection == (
        EcorrAllValuesSelectionConfig(kind="all_values", flag="f"),
        EcorrValueSelectionConfig(kind="value", flag="fe", value="all"),
        EcorrValueSelectionConfig(kind="value", flag=" Group ", value=" UWL "),
    )

    resolved_path = tmp_path / "resolved.toml"
    resolved_path.write_text(resolved_config_toml(config))
    assert load_run_config(resolved_path) == config


def test_ecorr_selection_requires_an_explicit_list_and_preserves_empty():
    payload = __import__("tomllib").loads(_toml())
    config = RunConfig.model_validate(payload)
    assert config.measurement.ecorr_selection == ()
    resolved = __import__("tomllib").loads(resolved_config_toml(config))
    assert resolved["measurement"]["ecorr_selection"] == []
    assert RunConfig.model_validate(resolved) == config

    del payload["measurement"]["ecorr_selection"]
    with pytest.raises(ValidationError) as error:
        RunConfig.model_validate(payload)
    assert error.value.errors()[0]["loc"] == ("measurement", "ecorr_selection")
    assert error.value.errors()[0]["type"] == "missing"


@pytest.mark.parametrize(
    ("selection", "error_type"),
    [
        ({"flag": "f", "value": "A"}, "union_tag_not_found"),
        ({"kind": "all", "flag": "f"}, "union_tag_invalid"),
        ({"kind": "value", "flag": "f"}, "missing"),
        ({"kind": "value", "value": "A"}, "missing"),
        ({"kind": "all_values"}, "missing"),
        ({"kind": "all_values", "flag": "f", "value": "A"}, "extra_forbidden"),
    ],
)
def test_ecorr_selection_rejects_incomplete_or_contradictory_variants(
    selection, error_type
):
    payload = __import__("tomllib").loads(_toml())
    payload["measurement"]["ecorr_selection"] = [selection]
    with pytest.raises(ValidationError) as error:
        RunConfig.model_validate(payload)
    details = error.value.errors()[0]
    assert details["loc"][:3] == ("measurement", "ecorr_selection", 0)
    assert details["type"] == error_type


@pytest.mark.parametrize(
    ("kind", "field"),
    [("value", "flag"), ("value", "value"), ("all_values", "flag")],
)
@pytest.mark.parametrize("invalid", [None, "", " \t", 4, True])
def test_ecorr_selection_rejects_blank_or_nonstring_identifiers(kind, field, invalid):
    selection = {"kind": kind, "flag": "f"}
    if kind == "value":
        selection["value"] = "A"
    selection[field] = invalid
    payload = __import__("tomllib").loads(_toml())
    payload["measurement"]["ecorr_selection"] = [selection]
    with pytest.raises(ValidationError, match=field):
        RunConfig.model_validate(payload)


def test_schema_rejects_invalid_prior_and_sampler_bounds(tmp_path):
    for replacement, message in (
        (("low = 1.0", "low = 0.0"), "low > 0"),
        (("target_accept = 0.9", "target_accept = 1.0"), "less_than"),
    ):
        path = tmp_path / f"bad-{message}.toml"
        path.write_text(_toml().replace(*replacement))
        with pytest.raises(ValidationError, match=message):
            load_run_config(path)


def test_schema_rejects_scalar_type_coercion_and_accepts_large_seeds(tmp_path):
    for replacement in (
        ("low = 1.0\n", "low = false\n"),
        ("seed = 4", 'seed = "4"'),
        ("allow_reduced_precision = true", 'allow_reduced_precision = "true"'),
    ):
        path = tmp_path / "coercion.toml"
        path.write_text(_toml().replace(*replacement))
        with pytest.raises(ValidationError):
            load_run_config(path)

    large_seed = 2**63 - 2
    accepted = tmp_path / "large-seed.toml"
    accepted.write_text(_toml().replace("seed = 4", f"seed = {large_seed}"))
    assert load_run_config(accepted).sampler.seed == large_seed

    payload = __import__("tomllib").loads(_toml())
    payload["sampler"] = {
        "backend": "jaxns",
        "seed": large_seed,
        "posterior_samples": 20,
        "root_alloc_degree_per_dim": 16,
        "dlogz": 0.1,
        "checkpoint_every_s": 10.0,
    }
    assert RunConfig.model_validate(payload).sampler.seed == large_seed


def test_inline_timing_prior_accepts_labeled_unit_bearing_spd_covariance():
    base = RunConfig.model_validate(
        __import__("tomllib").loads(
            _toml()
            + """
[linear_components.timing]
mode = "gaussian_marginalized"
labels = ["A1", "DMX_0001"]
units = ["s / lsec", "s / (pc / cm3)"]
covariance = [[2.0, 0.5], [0.5, 1.0]]
"""
        )
    )
    assert base.linear_components.timing.labels == ("A1", "DMX_0001")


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
[linear_components.timing]
mode = "gaussian_marginalized"
labels = ["A1", "DMX_0001"]
units = ["s / lsec", "s / (pc / cm3)"]
covariance = [[2.0, 0.5], [0.5, 1.0]]
"""
        )
    )

    payload = base.model_dump()
    payload["linear_components"]["timing"]["covariance"] = covariance
    with pytest.raises(ValidationError, match=message):
        RunConfig.model_validate(payload)


@pytest.mark.parametrize(
    "timing",
    (
        None,
        {"mode": "improper_flat_marginalized"},
        {
            "mode": "gaussian_marginalized",
            "labels": ["A1", "DMX_0001"],
            "units": ["s / lsec", "s / (pc / cm3)"],
            "covariance": [[2.0, 0.5], [0.5, 1.0]],
        },
    ),
    ids=("default-flat", "explicit-flat", "gaussian"),
)
def test_timing_mode_is_explicit_in_resolved_toml_and_round_trips(timing):
    payload = __import__("tomllib").loads(_toml())
    if timing is not None:
        payload["linear_components"]["timing"] = timing
    config = RunConfig.model_validate(payload)

    resolved = __import__("tomllib").loads(resolved_config_toml(config))
    expected_mode = "improper_flat_marginalized" if timing is None else timing["mode"]
    assert resolved["linear_components"]["timing"]["mode"] == expected_mode
    assert "timing_prior" not in resolved["linear_components"]
    assert RunConfig.model_validate(resolved) == config


@pytest.mark.parametrize(
    "timing",
    (
        {},
        {"mode": "unknown"},
        {"mode": "gaussian_marginalized"},
        {"mode": "improper_flat_marginalized", "covariance": [[1.0]]},
    ),
    ids=(
        "missing-mode",
        "unknown-mode",
        "missing-gaussian-prior",
        "prior-in-flat-mode",
    ),
)
def test_timing_mode_requires_an_unambiguous_prior_contract(timing):
    payload = __import__("tomllib").loads(_toml())
    payload["linear_components"]["timing"] = timing

    with pytest.raises(ValidationError, match="timing"):
        RunConfig.model_validate(payload)
