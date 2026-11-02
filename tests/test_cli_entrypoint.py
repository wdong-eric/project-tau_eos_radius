from dataclasses import dataclass, replace
from pathlib import Path

import pytest
from pydantic import ValidationError

from psrspin import cli
from psrspin import config as config_module
from psrspin.parameters import FixedParameterSpec


@dataclass(frozen=True)
class _Output:
    directory: Path

    def model_copy(self, *, update):
        return replace(self, **update)


@dataclass(frozen=True)
class _Config:
    output: _Output

    def model_copy(self, *, update):
        return replace(self, **update)


def test_cli_exposes_only_operational_run_overrides(capsys):
    with pytest.raises(SystemExit) as caught:
        cli.main(["run", "--help"])

    assert caught.value.code == 0
    help_text = capsys.readouterr().out
    assert "--output-directory" in help_text
    assert "--no-progress" in help_text
    assert "--ignore-first-days" in help_text
    assert "par/tim or Feather input" in help_text
    assert "--prior" not in help_text
    assert "--model" not in help_text


def test_cli_dispatches_the_resolved_config(monkeypatch, tmp_path):
    source = _Config(_Output(tmp_path / "original"))
    captured = {}

    monkeypatch.setattr(config_module, "load_run_config", lambda path: source)

    def fake_execute(config, *, progress_bar):
        captured["config"] = config
        captured["progress_bar"] = progress_bar

    monkeypatch.setattr(cli, "_execute", fake_execute)
    output = tmp_path / "override"
    result = cli.main(
        [
            "run",
            "ignored.toml",
            "--output-directory",
            str(output),
            "--no-progress",
        ]
    )

    assert result == 0
    assert captured["config"].output.directory == output.resolve()
    assert captured["progress_bar"] is False


@pytest.fixture(params=["partim", "feather"])
def time_cut_config_path(tmp_path, request):
    source = config_module.load_run_config(
        Path(__file__).parents[1] / "configs" / "psrspin.example.toml"
    )
    payload = source.model_dump()
    if request.param == "feather":
        payload["input"] = {"kind": "feather", "path": tmp_path / "source.feather"}
    else:
        payload["input"]["feather_path"] = tmp_path / "source.feather"
    payload["input"]["ignore_first_days"] = 12.5
    payload["output"]["directory"] = tmp_path / "original"
    config = config_module.RunConfig.model_validate(payload)
    path = tmp_path / "config.toml"
    path.write_text(config_module.resolved_config_toml(config))
    return path


@pytest.mark.parametrize(
    ("override", "expected_days"), [(None, 12.5), ("0", 0.0), ("230.5", 230.5)]
)
def test_cli_time_cut_override_preserves_or_replaces_saved_value(
    time_cut_config_path, monkeypatch, tmp_path, override, expected_days
):
    original = config_module.load_run_config(time_cut_config_path)
    captured = {}
    monkeypatch.setattr(
        cli, "_execute",
        lambda config, **kwargs: captured.update(config=config),
    )
    output = tmp_path / "override"
    arguments = [
        "run", str(time_cut_config_path), "--output-directory", str(output)
    ]
    if override is not None:
        arguments.extend(["--ignore-first-days", override])

    assert cli.main(arguments) == 0

    dispatched = captured["config"]
    assert isinstance(dispatched, config_module.RunConfig)
    assert type(dispatched.input) is type(original.input)
    assert dispatched.input.ignore_first_days == expected_days
    assert dispatched.input.model_dump(exclude={"ignore_first_days"}) == (
        original.input.model_dump(exclude={"ignore_first_days"})
    )
    assert dispatched.output.directory == output.resolve()
    assert config_module.load_run_config(time_cut_config_path) == original


@pytest.mark.parametrize("value", ["-1", "nan", "inf"])
def test_cli_time_cut_rejects_invalid_days_before_execution(
    time_cut_config_path, monkeypatch, value
):
    monkeypatch.setattr(
        cli, "_execute",
        lambda *args, **kwargs: pytest.fail("Invalid cutoff reached runtime execution"),
    )

    with pytest.raises(ValidationError, match="ignore_first_days"):
        cli.main(
            ["run", str(time_cut_config_path), f"--ignore-first-days={value}"]
        )


def test_cli_time_cut_requires_configured_input(time_cut_config_path, monkeypatch):
    source = config_module.load_run_config(time_cut_config_path)
    payload = source.model_dump()
    payload["input"] = None
    config = config_module.RunConfig.model_validate(payload)
    time_cut_config_path.write_text(config_module.resolved_config_toml(config))
    monkeypatch.setattr(
        cli, "_execute",
        lambda *args, **kwargs: pytest.fail("Missing input reached runtime execution"),
    )

    with pytest.raises(ValueError, match="requires a configured input"):
        cli.main(["run", str(time_cut_config_path), "--ignore-first-days", "0"])


def test_cli_dispatches_corner(monkeypatch, tmp_path):
    captured = {}

    def fake_plot_corner(run_directory, *, save_to, include_parameters):
        captured["run_directory"] = run_directory
        captured["save_to"] = save_to
        captured["include_parameters"] = include_parameters

    monkeypatch.setattr(cli, "_plot_corner", fake_plot_corner)
    run_directory = tmp_path / "run"
    output = tmp_path / "corner.png"

    result = cli.main(
        [
            "corner",
            str(run_directory),
            "--save-to",
            str(output),
            "--parameters",
            "tau",
            "ratio",
        ]
    )

    assert result == 0
    assert captured == {
        "run_directory": run_directory,
        "save_to": output,
        "include_parameters": ["tau", "ratio"],
    }


@pytest.fixture
def corner_run(tmp_path):
    import arviz as az
    import numpy as np

    source = config_module.load_run_config(
        Path(__file__).parents[1] / "configs" / "psrspin.example.toml"
    )
    declarations = dict(source.measurement.parameters)
    declarations["*_log10_ecorr"] = FixedParameterSpec(value=-7.0)
    config = source.model_copy(
        update={
            "input": config_module.FeatherConfig(
                kind="feather", path=tmp_path / "inputs/source.feather"
            ),
            "measurement": source.measurement.model_copy(
                update={"parameters": declarations}
            )
        }
    )
    (tmp_path / "resolved_config.toml").write_text(
        config_module.resolved_config_toml(config)
    )
    # Retain a small posterior subset to exercise both exact and patterned priors.
    # Fixed ECORR has no posterior variable, although its pattern is still saved.
    az.from_dict(
        posterior={
            "tau": np.linspace(1.0e4, 1.0e6, 100)[None, :],
            "J1234+5678_A_efac": np.linspace(0.8, 1.2, 100)[None, :],
            "J1234+5678_A_log10_t2equad": np.linspace(-8.0, -6.0, 100)[None, :],
            "J1234+5678_dmGP_gamma": np.linspace(2.0, 4.0, 100)[None, :],
        }
    ).to_netcdf(tmp_path / "samples.nc")
    return tmp_path


@pytest.mark.parametrize(
    "selection",
    [None, ["J1234+5678_A_efac"], ["J1234+5678_A_log10_t2equad", "tau"]],
)
def test_corner_resolves_saved_exact_and_patterned_priors_without_timing_input(
    corner_run, monkeypatch, selection
):
    import arviz as az

    from psrspin.inference import plots
    from psrspin.observations import SpinPulsar

    source = config_module.load_run_config(corner_run / "resolved_config.toml")
    original = source.model_dump()
    monkeypatch.setattr(config_module, "load_run_config", lambda path: source)
    captured = {}
    monkeypatch.setattr(plots, "make_cornerplot", lambda **kwargs: captured.update(kwargs))

    def unexpected_preprocessing(*args, **kwargs):
        pytest.fail("corner must resolve saved priors without loading timing input")

    monkeypatch.setattr(SpinPulsar, "from_partim", unexpected_preprocessing)
    monkeypatch.setattr(SpinPulsar, "from_feather", unexpected_preprocessing)
    cli._plot_corner(
        corner_run,
        save_to=corner_run / "corner.png",
        include_parameters=selection,
    )
    assert source.model_dump() == original

    supports = {
        "tau": (1.0e3, 1.0e8),
        "J1234+5678_A_efac": (0.1, 10.0),
        "J1234+5678_A_log10_t2equad": (-10.0, -3.0),
        "J1234+5678_dmGP_gamma": (0.0, 7.0),
    }
    scales = {
        "tau": "log",
        "J1234+5678_A_efac": "log",
        "J1234+5678_A_log10_t2equad": "linear",
        "J1234+5678_dmGP_gamma": "linear",
    }
    expected_names = (
        list(az.from_netcdf(corner_run / "samples.nc").posterior.data_vars)
        if selection is None
        else selection
    )
    assert list(captured["idata"].posterior.data_vars) == expected_names
    assert captured["prior_support"] == {name: supports[name] for name in expected_names}
    assert captured["prior_axis_scales"] == {name: scales[name] for name in expected_names}
    assert captured["out_path"] == corner_run / "corner.png"


@pytest.mark.parametrize(
    ("conflict", "message"),
    [(False, "no parameter pattern matches"), (True, "multiple parameter patterns match")],
)
def test_corner_rejects_uncovered_or_ambiguous_measurement_priors(
    corner_run, conflict, message
):
    path = corner_run / "resolved_config.toml"
    config = config_module.load_run_config(path)
    declarations = dict(config.measurement.parameters)
    if conflict:
        declarations["J1234+5678_A_efac"] = declarations["*_efac"]
    else:
        declarations.pop("*_efac")
    config = config.model_copy(
        update={
            "measurement": config.measurement.model_copy(
                update={"parameters": declarations}
            )
        }
    )
    path.write_text(config_module.resolved_config_toml(config))

    with pytest.raises(ValueError, match=message):
        cli._plot_corner(
            corner_run,
            save_to=corner_run / "corner.png",
            include_parameters=["J1234+5678_A_efac"],
        )


def test_corner_rejects_a_posterior_variable_declared_fixed(corner_run):
    path = corner_run / "resolved_config.toml"
    config = config_module.load_run_config(path)
    payload = config.model_dump()
    payload["parameters"]["tau"] = {"kind": "fixed", "value": 1.0e5}
    path.write_text(
        config_module.resolved_config_toml(config_module.RunConfig.model_validate(payload))
    )

    with pytest.raises(ValueError, match="posterior variable 'tau' is declared fixed"):
        cli._plot_corner(
            corner_run,
            save_to=corner_run / "corner.png",
            include_parameters=["tau"],
        )


def test_pyproject_registers_psrspin_as_the_sole_software_identity():
    import tomllib

    pyproject = tomllib.loads(Path("pyproject.toml").read_text())
    assert pyproject["project"]["name"] == "psrspin"
    assert pyproject["project"]["scripts"] == {"psrspin": "psrspin.cli:main"}
