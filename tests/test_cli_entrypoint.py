from dataclasses import dataclass, replace
from pathlib import Path

import pytest

from psrspin import cli
from psrspin import config as config_module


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
    assert "PINT-backed" in help_text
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


def test_pyproject_registers_psrspin_as_the_sole_software_identity():
    import tomllib

    pyproject = tomllib.loads(Path("pyproject.toml").read_text())
    assert pyproject["project"]["name"] == "psrspin"
    assert pyproject["project"]["scripts"] == {"psrspin": "psrspin.cli:main"}
