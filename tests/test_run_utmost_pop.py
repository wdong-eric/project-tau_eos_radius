from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

import pytest

import scripts.run_utmost_pop as run_utmost_pop
import scripts.slurm_pipe as slurm_pipe


def _touch(path: Path, text: str = ""):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _make_target(data_root: Path, name: str):
    _touch(data_root / name / f"{name}.par")
    _touch(data_root / name / f"{name}.tim")


def _make_glitching_target(data_root: Path, name: str):
    _touch(data_root / name / f"{name}.par", text="GLEP_1 60000\n")
    _touch(data_root / name / f"{name}.tim")


@pytest.mark.parametrize(
    "script_path",
    [
        "scripts/run_utmost_pop.py",
        "scripts/slurm_pipe.py",
        "scripts/run_single_model.py",
    ],
)
def test_scripts_run_directly_without_pythonpath(script_path: str):
    repo_root = Path(__file__).resolve().parents[1]
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)

    result = subprocess.run(
        [sys.executable, script_path, "--help"],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    "script_path",
    [
        "scripts/run_utmost_pop.py",
        "scripts/slurm_pipe.py",
    ],
)
def test_submitter_scripts_do_not_import_inference_stack_for_help(script_path: str):
    repo_root = Path(__file__).resolve().parents[1]
    code = """
import builtins
import runpy
import sys

script = sys.argv[1]
real_import = builtins.__import__
blocked = ("arviz", "jax", "jaxlib", "numpy", "numpyro")

def fake_import(name, *args, **kwargs):
    if name in blocked or name.startswith(tuple(prefix + "." for prefix in blocked)):
        package = name.split(".")[0]
        raise ModuleNotFoundError(f"No module named {package!r}", name=package)
    return real_import(name, *args, **kwargs)

builtins.__import__ = fake_import
sys.argv = [script, "--help"]
runpy.run_path(script, run_name="__main__")
"""

    result = subprocess.run(
        [sys.executable, "-c", code, script_path],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr


def test_discover_targets_uses_utmost_directory_layout(tmp_path: Path):
    data_root = tmp_path / "utmost"
    out_root = tmp_path / "out"
    _make_target(data_root, "J2145")
    _make_target(data_root, "J0437")
    _touch(data_root / "notes" / "README.txt")

    targets = run_utmost_pop.discover_targets(
        data_root=data_root,
        out_root=out_root,
        model="strn1c",
    )

    assert [target.name for target in targets] == ["J0437", "J2145"]
    assert targets[0].parfile == data_root / "J0437" / "J0437.par"
    assert targets[0].timfile == data_root / "J0437" / "J0437.tim"
    assert targets[0].out_directory == out_root / "strn1c" / "J0437"
    assert targets[0].tag == "J0437_strn1c"


def test_discover_targets_skips_glitching_pulsars_by_default(tmp_path: Path):
    data_root = tmp_path / "utmost"
    out_root = tmp_path / "out"
    _make_target(data_root, "J0437")
    _make_glitching_target(data_root, "J2145")
    skipped_glitching = []

    targets = run_utmost_pop.discover_targets(
        data_root=data_root,
        out_root=out_root,
        model="strn1c",
        skipped_glitching=skipped_glitching,
    )

    assert [target.name for target in targets] == ["J0437"]
    assert skipped_glitching == ["J2145"]


def test_discover_targets_skips_requested_glitching_pulsar(tmp_path: Path):
    data_root = tmp_path / "utmost"
    out_root = tmp_path / "out"
    _make_target(data_root, "J0437")
    _make_glitching_target(data_root, "J2145")
    skipped_glitching = []

    targets = run_utmost_pop.discover_targets(
        data_root=data_root,
        out_root=out_root,
        model="strn1c",
        requested_targets=["J0437", "J2145"],
        skipped_glitching=skipped_glitching,
    )

    assert [target.name for target in targets] == ["J0437"]
    assert skipped_glitching == ["J2145"]


def test_discover_targets_rejects_when_all_requested_targets_are_glitching(
    tmp_path: Path,
):
    data_root = tmp_path / "utmost"
    _make_glitching_target(data_root, "J2145")

    with pytest.raises(ValueError, match="No non-glitching"):
        run_utmost_pop.discover_targets(
            data_root=data_root,
            out_root=tmp_path / "out",
            model="strn1c",
            requested_targets=["J2145"],
        )


def test_discover_targets_validates_requested_subset(tmp_path: Path):
    data_root = tmp_path / "utmost"
    _make_target(data_root, "J2145")

    with pytest.raises(FileNotFoundError, match="J0437"):
        run_utmost_pop.discover_targets(
            data_root=data_root,
            out_root=tmp_path / "out",
            model="strn1c",
            requested_targets=["J2145", "J0437"],
        )


def test_run_utmost_pop_resolves_per_target_submit_config(tmp_path: Path):
    data_root = tmp_path / "utmost"
    out_root = tmp_path / "out"
    _make_target(data_root, "J2145")

    args = run_utmost_pop.parse_args(
        [
            "--data_root",
            str(data_root),
            "--out_root",
            str(out_root),
            "--target",
            "J2145",
            "--time",
            "00:30:00",
            "--cpus_per_task",
            "2",
            "--mem_per_cpu",
            "1G",
            "--numeric_impl",
            "jax",
            "--num_warmup",
            "5",
            "--num_samples",
            "10",
            "--num_chains",
            "2",
            "--seed",
            "0",
            "--dry_run",
        ]
    )

    configs, skipped_glitching, skipped_completed = run_utmost_pop.resolve_submit_configs(args)
    (cfg,) = configs
    cmd = slurm_pipe.build_analysis_command(cfg)

    assert skipped_glitching == []
    assert skipped_completed == []
    assert cfg.parfile == str(data_root / "J2145" / "J2145.par")
    assert cfg.timfile == str(data_root / "J2145" / "J2145.tim")
    assert cfg.out_directory == str(out_root / "strn1c" / "J2145")
    assert cfg.tag == "J2145_strn1c"
    assert cfg.model == "strn1c"
    assert cfg.data_mode == "nb"
    assert cfg.dm_process is None
    assert cfg.python_script == "scripts/run_single_model.py"
    assert "--model strn1c" in cmd
    assert "--data_mode nb" in cmd
    assert "--dm_process" not in cmd


@pytest.mark.parametrize("model_name", ["wtn1c", "strn2c"])
def test_run_utmost_pop_forwards_canonical_model_name(
    tmp_path: Path,
    model_name: str,
):
    data_root = tmp_path / "utmost"
    out_root = tmp_path / "out"
    _make_target(data_root, "J2145")

    args = run_utmost_pop.parse_args(
        [
            "--data_root",
            str(data_root),
            "--out_root",
            str(out_root),
            "--target",
            "J2145",
            "--model",
            model_name,
            "--time",
            "00:30:00",
            "--cpus_per_task",
            "2",
            "--mem_per_cpu",
            "1G",
            "--numeric_impl",
            "jax",
            "--num_warmup",
            "5",
            "--num_samples",
            "10",
            "--num_chains",
            "2",
            "--seed",
            "0",
            "--dry_run",
        ]
    )

    configs, skipped_glitching, skipped_completed = run_utmost_pop.resolve_submit_configs(args)
    (cfg,) = configs
    cmd = slurm_pipe.build_analysis_command(cfg)

    assert skipped_glitching == []
    assert skipped_completed == []
    assert cfg.out_directory == str(out_root / model_name / "J2145")
    assert cfg.tag == f"J2145_{model_name}"
    assert cfg.model == model_name
    assert f"--model {model_name}" in cmd


def test_run_utmost_pop_forwards_apptainer_options(tmp_path: Path):
    data_root = tmp_path / "utmost"
    out_root = tmp_path / "out"
    _make_target(data_root, "J2145")

    args = run_utmost_pop.parse_args(
        [
            "--data_root",
            str(data_root),
            "--out_root",
            str(out_root),
            "--target",
            "J2145",
            "--time",
            "00:30:00",
            "--cpus_per_task",
            "2",
            "--mem_per_cpu",
            "1G",
            "--numeric_impl",
            "jax",
            "--num_warmup",
            "5",
            "--num_samples",
            "10",
            "--num_chains",
            "2",
            "--seed",
            "0",
            "--apptainer_image",
            "/fred/oz022/wdong/tau_eos_radius/containers/timing_env.sif",
            "--apptainer_bind",
            "/fred/oz022:/fred/oz022",
            "--apptainer_nv",
            "--dry_run",
        ]
    )

    configs, _skipped_glitching, _skipped_completed = run_utmost_pop.resolve_submit_configs(args)
    (cfg,) = configs
    cmd = slurm_pipe.build_analysis_command(cfg)

    assert cfg.apptainer_image.endswith("timing_env.sif")
    assert cfg.apptainer_bind == ["/fred/oz022:/fred/oz022"]
    assert cfg.apptainer_nv is True
    assert cmd.startswith("apptainer exec --cleanenv --nv")


def test_skip_completed_skips_non_empty_samples_nc(tmp_path: Path):
    data_root = tmp_path / "utmost"
    out_root = tmp_path / "out"
    _make_target(data_root, "J0437")
    _make_target(data_root, "J2145")
    _touch(out_root / "strn1c" / "J0437" / "samples.nc", text="done")

    args = run_utmost_pop.parse_args(
        [
            "--data_root",
            str(data_root),
            "--out_root",
            str(out_root),
            "--time",
            "00:30:00",
            "--cpus_per_task",
            "1",
            "--mem_per_cpu",
            "1G",
            "--numeric_impl",
            "jax",
            "--num_warmup",
            "5",
            "--num_samples",
            "10",
            "--num_chains",
            "1",
            "--seed",
            "0",
            "--skip_completed",
            "--dry_run",
        ]
    )

    configs, skipped_glitching, skipped_completed = run_utmost_pop.resolve_submit_configs(args)

    assert skipped_glitching == []
    assert skipped_completed == ["J0437"]
    assert [cfg.tag for cfg in configs] == ["J2145_strn1c"]


def test_skip_completed_keeps_targets_without_samples_nc(tmp_path: Path):
    data_root = tmp_path / "utmost"
    out_root = tmp_path / "out"
    _make_target(data_root, "J0437")

    args = run_utmost_pop.parse_args(
        [
            "--data_root",
            str(data_root),
            "--out_root",
            str(out_root),
            "--time",
            "00:30:00",
            "--cpus_per_task",
            "1",
            "--mem_per_cpu",
            "1G",
            "--numeric_impl",
            "jax",
            "--num_warmup",
            "5",
            "--num_samples",
            "10",
            "--num_chains",
            "1",
            "--seed",
            "0",
            "--skip_completed",
            "--dry_run",
        ]
    )

    configs, _skipped_glitching, skipped_completed = run_utmost_pop.resolve_submit_configs(args)

    assert skipped_completed == []
    assert [cfg.tag for cfg in configs] == ["J0437_strn1c"]


def test_skip_completed_treats_zero_byte_samples_nc_as_unfinished(tmp_path: Path):
    data_root = tmp_path / "utmost"
    out_root = tmp_path / "out"
    _make_target(data_root, "J0437")
    _touch(out_root / "strn1c" / "J0437" / "samples.nc")

    args = run_utmost_pop.parse_args(
        [
            "--data_root",
            str(data_root),
            "--out_root",
            str(out_root),
            "--time",
            "00:30:00",
            "--cpus_per_task",
            "1",
            "--mem_per_cpu",
            "1G",
            "--numeric_impl",
            "jax",
            "--num_warmup",
            "5",
            "--num_samples",
            "10",
            "--num_chains",
            "1",
            "--seed",
            "0",
            "--skip_completed",
            "--dry_run",
        ]
    )

    configs, _skipped_glitching, skipped_completed = run_utmost_pop.resolve_submit_configs(args)

    assert skipped_completed == []
    assert [cfg.tag for cfg in configs] == ["J0437_strn1c"]


def test_completed_targets_are_not_skipped_without_flag(tmp_path: Path):
    data_root = tmp_path / "utmost"
    out_root = tmp_path / "out"
    _make_target(data_root, "J0437")
    _touch(out_root / "strn1c" / "J0437" / "samples.nc", text="done")

    args = run_utmost_pop.parse_args(
        [
            "--data_root",
            str(data_root),
            "--out_root",
            str(out_root),
            "--time",
            "00:30:00",
            "--cpus_per_task",
            "1",
            "--mem_per_cpu",
            "1G",
            "--numeric_impl",
            "jax",
            "--num_warmup",
            "5",
            "--num_samples",
            "10",
            "--num_chains",
            "1",
            "--seed",
            "0",
            "--dry_run",
        ]
    )

    configs, _skipped_glitching, skipped_completed = run_utmost_pop.resolve_submit_configs(args)

    assert skipped_completed == []
    assert [cfg.tag for cfg in configs] == ["J0437_strn1c"]


def test_main_reports_skipped_completed_targets(tmp_path: Path, capsys):
    data_root = tmp_path / "utmost"
    out_root = tmp_path / "out"
    _make_target(data_root, "J0437")
    _make_target(data_root, "J2145")
    _touch(out_root / "strn1c" / "J0437" / "samples.nc", text="done")

    run_utmost_pop.main(
        [
            "--data_root",
            str(data_root),
            "--out_root",
            str(out_root),
            "--time",
            "00:30:00",
            "--cpus_per_task",
            "1",
            "--mem_per_cpu",
            "1G",
            "--numeric_impl",
            "jax",
            "--num_warmup",
            "5",
            "--num_samples",
            "10",
            "--num_chains",
            "1",
            "--seed",
            "0",
            "--skip_completed",
            "--dry_run",
        ]
    )

    out = capsys.readouterr().out
    assert "Prepared 1 UTMOST job" in out
    assert "Skipped completed target(s): J0437" in out


def test_main_reports_skipped_glitching_targets(tmp_path: Path, capsys):
    data_root = tmp_path / "utmost"
    out_root = tmp_path / "out"
    _make_target(data_root, "J0437")
    _make_glitching_target(data_root, "J2145")

    run_utmost_pop.main(
        [
            "--data_root",
            str(data_root),
            "--out_root",
            str(out_root),
            "--target",
            "J0437",
            "--target",
            "J2145",
            "--time",
            "00:30:00",
            "--cpus_per_task",
            "1",
            "--mem_per_cpu",
            "1G",
            "--numeric_impl",
            "jax",
            "--num_warmup",
            "5",
            "--num_samples",
            "10",
            "--num_chains",
            "1",
            "--seed",
            "0",
            "--dry_run",
        ]
    )

    out = capsys.readouterr().out
    assert "Prepared 1 UTMOST job" in out
    assert "Skipped glitching target(s): J2145" in out
