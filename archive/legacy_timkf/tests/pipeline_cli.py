from __future__ import annotations

import configparser
from pathlib import Path

import pytest

from timkf.pipeline.cli import PipelineCLI


def _touch(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("", encoding="utf-8")


def _read_cfg(path: Path) -> configparser.ConfigParser:
    cfg = configparser.ConfigParser()
    cfg.read(path)
    return cfg


def _required_runtime_args(*, seed: int = 0, num_samples: int = 20) -> list[str]:
    return [
        "--numeric_impl",
        "jax",
        "--dm_process",
        "rw",
        "--num_warmup",
        "10",
        "--num_samples",
        str(num_samples),
        "--num_chains",
        "1",
        "--seed",
        str(seed),
    ]


def test_cli_first_run_requires_par_tim_if_not_in_any_config(tmp_path: Path):
    with pytest.raises(ValueError, match="parfile/timfile"):
        PipelineCLI(
            argv=[
                "--out_directory",
                str(tmp_path / "out"),
                "--tag",
                "targetA",
                *_required_runtime_args(),
            ]
        )


def test_cli_reuse_flow_reads_existing_tag_cfg(tmp_path: Path):
    out_dir = tmp_path / "out"
    tag = "targetA"
    par = tmp_path / "a.par"
    tim = tmp_path / "a.tim"
    _touch(par)
    _touch(tim)

    # First run writes tag config snapshot.
    cli1 = PipelineCLI(
        argv=[
            "--out_directory",
            str(out_dir),
            "--tag",
            tag,
            "--parfile",
            str(par),
            "--timfile",
            str(tim),
            *_required_runtime_args(seed=11),
        ]
    )
    assert Path(cli1.local_cfg_path).exists()

    cfg1 = _read_cfg(Path(cli1.local_cfg_path))
    assert cfg1.get("data_spec", "parfile") == str(par)
    assert cfg1.get("data_spec", "timfile") == str(tim)
    assert cfg1.getint("sampler_config", "seed") == 11

    # Second run omits par/tim but reuses local tag config.
    cli2 = PipelineCLI(
        argv=[
            "--out_directory",
            str(out_dir),
            "--tag",
            tag,
        ]
    )
    assert cli2.args.parfile == str(par)
    assert cli2.args.timfile == str(tim)
    assert cli2.args.seed == 11


def test_cli_override_precedence_cli_over_tag_cfg(tmp_path: Path):
    out_dir = tmp_path / "out"
    tag = "targetB"
    par1 = tmp_path / "b1.par"
    tim1 = tmp_path / "b1.tim"
    par2 = tmp_path / "b2.par"
    _touch(par1)
    _touch(tim1)
    _touch(par2)

    PipelineCLI(
        argv=[
            "--out_directory",
            str(out_dir),
            "--tag",
            tag,
            "--parfile",
            str(par1),
            "--timfile",
            str(tim1),
            *_required_runtime_args(seed=3),
        ]
    )
    cli = PipelineCLI(
        argv=[
            "--out_directory",
            str(out_dir),
            "--tag",
            tag,
            "--parfile",
            str(par2),
        ]
    )
    assert cli.args.parfile == str(par2)
    assert cli.args.timfile == str(tim1)

    cfg = _read_cfg(Path(cli.local_cfg_path))
    assert cfg.get("data_spec", "parfile") == str(par2)
    assert cfg.get("data_spec", "timfile") == str(tim1)


def test_cli_dmx_parfile_is_persisted_and_reused(tmp_path: Path):
    out_dir = tmp_path / "out"
    tag = "target_dmx"
    par = tmp_path / "base.par"
    dmx_par = tmp_path / "dmx.par"
    tim = tmp_path / "base.tim"
    _touch(par)
    _touch(dmx_par)
    _touch(tim)

    cli1 = PipelineCLI(
        argv=[
            "--out_directory",
            str(out_dir),
            "--tag",
            tag,
            "--parfile",
            str(par),
            "--dmx_parfile",
            str(dmx_par),
            "--timfile",
            str(tim),
            *_required_runtime_args(seed=21),
        ]
    )
    assert cli1.args.dmx_parfile == str(dmx_par)

    cfg = _read_cfg(Path(cli1.local_cfg_path))
    assert cfg.get("data_spec", "dmx_parfile") == str(dmx_par)

    cli2 = PipelineCLI(
        argv=[
            "--out_directory",
            str(out_dir),
            "--tag",
            tag,
        ]
    )
    assert cli2.args.dmx_parfile == str(dmx_par)


def test_cli_src_config_order_last_wins(tmp_path: Path):
    par = tmp_path / "c.par"
    tim = tmp_path / "c.tim"
    _touch(par)
    _touch(tim)

    cfg1 = tmp_path / "cfg1.ini"
    cfg1.write_text(
        (
            f"[data_spec]\nparfile = {par}\ntimfile = {tim}\nnumeric_impl = jax\ndm_process = rw\n"
            "[sampler_config]\n"
            "num_warmup = 10\n"
            "num_samples = 20\n"
            "num_chains = 1\n"
            "seed = 1\n"
        ),
        encoding="utf-8",
    )
    cfg2 = tmp_path / "cfg2.ini"
    cfg2.write_text(
        "[sampler_config]\nseed = 9\n",
        encoding="utf-8",
    )

    cli = PipelineCLI(
        argv=[
            "-c",
            str(cfg1),
            "-c",
            str(cfg2),
            "--out_directory",
            str(tmp_path / "out"),
            "--tag",
            "targetC",
        ]
    )
    assert cli.args.seed == 9


def test_cli_missing_sections_do_not_crash_with_cli_overrides(tmp_path: Path):
    par = tmp_path / "d.par"
    tim = tmp_path / "d.tim"
    _touch(par)
    _touch(tim)

    sparse = tmp_path / "sparse.ini"
    sparse.write_text(
        f"[data_spec]\nparfile = {par}\ntimfile = {tim}\n",
        encoding="utf-8",
    )

    cli = PipelineCLI(
        argv=[
            "-c",
            str(sparse),
                "--num_samples",
                "77",
                "--numeric_impl",
                "jax",
                "--dm_process",
                "rw",
                "--num_warmup",
                "10",
                "--num_chains",
            "1",
            "--seed",
            "0",
            "--out_directory",
            str(tmp_path / "out"),
            "--tag",
            "targetD",
        ]
    )
    assert cli.args.num_samples == 77
    cfg = _read_cfg(Path(cli.local_cfg_path))
    assert cfg.getint("sampler_config", "num_samples") == 77


def test_cli_rejects_missing_dmx_parfile(tmp_path: Path):
    par = tmp_path / "base.par"
    tim = tmp_path / "base.tim"
    _touch(par)
    _touch(tim)

    with pytest.raises(FileNotFoundError, match="DMX par file not found"):
        PipelineCLI(
            argv=[
                "--out_directory",
                str(tmp_path / "out"),
                "--tag",
                "target_missing_dmx",
                "--parfile",
                str(par),
                "--dmx_parfile",
                str(tmp_path / "missing_dmx.par"),
                "--timfile",
                str(tim),
                *_required_runtime_args(),
            ]
        )


def test_cli_data_mode_is_persisted(tmp_path: Path):
    par = tmp_path / "mode.par"
    tim = tmp_path / "mode.tim"
    _touch(par)
    _touch(tim)

    cli = PipelineCLI(
        argv=[
            "--out_directory",
            str(tmp_path / "out"),
            "--tag",
            "targetMode",
            "--parfile",
            str(par),
            "--timfile",
            str(tim),
            "--data_mode",
            "nb",
            *_required_runtime_args(),
        ]
    )

    assert cli.args.data_mode == "nb"
    cfg = _read_cfg(Path(cli.local_cfg_path))
    assert cfg.get("data_spec", "data_mode") == "nb"


def test_cli_model_is_persisted_and_reused(tmp_path: Path):
    par = tmp_path / "model.par"
    tim = tmp_path / "model.tim"
    _touch(par)
    _touch(tim)

    cli1 = PipelineCLI(
        argv=[
            "--out_directory",
            str(tmp_path / "out"),
            "--tag",
            "targetModel",
            "--parfile",
            str(par),
            "--timfile",
            str(tim),
            "--model",
            "strn1c",
            "--data_mode",
            "nb",
            *_required_runtime_args(),
        ]
    )

    assert cli1.args.model == "strn1c"
    cfg = _read_cfg(Path(cli1.local_cfg_path))
    assert cfg.get("model_spec", "name") == "strn1c"

    cli2 = PipelineCLI(
        argv=[
            "--out_directory",
            str(tmp_path / "out"),
            "--tag",
            "targetModel",
        ]
    )
    assert cli2.args.model == "strn1c"


@pytest.mark.parametrize("model_name", ["wtn1c", "strn2c"])
def test_cli_accepts_canonical_population_model_names(
    tmp_path: Path,
    model_name: str,
):
    par = tmp_path / f"{model_name}.par"
    tim = tmp_path / f"{model_name}.tim"
    _touch(par)
    _touch(tim)

    cli = PipelineCLI(
        argv=[
            "--out_directory",
            str(tmp_path / "out"),
            "--tag",
            f"target_{model_name}",
            "--parfile",
            str(par),
            "--timfile",
            str(tim),
            "--model",
            model_name,
            "--data_mode",
            "nb",
            *_required_runtime_args(),
        ]
    )

    assert cli.args.model == model_name
    cfg = _read_cfg(Path(cli.local_cfg_path))
    assert cfg.get("model_spec", "name") == model_name


def test_cli_rejects_legacy_two_component_model_name_from_config(tmp_path: Path):
    par = tmp_path / "legacy.par"
    tim = tmp_path / "legacy.tim"
    cfg_path = tmp_path / "legacy.ini"
    _touch(par)
    _touch(tim)
    cfg_path.write_text("[model_spec]\nname = two_component\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Unknown model 'two_component'"):
        PipelineCLI(
            argv=[
                "-c",
                str(cfg_path),
                "--out_directory",
                str(tmp_path / "out"),
                "--tag",
                "targetLegacy",
                "--parfile",
                str(par),
                "--timfile",
                str(tim),
                "--data_mode",
                "nb",
                *_required_runtime_args(),
            ]
        )


def test_cli_strn1c_rejects_wideband_mode(tmp_path: Path):
    par = tmp_path / "strn_wb.par"
    tim = tmp_path / "strn_wb.tim"
    _touch(par)
    _touch(tim)

    with pytest.raises(ValueError, match="strn1c.*data_mode='nb'"):
        PipelineCLI(
            argv=[
                "--out_directory",
                str(tmp_path / "out"),
                "--tag",
                "targetStrnWb",
                "--parfile",
                str(par),
                "--timfile",
                str(tim),
                "--model",
                "strn1c",
                "--data_mode",
                "wb",
                *_required_runtime_args(),
            ]
        )


def test_cli_strn1c_rejects_numpy_backend(tmp_path: Path):
    par = tmp_path / "strn_numpy.par"
    tim = tmp_path / "strn_numpy.tim"
    _touch(par)
    _touch(tim)

    with pytest.raises(ValueError, match="strn1c.*numeric_impl='jax'"):
        PipelineCLI(
            argv=[
                "--out_directory",
                str(tmp_path / "out"),
                "--tag",
                "targetStrnNumpy",
                "--parfile",
                str(par),
                "--timfile",
                str(tim),
                "--model",
                "strn1c",
                "--numeric_impl",
                "numpy",
                "--dm_process",
                "rw",
                "--num_warmup",
                "10",
                "--num_samples",
                "20",
                "--num_chains",
                "1",
                "--seed",
                "0",
            ]
        )


def test_cli_dm_process_and_tie_initial_spin_offsets_are_persisted(tmp_path: Path):
    par = tmp_path / "dm.par"
    tim = tmp_path / "dm.tim"
    _touch(par)
    _touch(tim)

    cli = PipelineCLI(
        argv=[
            "--out_directory",
            str(tmp_path / "out"),
            "--tag",
            "targetDm",
            "--parfile",
            str(par),
            "--timfile",
            str(tim),
            "--dm_process",
            "ou",
            "--no-tie_initial_spin_offsets",
            "--numeric_impl",
            "jax",
            "--num_warmup",
            "10",
            "--num_samples",
            "20",
            "--num_chains",
            "1",
            "--seed",
            "0",
        ]
    )

    assert cli.args.dm_process == "ou"
    assert cli.args.tie_initial_spin_offsets is False
    cfg = _read_cfg(Path(cli.local_cfg_path))
    assert cfg.get("data_spec", "dm_process") == "ou"
    assert cfg.getboolean("data_spec", "tie_initial_spin_offsets") is False


def test_cli_force_global_system_tag_is_persisted_and_reused(tmp_path: Path):
    par = tmp_path / "global.par"
    tim = tmp_path / "global.tim"
    _touch(par)
    _touch(tim)

    cli1 = PipelineCLI(
        argv=[
            "--out_directory",
            str(tmp_path / "out"),
            "--tag",
            "targetGlobal",
            "--parfile",
            str(par),
            "--timfile",
            str(tim),
            "--force_global_system_tag",
            *_required_runtime_args(),
        ]
    )

    assert cli1.args.force_global_system_tag is True
    cfg = _read_cfg(Path(cli1.local_cfg_path))
    assert cfg.getboolean("data_spec", "force_global_system_tag") is True

    cli2 = PipelineCLI(
        argv=[
            "--out_directory",
            str(tmp_path / "out"),
            "--tag",
            "notargetGlobal",
            "--parfile",
            str(par),
            "--timfile",
            str(tim),
            *_required_runtime_args(),
        ]
    )
    assert cli2.args.force_global_system_tag is False


def test_cli_diagnostics_only_does_not_require_sampler_args(tmp_path: Path):
    par = tmp_path / "diag.par"
    tim = tmp_path / "diag.tim"
    _touch(par)
    _touch(tim)

    cli = PipelineCLI(
        argv=[
            "--out_directory",
            str(tmp_path / "out"),
            "--tag",
            "targetDiag",
            "--parfile",
            str(par),
            "--timfile",
            str(tim),
            "--numeric_impl",
            "jax",
            "--diagnostics_only",
        ]
    )
    assert cli.args.diagnostics_only is True


def test_cli_acceptance_prob_is_persisted(tmp_path: Path):
    par = tmp_path / "acc.par"
    tim = tmp_path / "acc.tim"
    _touch(par)
    _touch(tim)

    cli = PipelineCLI(
        argv=[
            "--out_directory",
            str(tmp_path / "out"),
            "--tag",
            "targetAcc",
            "--parfile",
            str(par),
            "--timfile",
            str(tim),
            *_required_runtime_args(),
            "--acceptance_prob",
            "0.93",
        ]
    )
    assert cli.args.acceptance_prob == pytest.approx(0.93)
    cfg = _read_cfg(Path(cli.local_cfg_path))
    assert cfg.getfloat("sampler_config", "acceptance_prob") == pytest.approx(0.93)


def test_cli_nested_backend_requires_only_num_samples_and_seed(tmp_path: Path):
    par = tmp_path / "nested.par"
    tim = tmp_path / "nested.tim"
    _touch(par)
    _touch(tim)

    cli = PipelineCLI(
        argv=[
            "--out_directory",
            str(tmp_path / "out"),
            "--tag",
            "targetNested",
            "--parfile",
            str(par),
            "--timfile",
            str(tim),
            "--numeric_impl",
            "jax",
            "--dm_process",
            "rw",
            "--sampler_backend",
            "nested",
            "--num_samples",
            "20",
            "--seed",
            "0",
        ]
    )
    assert cli.args.sampler_backend == "nested"


def test_cli_nested_accepts_posterior_resample_count_without_num_samples(
    tmp_path: Path,
):
    par = tmp_path / "nested_ess.par"
    tim = tmp_path / "nested_ess.tim"
    _touch(par)
    _touch(tim)

    cli = PipelineCLI(
        argv=[
            "--out_directory",
            str(tmp_path / "out"),
            "--tag",
            "targetNestedEss",
            "--parfile",
            str(par),
            "--timfile",
            str(tim),
            "--numeric_impl",
            "jax",
            "--dm_process",
            "rw",
            "--sampler_backend",
            "nested",
            "--posterior_resample_count",
            "ess",
            "--seed",
            "0",
        ]
    )

    assert cli.args.num_samples is None
    assert cli.args.posterior_resample_count == "ess"
    cfg = _read_cfg(Path(cli.local_cfg_path))
    assert cfg.get("sampler_config", "posterior_resample_count") == "ess"


def test_cli_rejects_posterior_resample_count_for_nuts(tmp_path: Path):
    par = tmp_path / "nuts_resample.par"
    tim = tmp_path / "nuts_resample.tim"
    _touch(par)
    _touch(tim)

    with pytest.raises(ValueError, match="posterior_resample_count"):
        PipelineCLI(
            argv=[
                "--out_directory",
                str(tmp_path / "out"),
                "--tag",
                "targetNutsResample",
                "--parfile",
                str(par),
                "--timfile",
                str(tim),
                *_required_runtime_args(),
                "--posterior_resample_count",
                "ess",
            ]
        )


def test_cli_rejects_invalid_posterior_resample_count(tmp_path: Path):
    par = tmp_path / "nested_bad_resample.par"
    tim = tmp_path / "nested_bad_resample.tim"
    _touch(par)
    _touch(tim)

    with pytest.raises(ValueError, match="posterior_resample_count"):
        PipelineCLI(
            argv=[
                "--out_directory",
                str(tmp_path / "out"),
                "--tag",
                "targetNestedBadResample",
                "--parfile",
                str(par),
                "--timfile",
                str(tim),
                "--numeric_impl",
                "jax",
                "--dm_process",
                "rw",
                "--sampler_backend",
                "nested",
                "--posterior_resample_count",
                "0",
                "--seed",
                "0",
            ]
        )


def test_cli_nested_num_live_points_is_persisted(tmp_path: Path):
    par = tmp_path / "nested_live.par"
    tim = tmp_path / "nested_live.tim"
    _touch(par)
    _touch(tim)

    cli = PipelineCLI(
        argv=[
            "--out_directory",
            str(tmp_path / "out"),
            "--tag",
            "targetNestedLive",
            "--parfile",
            str(par),
            "--timfile",
            str(tim),
            "--numeric_impl",
            "jax",
            "--dm_process",
            "rw",
            "--sampler_backend",
            "nested",
            "--num_samples",
            "20",
            "--seed",
            "0",
            "--num_live_points",
            "128",
        ]
    )
    assert cli.args.num_live_points == 128
    cfg = _read_cfg(Path(cli.local_cfg_path))
    assert cfg.getint("sampler_config", "num_live_points") == 128


def test_cli_nested_dlogz_is_persisted(tmp_path: Path):
    par = tmp_path / "nested_dlogz.par"
    tim = tmp_path / "nested_dlogz.tim"
    _touch(par)
    _touch(tim)

    cli = PipelineCLI(
        argv=[
            "--out_directory",
            str(tmp_path / "out"),
            "--tag",
            "targetNestedDlogz",
            "--parfile",
            str(par),
            "--timfile",
            str(tim),
            "--numeric_impl",
            "jax",
            "--dm_process",
            "rw",
            "--sampler_backend",
            "nested",
            "--num_samples",
            "20",
            "--seed",
            "0",
            "--nested_dlogz",
            "0.01",
        ]
    )
    assert cli.args.nested_dlogz == pytest.approx(0.01)
    cfg = _read_cfg(Path(cli.local_cfg_path))
    assert cfg.getfloat("sampler_config", "nested_dlogz") == pytest.approx(0.01)


def test_cli_invalid_acceptance_prob_raises(tmp_path: Path):
    par = tmp_path / "acc2.par"
    tim = tmp_path / "acc2.tim"
    _touch(par)
    _touch(tim)

    with pytest.raises(ValueError, match="acceptance_prob"):
        PipelineCLI(
            argv=[
                "--out_directory",
                str(tmp_path / "out"),
                "--tag",
                "targetAcc2",
                "--parfile",
                str(par),
                "--timfile",
                str(tim),
                *_required_runtime_args(),
                "--acceptance_prob",
                "1.2",
            ]
        )


def test_cli_prior_overrides_are_persisted(tmp_path: Path):
    par = tmp_path / "p.par"
    tim = tmp_path / "p.tim"
    _touch(par)
    _touch(tim)

    cli = PipelineCLI(
        argv=[
            "--out_directory",
            str(tmp_path / "out"),
            "--tag",
            "targetPrior",
            "--parfile",
            str(par),
            "--timfile",
            str(tim),
            *_required_runtime_args(),
            "--prior",
            "EFAC=u,0,4",
            "--prior",
            "log10Qdm=u,-20,-10",
        ]
    )
    cfg = _read_cfg(Path(cli.local_cfg_path))
    assert cfg.has_section("priors")
    assert cfg.get("priors", "efac") == "u,0,4"
    assert cfg.get("priors", "log10qdm") == "u,-20,-10"


def test_cli_prior_override_last_wins(tmp_path: Path):
    par = tmp_path / "p2.par"
    tim = tmp_path / "p2.tim"
    _touch(par)
    _touch(tim)

    cli = PipelineCLI(
        argv=[
            "--out_directory",
            str(tmp_path / "out"),
            "--tag",
            "targetPrior2",
            "--parfile",
            str(par),
            "--timfile",
            str(tim),
            *_required_runtime_args(),
            "--prior",
            "EFAC=u,0,4",
            "--prior",
            "EFAC=fixed,1.0",
        ]
    )
    cfg = _read_cfg(Path(cli.local_cfg_path))
    assert cfg.get("priors", "efac") == "fixed,1.0"


def test_cli_prior_invalid_format_raises(tmp_path: Path):
    par = tmp_path / "p3.par"
    tim = tmp_path / "p3.tim"
    _touch(par)
    _touch(tim)

    with pytest.raises(ValueError, match="Invalid --prior"):
        PipelineCLI(
            argv=[
                "--out_directory",
                str(tmp_path / "out"),
                "--tag",
                "targetPrior3",
                "--parfile",
                str(par),
                "--timfile",
                str(tim),
                *_required_runtime_args(),
                "--prior",
                "EFAC,u,0,4",
            ]
        )


def test_cli_diagnostics_only_rejects_non_nc_samples_path(tmp_path: Path):
    par = tmp_path / "diag2.par"
    tim = tmp_path / "diag2.tim"
    _touch(par)
    _touch(tim)

    with pytest.raises(ValueError, match="\\.nc"):
        PipelineCLI(
            argv=[
                "--out_directory",
                str(tmp_path / "out"),
                "--tag",
                "targetDiag2",
                "--parfile",
                str(par),
                "--timfile",
                str(tim),
                "--numeric_impl",
                "jax",
                "--diagnostics_only",
                "--samples_path",
                str(tmp_path / "samples.npz"),
            ]
        )
