from __future__ import annotations

from pathlib import Path

import pytest

import scripts.slurm_pipe as slurm_pipe
from timkf.pipeline.slurm import render_sbatch_script, sbatch_temp_job_on_ozstar


def _touch(path: Path, text: str = ""):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def test_render_sbatch_script_includes_ozstar_env_and_resources():
    script = render_sbatch_script(
        python_cmd="python mwe.py --tag J0437",
        job_name="J0437",
        output_file_path="/tmp/out.out",
        error_file_path="/tmp/err.err",
        run_time="01:00:00",
        cpus_per_task=4,
        gpus=1,
        mem_per_cpu="2G",
    )
    assert "#SBATCH --cpus-per-task=4" in script
    assert "#SBATCH --gres=gpu:1" in script
    assert "#SBATCH --mem-per-cpu=2G" in script
    assert "export OMP_NUM_THREADS=1" in script
    assert "export MKL_NUM_THREADS=1" in script
    assert "export OPENBLAS_NUM_THREADS=1" in script
    assert "export XLA_FLAGS=" not in script
    assert 'if [ -d "src" ]; then export PYTHONPATH=' in script


def test_render_sbatch_script_requires_mem_xor():
    with pytest.raises(ValueError, match="exactly one|Cannot specify both|Must specify either"):
        render_sbatch_script(
            python_cmd="python mwe.py",
            job_name="J0437",
            output_file_path="/tmp/out.out",
            error_file_path="/tmp/err.err",
            run_time="00:30:00",
            cpus_per_task=2,
            total_mem="8G",
            mem_per_cpu="2G",
        )


def test_sbatch_temp_job_on_ozstar_dry_run_returns_script():
    out = sbatch_temp_job_on_ozstar(
        python_cmd="python mwe.py --tag J0437",
        job_name="J0437",
        output_file_path="/tmp/out.out",
        error_file_path="/tmp/err.err",
        run_time="00:30:00",
        cpus_per_task=2,
        mem_per_cpu="2G",
        dry_run=True,
    )
    assert out.submitted is False
    assert out.job_id is None
    assert out.script_path is None
    assert "python mwe.py --tag J0437" in out.script
    assert "#SBATCH --job-name=J0437" in out.script


def test_submit_single_target_forces_host_devices_for_nuts(tmp_path: Path):
    par = tmp_path / "nuts.par"
    tim = tmp_path / "nuts.tim"
    script = tmp_path / "run_analysis.py"
    _touch(par)
    _touch(tim)
    _touch(script, text="print('ok')\n")

    args = slurm_pipe.parse_args(
        [
            "--parfile",
            str(par),
            "--timfile",
            str(tim),
            "--out_directory",
            str(tmp_path / "out"),
            "--tag",
            "PSR",
            "--python_script",
            str(script),
            "--time",
            "00:30:00",
            "--cpus_per_task",
            "4",
            "--mem_per_cpu",
            "1G",
            "--numeric_impl",
            "jax",
            "--dm_process",
            "rw",
            "--num_warmup",
            "5",
            "--num_samples",
            "10",
            "--seed",
            "0",
            "--dry_run",
        ]
    )

    cfg = slurm_pipe.resolve_submit_config(args)
    result = slurm_pipe.submit_single_target(cfg)

    assert "#SBATCH --gres=gpu:1" not in result.script
    assert "xla_force_host_platform_device_count=${SLURM_CPUS_PER_TASK}" in result.script


def test_submit_single_target_does_not_force_host_devices_for_nested(tmp_path: Path):
    par = tmp_path / "nested.par"
    tim = tmp_path / "nested.tim"
    script = tmp_path / "run_analysis.py"
    _touch(par)
    _touch(tim)
    _touch(script, text="print('ok')\n")

    args = slurm_pipe.parse_args(
        [
            "--parfile",
            str(par),
            "--timfile",
            str(tim),
            "--out_directory",
            str(tmp_path / "out"),
            "--tag",
            "PSR",
            "--python_script",
            str(script),
            "--time",
            "00:30:00",
            "--cpus_per_task",
            "4",
            "--mem_per_cpu",
            "1G",
            "--numeric_impl",
            "jax",
            "--dm_process",
            "rw",
            "--sampler_backend",
            "nested",
            "--num_samples",
            "10",
            "--seed",
            "0",
            "--dry_run",
        ]
    )

    cfg = slurm_pipe.resolve_submit_config(args)
    result = slurm_pipe.submit_single_target(cfg)

    assert "export XLA_FLAGS=" not in result.script


def test_slurm_pipe_builds_numpyro_command_and_chain_core_mapping(tmp_path: Path):
    par = tmp_path / "J0437.par"
    tim = tmp_path / "J0437.tim"
    script = tmp_path / "run_analysis.py"
    _touch(par)
    _touch(tim)
    _touch(script, text="print('ok')\n")

    args = slurm_pipe.parse_args(
        [
            "--parfile",
            str(par),
            "--timfile",
            str(tim),
            "--out_directory",
            str(tmp_path / "out"),
            "--tag",
            "J0437",
            "--python_script",
            str(script),
            "--time",
            "01:00:00",
            "--cpus_per_task",
            "4",
            "--mem_per_cpu",
            "3G",
            "--numeric_impl",
            "jax",
            "--num_warmup",
            "20",
            "--num_samples",
            "30",
            "--seed",
            "5",
            "--acceptance_prob",
            "0.92",
            "--dry_run",
        ]
    )
    cfg = slurm_pipe.resolve_submit_config(args)
    assert cfg.num_chains == 4
    assert cfg.acceptance_prob == pytest.approx(0.92)
    assert cfg.sampler_backend == "nuts"

    cmd = slurm_pipe.build_analysis_command(cfg)
    assert "--nuts_backend" not in cmd
    assert "--sampler_backend nuts" in cmd
    assert "--acceptance_prob 0.92" in cmd
    assert "--num_chains 4" in cmd
    assert "--dm_process" not in cmd
    assert "--tempo_residual" in cmd
    assert "--tie_initial_spin_offsets" in cmd
    assert "--no-force_global_system_tag" in cmd
    assert f"--parfile {str(par)}" in cmd
    assert f"--timfile {str(tim)}" in cmd


@pytest.mark.parametrize("model_name", ["wtn1c", "strn1c", "strn2c"])
def test_slurm_pipe_forwards_model_and_data_mode(
    tmp_path: Path,
    model_name: str,
):
    par = tmp_path / "J2145.par"
    tim = tmp_path / "J2145.tim"
    script = tmp_path / "run_analysis.py"
    _touch(par)
    _touch(tim)
    _touch(script, text="print('ok')\n")

    args = slurm_pipe.parse_args(
        [
            "--parfile",
            str(par),
            "--timfile",
            str(tim),
            "--out_directory",
            str(tmp_path / "out"),
            "--tag",
            f"J2145_{model_name}",
            "--python_script",
            str(script),
            "--model",
            model_name,
            "--data_mode",
            "nb",
            "--time",
            "01:00:00",
            "--cpus_per_task",
            "2",
            "--mem_per_cpu",
            "3G",
            "--numeric_impl",
            "jax",
            "--num_warmup",
            "20",
            "--num_samples",
            "30",
            "--num_chains",
            "2",
            "--seed",
            "5",
        ]
    )

    cfg = slurm_pipe.resolve_submit_config(args)
    cmd = slurm_pipe.build_analysis_command(cfg)

    assert cfg.model == model_name
    assert cfg.data_mode == "nb"
    assert cfg.dm_process is None
    assert f"--model {model_name}" in cmd
    assert "--data_mode nb" in cmd
    assert "--dm_process" not in cmd


def test_slurm_pipe_wraps_analysis_command_in_apptainer(tmp_path: Path):
    par = tmp_path / "J1909.par"
    tim = tmp_path / "J1909.tim"
    script = tmp_path / "run_analysis.py"
    cfg_path = tmp_path / "submit.ini"
    _touch(par)
    _touch(tim)
    _touch(script, text="print('ok')\n")
    _touch(
        cfg_path,
        text=(
            "[data_spec]\n"
            f"parfile = {par}\n"
            f"timfile = {tim}\n"
            "numeric_impl = jax\n"
            "data_mode = nb\n"
            "[run_config]\n"
            f"out_directory = {tmp_path / 'out'}\n"
            "tag = J1909_strn1c\n"
            "[slurm]\n"
            "time = 00:30:00\n"
            f"python_script = {script}\n"
            "cpus_per_task = 2\n"
            "mem_per_cpu = 1G\n"
            "apptainer_module = apptainer\n"
            "apptainer_image = /fred/oz022/wdong/tau_eos_radius/containers/timing_env.sif\n"
            "apptainer_bind = /fred/oz022:/fred/oz022,/scratch:/scratch\n"
            "apptainer_cleanenv = true\n"
            "apptainer_nv = true\n"
            "[sampler_config]\n"
            "sampler_backend = nuts\n"
            "num_warmup = 5\n"
            "num_samples = 10\n"
            "seed = 0\n"
            "num_chains = 2\n"
        ),
    )

    args = slurm_pipe.parse_args(["-c", str(cfg_path), "--dry_run"])
    cfg = slurm_pipe.resolve_submit_config(args)
    cmd = slurm_pipe.build_analysis_command(cfg)
    result = slurm_pipe.submit_single_target(cfg)

    assert cfg.apptainer_image.endswith("timing_env.sif")
    assert cfg.apptainer_bind == ["/fred/oz022:/fred/oz022", "/scratch:/scratch"]
    assert cfg.apptainer_nv is True
    assert cmd.startswith("apptainer exec --cleanenv --nv")
    assert "-B /fred/oz022:/fred/oz022" in cmd
    assert "-B /scratch:/scratch" in cmd
    assert "python " in cmd
    assert "module load apptainer" in result.script
    assert "source " not in result.script


def test_slurm_pipe_rejects_venv_and_apptainer_together(tmp_path: Path):
    par = tmp_path / "J1909.par"
    tim = tmp_path / "J1909.tim"
    script = tmp_path / "run_analysis.py"
    _touch(par)
    _touch(tim)
    _touch(script, text="print('ok')\n")

    args = slurm_pipe.parse_args(
        [
            "--parfile",
            str(par),
            "--timfile",
            str(tim),
            "--out_directory",
            str(tmp_path / "out"),
            "--tag",
            "J1909",
            "--python_script",
            str(script),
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
            "--seed",
            "0",
            "--activate_venv_path",
            "/fred/oz022/wdong/tau_eos_radius/activate_venv.sh",
            "--apptainer_image",
            "/fred/oz022/wdong/tau_eos_radius/containers/timing_env.sif",
        ]
    )

    with pytest.raises(ValueError, match="activate_venv_path or apptainer_image"):
        slurm_pipe.resolve_submit_config(args)


def test_slurm_pipe_rejects_chain_mismatch_without_override(tmp_path: Path):
    par = tmp_path / "a.par"
    tim = tmp_path / "a.tim"
    script = tmp_path / "run_analysis.py"
    _touch(par)
    _touch(tim)
    _touch(script, text="print('ok')\n")

    args = slurm_pipe.parse_args(
        [
            "--parfile",
            str(par),
            "--timfile",
            str(tim),
            "--out_directory",
            str(tmp_path / "out"),
            "--tag",
            "PSR",
            "--python_script",
            str(script),
            "--time",
            "00:30:00",
            "--cpus_per_task",
            "4",
            "--num_chains",
            "2",
            "--mem_per_cpu",
            "1G",
            "--numeric_impl",
            "jax",
            "--dm_process",
            "rw",
            "--num_warmup",
            "5",
            "--num_samples",
            "10",
            "--seed",
            "0",
        ]
    )
    with pytest.raises(ValueError, match="num_chains .* must equal cpus_per_task"):
        slurm_pipe.resolve_submit_config(args)


def test_slurm_pipe_forwards_prior_overrides(tmp_path: Path):
    par = tmp_path / "J0437.par"
    tim = tmp_path / "J0437.tim"
    script = tmp_path / "run_analysis.py"
    _touch(par)
    _touch(tim)
    _touch(script, text="print('ok')\n")

    args = slurm_pipe.parse_args(
        [
            "--parfile",
            str(par),
            "--timfile",
            str(tim),
            "--out_directory",
            str(tmp_path / "out"),
            "--tag",
            "J0437",
            "--python_script",
            str(script),
            "--time",
            "01:00:00",
            "--cpus_per_task",
            "2",
            "--mem_per_cpu",
            "3G",
            "--numeric_impl",
            "jax",
            "--dm_process",
            "rw",
            "--num_warmup",
            "20",
            "--num_samples",
            "30",
            "--num_chains",
            "2",
            "--seed",
            "5",
            "--prior",
            "EFAC=uniform,0.5,2.0",
            "--prior",
            "log10EQUAD=fixed,-7.0",
        ]
    )
    cfg = slurm_pipe.resolve_submit_config(args)
    cmd = slurm_pipe.build_analysis_command(cfg)
    assert "--prior EFAC=uniform,0.5,2.0" in cmd
    assert "--prior log10EQUAD=fixed,-7.0" in cmd


def test_slurm_pipe_rejects_invalid_acceptance_prob(tmp_path: Path):
    par = tmp_path / "badacc.par"
    tim = tmp_path / "badacc.tim"
    script = tmp_path / "run_analysis.py"
    _touch(par)
    _touch(tim)
    _touch(script, text="print('ok')\n")

    args = slurm_pipe.parse_args(
        [
            "--parfile",
            str(par),
            "--timfile",
            str(tim),
            "--out_directory",
            str(tmp_path / "out"),
            "--tag",
            "PSR",
            "--python_script",
            str(script),
            "--time",
            "00:30:00",
            "--cpus_per_task",
            "2",
            "--mem_per_cpu",
            "1G",
            "--numeric_impl",
            "jax",
            "--dm_process",
            "rw",
            "--num_warmup",
            "5",
            "--num_samples",
            "10",
            "--seed",
            "0",
            "--acceptance_prob",
            "1.5",
        ]
    )
    with pytest.raises(ValueError, match="acceptance_prob"):
        slurm_pipe.resolve_submit_config(args)


def test_slurm_pipe_builds_nested_command_without_nuts_fields(tmp_path: Path):
    par = tmp_path / "nested.par"
    tim = tmp_path / "nested.tim"
    script = tmp_path / "run_analysis.py"
    _touch(par)
    _touch(tim)
    _touch(script, text="print('ok')\n")

    args = slurm_pipe.parse_args(
        [
            "--parfile",
            str(par),
            "--timfile",
            str(tim),
            "--out_directory",
            str(tmp_path / "out"),
            "--tag",
            "PSR",
            "--python_script",
            str(script),
            "--time",
            "00:30:00",
            "--cpus_per_task",
            "4",
            "--mem_per_cpu",
            "1G",
            "--numeric_impl",
            "jax",
            "--dm_process",
            "rw",
            "--sampler_backend",
            "nested",
            "--num_samples",
            "10",
            "--seed",
            "0",
        ]
    )

    cfg = slurm_pipe.resolve_submit_config(args)
    cmd = slurm_pipe.build_analysis_command(cfg)

    assert cfg.sampler_backend == "nested"
    assert cfg.num_chains is None
    assert cfg.num_warmup is None
    assert "--sampler_backend nested" in cmd
    assert "--num_warmup" not in cmd
    assert "--num_chains" not in cmd
    assert "--acceptance_prob" not in cmd


def test_slurm_pipe_nested_forwards_posterior_resample_count_without_num_samples(
    tmp_path: Path,
):
    par = tmp_path / "nested_ess.par"
    tim = tmp_path / "nested_ess.tim"
    script = tmp_path / "run_analysis.py"
    _touch(par)
    _touch(tim)
    _touch(script, text="print('ok')\n")

    args = slurm_pipe.parse_args(
        [
            "--parfile",
            str(par),
            "--timfile",
            str(tim),
            "--out_directory",
            str(tmp_path / "out"),
            "--tag",
            "PSR",
            "--python_script",
            str(script),
            "--time",
            "00:30:00",
            "--cpus_per_task",
            "4",
            "--mem_per_cpu",
            "1G",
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

    cfg = slurm_pipe.resolve_submit_config(args)
    cmd = slurm_pipe.build_analysis_command(cfg)

    assert cfg.num_samples is None
    assert cfg.posterior_resample_count == "ess"
    assert "--posterior_resample_count ess" in cmd
    assert "--num_samples" not in cmd


def test_slurm_pipe_nested_backend_does_not_require_chain_match(tmp_path: Path):
    par = tmp_path / "nested2.par"
    tim = tmp_path / "nested2.tim"
    script = tmp_path / "run_analysis.py"
    _touch(par)
    _touch(tim)
    _touch(script, text="print('ok')\n")

    args = slurm_pipe.parse_args(
        [
            "--parfile",
            str(par),
            "--timfile",
            str(tim),
            "--out_directory",
            str(tmp_path / "out"),
            "--tag",
            "PSR",
            "--python_script",
            str(script),
            "--time",
            "00:30:00",
            "--cpus_per_task",
            "4",
            "--num_chains",
            "1",
            "--mem_per_cpu",
            "1G",
            "--numeric_impl",
            "jax",
            "--dm_process",
            "rw",
            "--sampler_backend",
            "nested",
            "--num_samples",
            "10",
            "--seed",
            "0",
        ]
    )

    cfg = slurm_pipe.resolve_submit_config(args)
    assert cfg.sampler_backend == "nested"


def test_slurm_pipe_forwards_nested_num_live_points(tmp_path: Path):
    par = tmp_path / "nested_live.par"
    tim = tmp_path / "nested_live.tim"
    script = tmp_path / "run_analysis.py"
    _touch(par)
    _touch(tim)
    _touch(script, text="print('ok')\n")

    args = slurm_pipe.parse_args(
        [
            "--parfile",
            str(par),
            "--timfile",
            str(tim),
            "--out_directory",
            str(tmp_path / "out"),
            "--tag",
            "PSR",
            "--python_script",
            str(script),
            "--time",
            "00:30:00",
            "--cpus_per_task",
            "4",
            "--mem_per_cpu",
            "1G",
            "--numeric_impl",
            "jax",
            "--dm_process",
            "rw",
            "--sampler_backend",
            "nested",
            "--num_samples",
            "10",
            "--seed",
            "0",
            "--num_live_points",
            "128",
        ]
    )

    cfg = slurm_pipe.resolve_submit_config(args)
    cmd = slurm_pipe.build_analysis_command(cfg)

    assert cfg.num_live_points == 128
    assert "--num_live_points 128" in cmd


def test_slurm_pipe_forwards_nested_dlogz(tmp_path: Path):
    par = tmp_path / "nested_dlogz.par"
    tim = tmp_path / "nested_dlogz.tim"
    script = tmp_path / "run_analysis.py"
    _touch(par)
    _touch(tim)
    _touch(script, text="print('ok')\n")

    args = slurm_pipe.parse_args(
        [
            "--parfile",
            str(par),
            "--timfile",
            str(tim),
            "--out_directory",
            str(tmp_path / "out"),
            "--tag",
            "PSR",
            "--python_script",
            str(script),
            "--time",
            "00:30:00",
            "--cpus_per_task",
            "4",
            "--mem_per_cpu",
            "1G",
            "--numeric_impl",
            "jax",
            "--dm_process",
            "rw",
            "--sampler_backend",
            "nested",
            "--num_samples",
            "10",
            "--seed",
            "0",
            "--nested_dlogz",
            "0.01",
        ]
    )

    cfg = slurm_pipe.resolve_submit_config(args)
    cmd = slurm_pipe.build_analysis_command(cfg)

    assert cfg.nested_dlogz == pytest.approx(0.01)
    assert "--nested_dlogz 0.01" in cmd


def test_slurm_pipe_respects_config_backed_boolean_defaults(tmp_path: Path):
    par = tmp_path / "cfgbool.par"
    tim = tmp_path / "cfgbool.tim"
    script = tmp_path / "run_analysis.py"
    cfg_path = tmp_path / "submit.ini"
    _touch(par)
    _touch(tim)
    _touch(script, text="print('ok')\n")
    _touch(
        cfg_path,
        text=(
            "[data_spec]\n"
            f"parfile = {par}\n"
            f"timfile = {tim}\n"
            "numeric_impl = jax\n"
            "dm_process = rw\n"
            "tempo_residual = false\n"
            "tie_initial_spin_offsets = false\n"
            "force_global_system_tag = true\n"
            "[run_config]\n"
            f"out_directory = {tmp_path / 'out'}\n"
            "tag = cfgbool\n"
            "[slurm]\n"
            "time = 00:30:00\n"
            f"python_script = {script}\n"
            "cpus_per_task = 2\n"
            "gpus = 1\n"
            "mem_per_cpu = 1G\n"
            "[sampler_config]\n"
            "sampler_backend = nuts\n"
            "num_warmup = 5\n"
            "num_samples = 10\n"
            "seed = 0\n"
            "num_chains = 2\n"
        ),
    )

    args = slurm_pipe.parse_args(["-c", str(cfg_path)])
    cfg = slurm_pipe.resolve_submit_config(args)
    cmd = slurm_pipe.build_analysis_command(cfg)

    assert cfg.gpus == 1
    assert cfg.tempo_residual is False
    assert cfg.tie_initial_spin_offsets is False
    assert cfg.force_global_system_tag is True
    assert "--no-tempo_residual" in cmd
    assert "--no-tie_initial_spin_offsets" in cmd
    assert "--force_global_system_tag" in cmd


def test_slurm_pipe_cli_boolean_overrides_config_both_directions(tmp_path: Path):
    par = tmp_path / "override.par"
    tim = tmp_path / "override.tim"
    script = tmp_path / "run_analysis.py"
    cfg_path = tmp_path / "submit.ini"
    _touch(par)
    _touch(tim)
    _touch(script, text="print('ok')\n")
    _touch(
        cfg_path,
        text=(
            "[data_spec]\n"
            f"parfile = {par}\n"
            f"timfile = {tim}\n"
            "numeric_impl = jax\n"
            "dm_process = rw\n"
            "tempo_residual = true\n"
            "tie_initial_spin_offsets = true\n"
            "force_global_system_tag = false\n"
            "[run_config]\n"
            f"out_directory = {tmp_path / 'out'}\n"
            "tag = override\n"
            "[slurm]\n"
            "time = 00:30:00\n"
            f"python_script = {script}\n"
            "cpus_per_task = 2\n"
            "gpus = 1\n"
            "mem_per_cpu = 1G\n"
            "[sampler_config]\n"
            "sampler_backend = nuts\n"
            "num_warmup = 5\n"
            "num_samples = 10\n"
            "seed = 0\n"
            "num_chains = 2\n"
        ),
    )

    args = slurm_pipe.parse_args(
        [
            "-c",
            str(cfg_path),
            "--no-tempo_residual",
            "--no-tie_initial_spin_offsets",
            "--force_global_system_tag",
        ]
    )
    cfg = slurm_pipe.resolve_submit_config(args)
    cmd = slurm_pipe.build_analysis_command(cfg)

    assert cfg.tempo_residual is False
    assert cfg.tie_initial_spin_offsets is False
    assert cfg.force_global_system_tag is True
    assert "--no-tempo_residual" in cmd
    assert "--no-tie_initial_spin_offsets" in cmd
    assert "--force_global_system_tag" in cmd


def test_submit_single_target_requests_gpu_when_configured(tmp_path: Path):
    par = tmp_path / "gpu.par"
    tim = tmp_path / "gpu.tim"
    script = tmp_path / "run_analysis.py"
    _touch(par)
    _touch(tim)
    _touch(script, text="print('ok')\n")

    args = slurm_pipe.parse_args(
        [
            "--parfile",
            str(par),
            "--timfile",
            str(tim),
            "--out_directory",
            str(tmp_path / "out"),
            "--tag",
            "GPUJOB",
            "--python_script",
            str(script),
            "--time",
            "00:30:00",
            "--cpus_per_task",
            "4",
            "--gpus",
            "1",
            "--mem_per_cpu",
            "1G",
            "--numeric_impl",
            "jax",
            "--dm_process",
            "rw",
            "--num_warmup",
            "5",
            "--num_samples",
            "10",
            "--seed",
            "0",
            "--dry_run",
        ]
    )

    cfg = slurm_pipe.resolve_submit_config(args)
    result = slurm_pipe.submit_single_target(cfg)

    assert cfg.gpus == 1
    assert "#SBATCH --gres=gpu:1" in result.script
