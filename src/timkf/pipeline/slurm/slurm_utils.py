from __future__ import annotations

import os
import subprocess
import tempfile
from dataclasses import dataclass


def on_ozstar_project(project_dir: str = "/fred/oz022/") -> bool:
    return os.getcwd().startswith(project_dir)


def get_sbatch_cmd_line(
    job_name: str,
    run_time: str,
    out_file_path: str,
    err_file_path: str,
    cpus_per_task: int = 1,
    total_mem: str | None = None,
    mem_per_cpu: str | None = None,
) -> str:
    cmd_base = (
        f"sbatch --job-name={job_name} --output={out_file_path} "
        f"--error={err_file_path} --time={run_time} --cpus-per-task={cpus_per_task}"
    )

    if total_mem and mem_per_cpu:
        raise ValueError("Cannot specify both total_mem and mem_per_cpu")
    if not total_mem and not mem_per_cpu:
        raise ValueError("Must specify either total_mem or mem_per_cpu")
    if total_mem:
        cmd_base += f" --mem={total_mem}"
    if mem_per_cpu:
        cmd_base += f" --mem-per-cpu={mem_per_cpu}"
    return cmd_base


def render_sbatch_script(
    *,
    python_cmd: str,
    job_name: str,
    output_file_path: str,
    error_file_path: str,
    run_time: str,
    cpus_per_task: int,
    total_mem: str | None = None,
    mem_per_cpu: str | None = None,
    activate_venv_path: str | None = None,
    mail_type: str = "END,FAIL",
    mail_user: str | None = None,
    extra_env: dict[str, str] | None = None,
) -> str:
    if total_mem and mem_per_cpu:
        raise ValueError("Cannot specify both total_mem and mem_per_cpu")
    if not total_mem and not mem_per_cpu:
        raise ValueError("Must specify either total_mem or mem_per_cpu")

    lines = [
        "#!/bin/bash",
        f"#SBATCH --job-name={job_name}",
        f"#SBATCH --output={output_file_path}",
        f"#SBATCH --error={error_file_path}",
        f"#SBATCH --time={run_time}",
        f"#SBATCH --cpus-per-task={cpus_per_task}",
    ]
    if total_mem:
        lines.append(f"#SBATCH --mem={total_mem}")
    if mem_per_cpu:
        lines.append(f"#SBATCH --mem-per-cpu={mem_per_cpu}")
    if mail_user:
        lines.append(f"#SBATCH --mail-type={mail_type}")
        lines.append(f"#SBATCH --mail-user={mail_user}")

    # Keep CPU-threading deterministic for parallel chains and avoid oversubscription.
    default_env = {
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        # Map JAX host devices to allocated SLURM CPU slots.
        "XLA_FLAGS": "--xla_force_host_platform_device_count=${SLURM_CPUS_PER_TASK}",
    }
    if extra_env:
        default_env.update(extra_env)

    for key, value in default_env.items():
        lines.append(f"export {key}={value}")

    # Make local src-layout importable when jobs are launched from repo root.
    lines.append('if [ -d "src" ]; then export PYTHONPATH="$(pwd)/src:${PYTHONPATH}"; fi')

    if activate_venv_path:
        lines.append(f"source {activate_venv_path}")
    lines.append(python_cmd)
    return "\n".join(lines) + "\n"


@dataclass(frozen=True)
class SbatchResult:
    submitted: bool
    job_id: str | None
    script: str
    script_path: str | None


def sbatch_temp_job_on_ozstar(
    python_cmd: str,
    job_name: str,
    output_file_path: str,
    error_file_path: str,
    run_time: str,
    cpus_per_task: int = 1,
    total_mem: str | None = None,
    mem_per_cpu: str | None = None,
    activate_venv_path: str | None = None,
    mail_type: str = "END,FAIL",
    mail_user: str | None = None,
    extra_env: dict[str, str] | None = None,
    dry_run: bool = False,
) -> SbatchResult:
    if not python_cmd.startswith("python") and not python_cmd.startswith(
        "uv run python"
    ):
        raise ValueError("python_cmd should start with 'python' or 'uv run python'")

    script = render_sbatch_script(
        python_cmd=python_cmd,
        job_name=job_name,
        output_file_path=output_file_path,
        error_file_path=error_file_path,
        run_time=run_time,
        cpus_per_task=cpus_per_task,
        total_mem=total_mem,
        mem_per_cpu=mem_per_cpu,
        activate_venv_path=activate_venv_path,
        mail_type=mail_type,
        mail_user=mail_user,
        extra_env=extra_env,
    )

    if dry_run:
        return SbatchResult(
            submitted=False,
            job_id=None,
            script=script,
            script_path=None,
        )

    with tempfile.NamedTemporaryFile(
        mode="w", delete=False, prefix=f"{job_name}_sbatch_", suffix=".sh"
    ) as tmp_script:
        tmp_script.write(script)
        tmp_script_path = tmp_script.name

    try:
        completed = subprocess.run(
            ["sbatch", tmp_script_path],
            capture_output=True,
            text=True,
            check=False,
        )
        if completed.returncode != 0:
            raise RuntimeError(
                f"sbatch failed ({completed.returncode}): {completed.stderr.strip()}"
            )
        stdout = completed.stdout.strip()
        # Typical output: "Submitted batch job <id>"
        tokens = stdout.split()
        job_id = tokens[-1] if tokens else None
        return SbatchResult(
            submitted=True,
            job_id=job_id,
            script=script,
            script_path=tmp_script_path,
        )
    finally:
        if os.path.exists(tmp_script_path):
            os.remove(tmp_script_path)
