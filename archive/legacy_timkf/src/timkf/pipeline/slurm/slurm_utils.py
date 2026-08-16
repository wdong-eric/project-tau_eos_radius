from __future__ import annotations

import os
import subprocess
import tempfile
from dataclasses import dataclass


def render_sbatch_script(
    *,
    python_cmd: str,
    job_name: str,
    output_file_path: str,
    error_file_path: str,
    run_time: str,
    cpus_per_task: int,
    gpus: int | None = None,
    total_mem: str | None = None,
    mem_per_cpu: str | None = None,
    activate_venv_path: str | None = None,
    mail_type: str = "END,FAIL",
    mail_user: str | None = None,
    module_loads: list[str] | None = None,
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
    if gpus is not None:
        lines.append(f"#SBATCH --gres=gpu:{gpus}")
    if total_mem:
        lines.append(f"#SBATCH --mem={total_mem}")
    if mem_per_cpu:
        lines.append(f"#SBATCH --mem-per-cpu={mem_per_cpu}")
    if mail_user:
        lines.append(f"#SBATCH --mail-type={mail_type}")
        lines.append(f"#SBATCH --mail-user={mail_user}")

    for module_name in module_loads or []:
        lines.append(f"module load {module_name}")
    if activate_venv_path:
        lines.append(f"source {activate_venv_path}")
    # Keep CPU-threading deterministic and avoid oversubscription.
    default_env = {
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        # Flush Python stdout/stderr promptly so Slurm logs update timely.
        "PYTHONUNBUFFERED": "1",
    }
    if extra_env:
        default_env.update(extra_env)

    for key, value in default_env.items():
        lines.append(f"export {key}={value}")

    # Make local src-layout importable when jobs are launched from repo root.
    lines.append(
        'if [ -d "src" ]; then export PYTHONPATH="$(pwd)/src:${PYTHONPATH}"; fi'
    )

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
    gpus: int | None = None,
    total_mem: str | None = None,
    mem_per_cpu: str | None = None,
    activate_venv_path: str | None = None,
    mail_type: str = "END,FAIL",
    mail_user: str | None = None,
    module_loads: list[str] | None = None,
    extra_env: dict[str, str] | None = None,
    dry_run: bool = False,
) -> SbatchResult:
    allowed_prefixes = ("python", "uv run python", "apptainer exec", "apptainer run")
    if not python_cmd.startswith(allowed_prefixes):
        raise ValueError(
            "python_cmd should start with 'python', 'uv run python', 'apptainer exec', or 'apptainer run'"
        )

    script = render_sbatch_script(
        python_cmd=python_cmd,
        job_name=job_name,
        output_file_path=output_file_path,
        error_file_path=error_file_path,
        run_time=run_time,
        cpus_per_task=cpus_per_task,
        gpus=gpus,
        total_mem=total_mem,
        mem_per_cpu=mem_per_cpu,
        activate_venv_path=activate_venv_path,
        mail_type=mail_type,
        mail_user=mail_user,
        module_loads=module_loads,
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
            script_path=None,
        )
    finally:
        if os.path.exists(tmp_script_path):
            os.remove(tmp_script_path)
