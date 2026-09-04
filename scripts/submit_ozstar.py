from __future__ import annotations

import argparse
import re
import shlex
import subprocess
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_DEFAULT_MAIL_USER = "wddong@student.unimelb.edu.au"
_JOB_ID_PATTERN = re.compile(r"Submitted batch job (?P<job_id>\d+)")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Submit a job to OzSTAR",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    _ = parser.add_argument(
        "--image",
        type=Path,
        required=True,
        help="Apptainer image to use for the job",
    )
    _ = parser.add_argument(
        "--time",
        type=str,
        dest="run_time",
        required=True,
        help="Time limit for the job in HH:MM:SS format",
    )
    _ = parser.add_argument(
        "--cpus-per-task",
        type=int,
        required=True,
        help="Number of CPUs per task",
    )
    _ = parser.add_argument(
        "--parallel-cpu-chains",
        action="store_true",
        help="Expose one JAX CPU device per requested CPU for parallel chains",
    )
    # Mutually exclusive group for memory specification
    mem_setup = parser.add_mutually_exclusive_group(required=True)
    _ = mem_setup.add_argument(
        "--mem",
        type=str,
        help="Total memory for the job (e.g., 16G, 1T)",
    )
    _ = mem_setup.add_argument(
        "--mem-per-cpu",
        type=str,
        help="Memory per CPU for the job (e.g., 4G, 1T)",
    )
    # Additional optional arguments
    _ = parser.add_argument(
        "--project-root",
        type=Path,
        default=_PROJECT_ROOT,
        help="Root directory of the project",
    )
    _ = parser.add_argument(
        "--job-name",
        type=str,
        help="Name of the job",
    )
    _ = parser.add_argument(
        "--log-directory",
        type=Path,
        help="Directory for Slurm stdout and stderr; defaults to the project root",
    )
    _ = parser.add_argument(
        "--gpus",
        type=int,
        default=0,
        help="Number of GPUs to request for the job",
    )
    _ = parser.add_argument(
        "--jobfs-size",
        type=str,
        default=None,
        help="Size of the JOBFS (e.g., 10G, 1T). If not specified, JOBFS will not be used.",
    )
    _ = parser.add_argument(
        "--bind",
        action="append",
        default=[],
        type=str,
        help="Additional directories to bind to the Apptainer container (can be specified multiple times). Project root is always bound by default.",
    )
    _ = parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the generated batch script without calling sbatch.",
    )
    # Email notification settings
    mail_setup = parser.add_mutually_exclusive_group()
    _ = mail_setup.add_argument(
        "--mail-user",
        type=str,
        default=_DEFAULT_MAIL_USER,
        help="Email address for job notifications",
    )
    _ = mail_setup.add_argument(
        "--no-mail",
        action="store_const",
        const=None,
        dest="mail_user",
        help="Disable email notifications",
    )
    # Subparser for different runners
    runners = parser.add_subparsers(dest="runner", required=True)
    # psrspin subparser
    psrspin_runner = runners.add_parser(
        "psrspin",
        help="Run the PSRSpin command-line interface",
        description="Run the PSRSpin command-line interface. Config paths outside the project root are not bound automatically; pass their directory with --bind before the psrspin runner.",
    )
    _ = psrspin_runner.add_argument(
        "psrspin_args",
        nargs=argparse.REMAINDER,
        help="Arguments to pass to the PSRSpin CLI",
    )
    # general script subparser
    script_runner = runners.add_parser("script", help="Run a general Python script")
    _ = script_runner.add_argument(
        "script_path",
        type=Path,
        help="Python script to run",
    )
    _ = script_runner.add_argument(
        "script_args",
        nargs=argparse.REMAINDER,
        help="Arguments to pass to the script",
    )
    return parser


def _job_name_and_logfile_paths(
    args: argparse.Namespace, job_id: str = "%j"
) -> tuple[str, Path, Path]:
    """Determine the job name and log file paths."""
    project_root: Path = args.project_root.resolve()
    log_dir: Path = (
        args.log_directory.resolve() if args.log_directory is not None else project_root
    )
    _default_job_name = (
        args.script_path.stem if args.runner == "script" else args.runner
    )
    job_name = args.job_name or _default_job_name
    # Slurm log file paths with job ID placeholder (%j)
    logfile_stdout = log_dir / f"{job_name}.{job_id}.out"
    logfile_stderr = log_dir / f"{job_name}.{job_id}.err"
    return job_name, logfile_stdout, logfile_stderr


def _render_sbatch_directives(args: argparse.Namespace) -> str:
    """Render the Slurm directives from the submission arguments."""
    job_name, logfile_stdout, logfile_stderr = _job_name_and_logfile_paths(args)
    # sbatch directives
    lines = [
        f"#SBATCH --job-name={job_name}",
        f"#SBATCH --output={logfile_stdout}",
        f"#SBATCH --error={logfile_stderr}",
        f"#SBATCH --time={args.run_time}",
        "#SBATCH --ntasks=1",
        f"#SBATCH --cpus-per-task={args.cpus_per_task}",
    ]
    if args.mem is not None:
        lines.append(f"#SBATCH --mem={args.mem}")
    else:
        lines.append(f"#SBATCH --mem-per-cpu={args.mem_per_cpu}")

    if args.gpus > 0:
        lines.append(f"#SBATCH --gres=gpu:{args.gpus}")
    if args.jobfs_size is not None:
        lines.append(f"#SBATCH --tmp={args.jobfs_size}")
    if args.mail_user is not None:
        _mail_type = "END,FAIL"
        lines.append(f"#SBATCH --mail-type={_mail_type}")
        lines.append(f"#SBATCH --mail-user={args.mail_user}")

    return "\n".join(lines) + "\n"


def _render_sbatch_body(args: argparse.Namespace) -> str:
    """Render the body of the Slurm batch script."""
    project_root: Path = args.project_root.resolve()
    image_path: Path = args.image.resolve()
    bind_specs = [f"{project_root}:{project_root}"]

    if args.runner == "psrspin":
        runner_command = [
            "python",
            "-m",
            "psrspin.cli",
        ]  # -m flag to run the module as a script
        runner_command.extend(shlex.quote(_arg) for _arg in args.psrspin_args)
    else:
        script_path: Path = args.script_path.resolve()
        if not script_path.is_relative_to(project_root):
            script_dir = script_path.parent
            bind_specs.append(f"{script_dir}:{script_dir}")
        runner_command = ["python", shlex.quote(str(script_path))]
        runner_command.extend(shlex.quote(_arg) for _arg in args.script_args)
    bind_specs.extend(args.bind)

    # Render Bash variables
    bash_lines = [
        f"PROJECT_ROOT={shlex.quote(str(project_root))}",
        f"SOURCE_IMAGE={shlex.quote(str(image_path))}",
        'EFFECTIVE_IMAGE="$SOURCE_IMAGE"',
    ]
    bash_lines.extend(
        [
            'printf "UTC start: %s\\n" "$(date -u "+%Y-%m-%dT%H:%M:%SZ")"',
            'scontrol show job "$SLURM_JOB_ID"',
            "module load apptainer",
            'cd "$PROJECT_ROOT"',
        ]
    )
    # Handle JOBFS if specified
    if args.jobfs_size is not None:
        bash_lines.append('EFFECTIVE_IMAGE="${JOBFS}/$(basename "$SOURCE_IMAGE")"')
        bash_lines.append('cp "$SOURCE_IMAGE" "$EFFECTIVE_IMAGE"')

    bash_lines.append('printf "Source image: %s\\n" "$SOURCE_IMAGE"')
    bash_lines.append('printf "Effective image: %s\\n" "$EFFECTIVE_IMAGE"')
    # Build the Apptainer command
    command_parts = ["apptainer", "exec", "--cleanenv"]
    command_parts.extend(["--env", shlex.quote(f"PYTHONPATH={project_root / 'src'}")])
    if args.parallel_cpu_chains:
        command_parts.extend(
            [
                "--env",
                f"JAX_NUM_CPU_DEVICES={args.cpus_per_task}",
                "--env",
                "OMP_NUM_THREADS=1",
                "--env",
                "MKL_NUM_THREADS=1",
                "--env",
                "OPENBLAS_NUM_THREADS=1",
            ]
        )
    if args.gpus > 0:
        command_parts.append("--nv")
    for bind_spec in bind_specs:
        command_parts.extend(["-B", shlex.quote(bind_spec)])
    command_parts.append('"$EFFECTIVE_IMAGE"')
    command_parts.extend(runner_command)
    # Join the command lines into a single command string
    job_command = " ".join(command_parts)
    # Print the command to stdout for logging purposes
    bash_lines.append(f"printf '%s\\n' {shlex.quote(f'Job command: {job_command}')}")
    # Append executable command
    bash_lines.append(job_command)

    return "\n".join(bash_lines) + "\n"


def _render_sbatch_script(args: argparse.Namespace) -> str:
    """Render the complete Slurm batch script."""
    shebang = "#!/bin/bash"
    directives = _render_sbatch_directives(args)
    body = _render_sbatch_body(args)
    return shebang + "\n" + directives + "\n" + body


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    sbatch_script = _render_sbatch_script(args)
    if args.dry_run:
        print("Dry run mode: printing the generated sbatch script:")
        print(sbatch_script, end="")
        return 0

    print("Submitting job to OzSTAR...")
    result = subprocess.run(
        ["sbatch"],
        input=sbatch_script,
        text=True,
        capture_output=True,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"sbatch failed ({result.returncode}): {result.stderr.strip()}"
        )
    match_pattern = _JOB_ID_PATTERN.fullmatch(result.stdout.strip())
    if not match_pattern:
        raise RuntimeError(f"Unexpected sbatch output: {result.stdout!r}")
    job_id = match_pattern.group("job_id")
    _, stdout_path, stderr_path = _job_name_and_logfile_paths(args, job_id=job_id)
    print(f"Job submitted with ID: {job_id}")
    print(f"STDOUT will be logged to: {stdout_path}")
    print(f"STDERR will be logged to: {stderr_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
