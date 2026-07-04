from __future__ import annotations

import argparse
import configparser
import shlex
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _path in (_REPO_ROOT, _REPO_ROOT / "src"):
    _path_str = str(_path)
    if _path_str not in sys.path:
        sys.path.insert(0, _path_str)

from timkf.pipeline.slurm import SbatchResult, sbatch_temp_job_on_ozstar


def _flatten_cfg_args(nested: list[list[str]]) -> list[str]:
    return [item for sub in nested for item in sub]


def _cfg_get(
    cfg: configparser.ConfigParser,
    keys: list[tuple[str, str]],
    cast: type = str,
) -> Any:
    for section, key in keys:
        if cfg.has_option(section, key):
            if cast is bool:
                return cfg.getboolean(section, key)
            if cast is int:
                return cfg.getint(section, key)
            if cast is float:
                return cfg.getfloat(section, key)
            return cfg.get(section, key)
    return None


def _coalesce(cli_value: Any, cfg_value: Any) -> Any:
    return cli_value if cli_value is not None else cfg_value


def _split_cfg_list(value: str | None) -> list[str]:
    if value is None:
        return []
    return [item.strip() for item in value.replace("\n", ",").split(",") if item.strip()]


def _validate_posterior_resample_count(value: str) -> None:
    cleaned = value.strip().lower()
    if cleaned == "ess":
        return
    try:
        count = int(cleaned)
    except ValueError as exc:
        raise ValueError(
            "posterior_resample_count must be a positive integer or 'ess'"
        ) from exc
    if count <= 0:
        raise ValueError("posterior_resample_count must be positive")


@dataclass
class SubmitConfig:
    parfile: str
    timfile: str
    out_directory: str
    tag: str
    model: str
    run_time: str
    cpus_per_task: int
    gpus: int | None
    mem: str | None
    mem_per_cpu: str | None
    sampler_backend: str
    num_live_points: int | None
    nested_dlogz: float | None
    num_chains: int | None
    num_warmup: int | None
    num_samples: int | None
    posterior_resample_count: str | None
    seed: int
    acceptance_prob: float | None
    python_script: str
    python_bin: str
    activate_venv_path: str | None
    apptainer_image: str | None
    apptainer_bind: list[str]
    apptainer_nv: bool
    apptainer_cleanenv: bool
    apptainer_module: str | None
    numeric_impl: str | None
    data_mode: str | None
    dm_process: str | None
    tempo_residual: bool
    tie_initial_spin_offsets: bool
    force_global_system_tag: bool
    prior_overrides: list[str]
    src_configs: list[str]
    dry_run: bool
    mail_user: str | None


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Submit a single-target NumPyro run to OzStar via sbatch"
    )
    parser.add_argument(
        "--src_config",
        "-c",
        nargs="*",
        action="append",
        default=[],
        help="Optional ini overlays. CLI values always override config values.",
    )
    parser.add_argument("--parfile", type=str, default=None)
    parser.add_argument("--timfile", type=str, default=None)
    parser.add_argument("--out_directory", type=str, default=None)
    parser.add_argument("--tag", type=str, default=None)
    parser.add_argument(
        "--model",
        choices=["wtn1c", "strn1c", "strn2c"],
        default=None,
        help="Forward model selection to the analysis script.",
    )

    parser.add_argument("--time", dest="run_time", type=str, default=None)
    parser.add_argument("--cpus_per_task", type=int, default=None)
    parser.add_argument("--gpus", type=int, default=None)
    parser.add_argument("--mem", type=str, default=None)
    parser.add_argument("--mem_per_cpu", type=str, default=None)
    parser.add_argument(
        "--allow_chain_mismatch",
        action="store_true",
        help="Allow num_chains != cpus_per_task.",
    )

    parser.add_argument("--num_chains", type=int, default=None)
    parser.add_argument("--num_warmup", type=int, default=None)
    parser.add_argument("--num_samples", type=int, default=None)
    parser.add_argument("--posterior_resample_count", type=str, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--num_live_points", type=int, default=None)
    parser.add_argument("--nested_dlogz", type=float, default=None)
    parser.add_argument(
        "--sampler_backend",
        choices=["nuts", "nested"],
        default=None,
    )
    parser.add_argument("--acceptance_prob", type=float, default=None)

    parser.add_argument("--python_script", type=str, default=None)
    parser.add_argument("--python_bin", type=str, default=None)
    parser.add_argument("--activate_venv_path", type=str, default=None)
    parser.add_argument("--apptainer_image", type=str, default=None)
    parser.add_argument(
        "--apptainer_bind",
        action="append",
        default=[],
        help="Bind path forwarded to apptainer exec. Repeatable.",
    )
    parser.add_argument(
        "--apptainer_nv",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Forward --nv to apptainer exec.",
    )
    parser.add_argument(
        "--apptainer_cleanenv",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Forward --cleanenv to apptainer exec.",
    )
    parser.add_argument("--apptainer_module", type=str, default=None)
    parser.add_argument("--mail_user", type=str, default=None)
    parser.add_argument("--numeric_impl", choices=["jax", "numpy"], default=None)
    parser.add_argument("--data_mode", choices=["nb", "wb"], default=None)
    parser.add_argument("--dm_process", choices=["rw", "ou"], default=None)
    parser.add_argument(
        "--tempo_residual",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Pass --tempo_residual to analysis script.",
    )
    parser.add_argument(
        "--tie_initial_spin_offsets",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Pass --tie_initial_spin_offsets to analysis script.",
    )
    parser.add_argument(
        "--force_global_system_tag",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Pass --force_global_system_tag to analysis script.",
    )
    parser.add_argument(
        "--prior",
        action="append",
        default=[],
        help=(
            "Forward prior override to analysis script as 'name=kind,...'. Repeatable."
        ),
    )
    parser.add_argument("--dry_run", action="store_true")
    return parser.parse_args(argv)


def resolve_submit_config(args: argparse.Namespace) -> SubmitConfig:
    cfg = configparser.ConfigParser(
        interpolation=configparser.ExtendedInterpolation(),
        allow_no_value=True,
    )
    cfg_paths = _flatten_cfg_args(args.src_config)
    if cfg_paths:
        cfg.read(cfg_paths)

    parfile = _coalesce(
        args.parfile, _cfg_get(cfg, [("data_spec", "parfile"), ("run", "parfile")])
    )
    timfile = _coalesce(
        args.timfile, _cfg_get(cfg, [("data_spec", "timfile"), ("run", "timfile")])
    )
    out_directory = _coalesce(
        args.out_directory,
        _cfg_get(cfg, [("run_config", "out_directory"), ("run", "out_directory")]),
    )
    tag = _coalesce(args.tag, _cfg_get(cfg, [("run_config", "tag"), ("run", "tag")]))
    model = _coalesce(args.model, _cfg_get(cfg, [("model_spec", "name")]))
    if model is None:
        model = "strn1c"

    run_time = _coalesce(
        args.run_time, _cfg_get(cfg, [("slurm", "time"), ("slurm", "script_runtime")])
    )
    cpus_per_task = _coalesce(
        args.cpus_per_task, _cfg_get(cfg, [("slurm", "cpus_per_task")], int)
    )
    gpus = _coalesce(args.gpus, _cfg_get(cfg, [("slurm", "gpus")], int))
    mem = _coalesce(args.mem, _cfg_get(cfg, [("slurm", "mem"), ("slurm", "total_mem")]))
    mem_per_cpu = _coalesce(args.mem_per_cpu, _cfg_get(cfg, [("slurm", "mem_per_cpu")]))

    num_warmup = _coalesce(
        args.num_warmup, _cfg_get(cfg, [("sampler_config", "num_warmup")], int)
    )
    num_samples = _coalesce(
        args.num_samples, _cfg_get(cfg, [("sampler_config", "num_samples")], int)
    )
    posterior_resample_count = _coalesce(
        args.posterior_resample_count,
        _cfg_get(cfg, [("sampler_config", "posterior_resample_count")]),
    )
    seed = _coalesce(args.seed, _cfg_get(cfg, [("sampler_config", "seed")], int))
    num_live_points = _coalesce(
        args.num_live_points, _cfg_get(cfg, [("sampler_config", "num_live_points")], int)
    )
    nested_dlogz = _coalesce(
        args.nested_dlogz, _cfg_get(cfg, [("sampler_config", "nested_dlogz")], float)
    )
    sampler_backend = _coalesce(
        args.sampler_backend,
        _cfg_get(cfg, [("sampler_config", "sampler_backend")]),
    )
    if sampler_backend is None:
        sampler_backend = "nuts"
    acceptance_prob = _coalesce(
        args.acceptance_prob,
        _cfg_get(cfg, [("sampler_config", "acceptance_prob")], float),
    )
    num_chains = _coalesce(
        args.num_chains, _cfg_get(cfg, [("sampler_config", "num_chains")], int)
    )

    python_script = (
        _coalesce(args.python_script, _cfg_get(cfg, [("slurm", "python_script")]))
        or "scripts/run_single_model.py"
    )
    python_bin = (
        _coalesce(args.python_bin, _cfg_get(cfg, [("slurm", "python_bin")])) or "python"
    )
    activate_venv_path = _coalesce(
        args.activate_venv_path, _cfg_get(cfg, [("slurm", "activate_venv_path")])
    )
    apptainer_image = _coalesce(
        args.apptainer_image, _cfg_get(cfg, [("slurm", "apptainer_image")])
    )
    apptainer_bind = (
        list(args.apptainer_bind)
        if args.apptainer_bind
        else _split_cfg_list(_cfg_get(cfg, [("slurm", "apptainer_bind")]))
    )
    apptainer_nv = _coalesce(
        args.apptainer_nv, _cfg_get(cfg, [("slurm", "apptainer_nv")], bool)
    )
    apptainer_cleanenv = _coalesce(
        args.apptainer_cleanenv,
        _cfg_get(cfg, [("slurm", "apptainer_cleanenv")], bool),
    )
    apptainer_module = _coalesce(
        args.apptainer_module, _cfg_get(cfg, [("slurm", "apptainer_module")])
    )
    mail_user = _coalesce(args.mail_user, _cfg_get(cfg, [("slurm", "mail_user")]))
    numeric_impl = _coalesce(
        args.numeric_impl, _cfg_get(cfg, [("data_spec", "numeric_impl")])
    )
    data_mode = _coalesce(args.data_mode, _cfg_get(cfg, [("data_spec", "data_mode")]))
    dm_process = _coalesce(
        args.dm_process, _cfg_get(cfg, [("data_spec", "dm_process")])
    )
    cfg_tempo_residual = _cfg_get(cfg, [("data_spec", "tempo_residual")], bool)
    cfg_tie_initial_spin_offsets = _cfg_get(
        cfg, [("data_spec", "tie_initial_spin_offsets")], bool
    )
    cfg_force_global_system_tag = _cfg_get(
        cfg, [("data_spec", "force_global_system_tag")], bool
    )
    tempo_residual = (
        args.tempo_residual
        if args.tempo_residual is not None
        else bool(True if cfg_tempo_residual is None else cfg_tempo_residual)
    )
    tie_initial_spin_offsets = (
        args.tie_initial_spin_offsets
        if args.tie_initial_spin_offsets is not None
        else bool(
            True
            if cfg_tie_initial_spin_offsets is None
            else cfg_tie_initial_spin_offsets
        )
    )
    force_global_system_tag = (
        args.force_global_system_tag
        if args.force_global_system_tag is not None
        else bool(
            False
            if cfg_force_global_system_tag is None
            else cfg_force_global_system_tag
        )
    )

    if model not in {"wtn1c", "strn1c", "strn2c"}:
        raise ValueError(
            f"Unknown model '{model}'. Expected 'wtn1c', 'strn1c', or 'strn2c'."
        )
    if data_mode is not None and data_mode not in {"nb", "wb"}:
        raise ValueError(f"Unknown data_mode '{data_mode}'. Expected 'nb' or 'wb'.")
    if apptainer_image:
        if activate_venv_path:
            raise ValueError(
                "Specify either activate_venv_path or apptainer_image, not both."
            )
        if apptainer_nv is None:
            apptainer_nv = False
        if apptainer_cleanenv is None:
            apptainer_cleanenv = True
        if apptainer_module is None:
            apptainer_module = "apptainer"
    else:
        apptainer_bind = []
        apptainer_nv = False if apptainer_nv is None else bool(apptainer_nv)
        apptainer_cleanenv = (
            True if apptainer_cleanenv is None else bool(apptainer_cleanenv)
        )
        apptainer_module = None

    required = {
        "parfile": parfile,
        "timfile": timfile,
        "out_directory": out_directory,
        "tag": tag,
        "model": model,
        "time": run_time,
        "cpus_per_task": cpus_per_task,
        "numeric_impl": numeric_impl,
        "sampler_backend": sampler_backend,
        "seed": seed,
    }
    if sampler_backend == "nuts":
        required["num_warmup"] = num_warmup
    if sampler_backend == "nuts" or posterior_resample_count is None:
        required["num_samples"] = num_samples
    missing = [k for k, v in required.items() if v is None]
    if missing:
        raise ValueError(f"Missing required submit options: {', '.join(missing)}")

    if (mem is None) == (mem_per_cpu is None):
        raise ValueError("Specify exactly one of --mem or --mem_per_cpu")

    if sampler_backend == "nuts":
        if num_chains is None:
            num_chains = int(cpus_per_task)
        if int(num_chains) <= 0:
            raise ValueError("num_chains must be positive")
    else:
        num_chains = None
    if int(cpus_per_task) <= 0:
        raise ValueError("cpus_per_task must be positive")
    if gpus is not None and int(gpus) <= 0:
        raise ValueError("gpus must be positive")
    if sampler_backend == "nuts" and int(num_warmup) < 0:
        raise ValueError("num_warmup must be non-negative")
    if num_samples is not None and int(num_samples) <= 0:
        raise ValueError("num_samples must be positive")
    if posterior_resample_count is not None:
        if sampler_backend != "nested":
            raise ValueError(
                "posterior_resample_count is only valid with sampler_backend='nested'"
            )
        _validate_posterior_resample_count(str(posterior_resample_count))
    if num_live_points is not None and int(num_live_points) <= 0:
        raise ValueError("num_live_points must be positive")
    if nested_dlogz is not None and float(nested_dlogz) <= 0.0:
        raise ValueError("nested_dlogz must be positive")
    if acceptance_prob is not None and not (0.0 < float(acceptance_prob) < 1.0):
        raise ValueError("acceptance_prob must be between 0 and 1 (exclusive)")

    if (
        sampler_backend == "nuts"
        and (int(num_chains) != int(cpus_per_task))
        and (not args.allow_chain_mismatch)
    ):
        raise ValueError(
            f"num_chains ({num_chains}) must equal cpus_per_task ({cpus_per_task}) "
            "for v1 single-target parallel chains. Use --allow_chain_mismatch to bypass."
        )

    if not Path(parfile).expanduser().exists():
        raise FileNotFoundError(f"Par file not found: {parfile}")
    if not Path(timfile).expanduser().exists():
        raise FileNotFoundError(f"Tim file not found: {timfile}")
    if not Path(python_script).expanduser().exists():
        raise FileNotFoundError(f"Python analysis script not found: {python_script}")

    return SubmitConfig(
        parfile=str(parfile),
        timfile=str(timfile),
        out_directory=str(out_directory),
        tag=str(tag),
        model=str(model),
        run_time=str(run_time),
        cpus_per_task=int(cpus_per_task),
        gpus=None if gpus is None else int(gpus),
        mem=None if mem is None else str(mem),
        mem_per_cpu=None if mem_per_cpu is None else str(mem_per_cpu),
        sampler_backend=str(sampler_backend),
        num_live_points=None if num_live_points is None else int(num_live_points),
        nested_dlogz=None if nested_dlogz is None else float(nested_dlogz),
        num_chains=None if num_chains is None else int(num_chains),
        num_warmup=None if num_warmup is None else int(num_warmup),
        num_samples=None if num_samples is None else int(num_samples),
        posterior_resample_count=(
            None
            if posterior_resample_count is None
            else str(posterior_resample_count)
        ),
        seed=int(seed),
        acceptance_prob=None if acceptance_prob is None else float(acceptance_prob),
        python_script=str(python_script),
        python_bin=str(python_bin),
        activate_venv_path=activate_venv_path,
        apptainer_image=None if apptainer_image is None else str(apptainer_image),
        apptainer_bind=list(apptainer_bind),
        apptainer_nv=bool(apptainer_nv),
        apptainer_cleanenv=bool(apptainer_cleanenv),
        apptainer_module=apptainer_module,
        numeric_impl=numeric_impl,
        data_mode=None if data_mode is None else str(data_mode),
        dm_process=None if dm_process is None else str(dm_process),
        tempo_residual=bool(tempo_residual),
        tie_initial_spin_offsets=bool(tie_initial_spin_offsets),
        force_global_system_tag=bool(force_global_system_tag),
        prior_overrides=list(args.prior or []),
        src_configs=list(cfg_paths),
        dry_run=bool(args.dry_run),
        mail_user=mail_user,
    )


def build_analysis_command(cfg: SubmitConfig) -> str:
    parts = [
        cfg.python_bin,
        shlex.quote(cfg.python_script),
        "--parfile",
        shlex.quote(cfg.parfile),
        "--timfile",
        shlex.quote(cfg.timfile),
        "--out_directory",
        shlex.quote(cfg.out_directory),
        "--tag",
        shlex.quote(cfg.tag),
        "--model",
        shlex.quote(cfg.model),
        "--sampler_backend",
        shlex.quote(cfg.sampler_backend),
        "--seed",
        str(cfg.seed),
    ]
    if cfg.num_samples is not None:
        parts.extend(["--num_samples", str(cfg.num_samples)])
    if cfg.posterior_resample_count is not None:
        parts.extend(
            ["--posterior_resample_count", shlex.quote(cfg.posterior_resample_count)]
        )
    if cfg.sampler_backend == "nuts":
        parts.extend(
            [
                "--num_warmup",
                str(cfg.num_warmup),
                "--num_chains",
                str(cfg.num_chains),
            ]
        )
    elif cfg.num_live_points is not None:
        parts.extend(["--num_live_points", str(cfg.num_live_points)])
    if cfg.sampler_backend == "nested" and cfg.nested_dlogz is not None:
        parts.extend(["--nested_dlogz", str(cfg.nested_dlogz)])
    if cfg.sampler_backend == "nuts" and cfg.acceptance_prob is not None:
        parts.extend(["--acceptance_prob", str(cfg.acceptance_prob)])
    if cfg.numeric_impl:
        parts.extend(["--numeric_impl", shlex.quote(cfg.numeric_impl)])
    if cfg.data_mode:
        parts.extend(["--data_mode", shlex.quote(cfg.data_mode)])
    if cfg.dm_process:
        parts.extend(["--dm_process", shlex.quote(cfg.dm_process)])
    parts.append("--tempo_residual" if cfg.tempo_residual else "--no-tempo_residual")
    parts.append(
        "--tie_initial_spin_offsets"
        if cfg.tie_initial_spin_offsets
        else "--no-tie_initial_spin_offsets"
    )
    parts.append(
        "--force_global_system_tag"
        if cfg.force_global_system_tag
        else "--no-force_global_system_tag"
    )
    for prior in cfg.prior_overrides:
        parts.extend(["--prior", shlex.quote(prior)])
    for cpath in cfg.src_configs:
        parts.extend(["-c", shlex.quote(cpath)])
    analysis_cmd = " ".join(parts)
    if not cfg.apptainer_image:
        return analysis_cmd

    apptainer_parts = ["apptainer", "exec"]
    if cfg.apptainer_cleanenv:
        apptainer_parts.append("--cleanenv")
    if cfg.apptainer_nv:
        apptainer_parts.append("--nv")
    for bind_path in cfg.apptainer_bind:
        apptainer_parts.extend(["-B", shlex.quote(bind_path)])
    apptainer_parts.append(shlex.quote(cfg.apptainer_image))
    apptainer_parts.append(analysis_cmd)
    return " ".join(apptainer_parts)


def submit_single_target(cfg: SubmitConfig) -> SbatchResult:
    out_dir = Path(cfg.out_directory).expanduser()
    log_dir = out_dir / "slurm_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    out_file = str(log_dir / f"{cfg.tag}_%j.out")
    err_file = str(log_dir / f"{cfg.tag}_%j.err")

    cmd = build_analysis_command(cfg)
    extra_env = None
    if cfg.sampler_backend == "nuts":
        # Parallel NUTS maps one host CPU device per requested chain/core.
        extra_env = {
            "XLA_FLAGS": "--xla_force_host_platform_device_count=${SLURM_CPUS_PER_TASK}"
        }
    result = sbatch_temp_job_on_ozstar(
        python_cmd=cmd,
        job_name=cfg.tag,
        output_file_path=out_file,
        error_file_path=err_file,
        run_time=cfg.run_time,
        cpus_per_task=cfg.cpus_per_task,
        gpus=cfg.gpus,
        total_mem=cfg.mem,
        mem_per_cpu=cfg.mem_per_cpu,
        activate_venv_path=cfg.activate_venv_path,
        mail_user=cfg.mail_user,
        module_loads=[cfg.apptainer_module] if cfg.apptainer_module else None,
        extra_env=extra_env,
        dry_run=cfg.dry_run,
    )
    return result


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = resolve_submit_config(args)
    result = submit_single_target(cfg)

    if result.submitted:
        print(f"Submitted OzStar job for tag='{cfg.tag}' with job_id={result.job_id}")
    else:
        print("Dry run only. Generated sbatch script:\n")
        print(result.script)
        print("Composed analysis command:\n")
        print(build_analysis_command(cfg))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
