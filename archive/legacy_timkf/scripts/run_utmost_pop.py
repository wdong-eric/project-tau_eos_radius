from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _path in (_REPO_ROOT, _REPO_ROOT / "src"):
    _path_str = str(_path)
    if _path_str not in sys.path:
        sys.path.insert(0, _path_str)

try:
    from scripts import slurm_pipe
except ImportError:  # pragma: no cover - used when run as python scripts/run_utmost_pop.py
    import slurm_pipe


@dataclass(frozen=True)
class TargetSpec:
    name: str
    parfile: Path
    timfile: Path
    out_directory: Path
    tag: str


def _flatten_cfg_args(nested: list[list[str]]) -> list[str]:
    return [item for sub in nested for item in sub]


def _append_opt(parts: list[str], flag: str, value: Any) -> None:
    if value is not None:
        parts.extend([flag, str(value)])


def _append_bool_opt(parts: list[str], flag: str, value: bool | None) -> None:
    if value is None:
        return
    parts.append(flag if value else f"--no-{flag.removeprefix('--')}")


def parfile_has_glep(parfile: str | Path) -> bool:
    """Return True when a parfile declares a glitch epoch."""
    with Path(parfile).expanduser().open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if stripped and not stripped.startswith("#") and stripped.startswith("GLEP"):
                return True
    return False


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Submit timing-noise jobs for a UTMOST target population."
    )
    parser.add_argument(
        "--data_root",
        required=True,
        help="Root containing <target>/<target>.par and <target>/<target>.tim.",
    )
    parser.add_argument(
        "--out_root",
        required=True,
        help="Root for population outputs. Jobs write to <out_root>/<model>/<target>/.",
    )
    parser.add_argument(
        "--target",
        action="append",
        default=[],
        help="Target name to process. Repeat to run a subset; default is all valid target dirs.",
    )
    parser.add_argument(
        "--src_config",
        "-c",
        nargs="*",
        action="append",
        default=[],
        help="Optional ini overlays forwarded to each per-object run.",
    )
    parser.add_argument(
        "--model",
        choices=["wtn1c", "strn1c", "strn2c"],
        default="strn1c",
        help="Model forwarded to the per-object runner.",
    )
    parser.add_argument(
        "--data_mode",
        choices=["nb", "wb"],
        default="nb",
        help="Observation mode forwarded to the per-object runner.",
    )
    parser.add_argument(
        "--skip_completed",
        action="store_true",
        help="Do not submit targets with a non-empty samples.nc in the output directory.",
    )

    parser.add_argument("--time", dest="run_time", type=str, default=None)
    parser.add_argument("--cpus_per_task", type=int, default=None)
    parser.add_argument("--gpus", type=int, default=None)
    parser.add_argument("--mem", type=str, default=None)
    parser.add_argument("--mem_per_cpu", type=str, default=None)
    parser.add_argument("--allow_chain_mismatch", action="store_true")

    parser.add_argument("--sampler_backend", choices=["nuts", "nested"], default=None)
    parser.add_argument("--num_chains", type=int, default=None)
    parser.add_argument("--num_warmup", type=int, default=None)
    parser.add_argument("--num_samples", type=int, default=None)
    parser.add_argument("--posterior_resample_count", type=str, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--num_live_points", type=int, default=None)
    parser.add_argument("--nested_dlogz", type=float, default=None)
    parser.add_argument("--acceptance_prob", type=float, default=None)

    parser.add_argument("--python_script", type=str, default="scripts/run_single_model.py")
    parser.add_argument("--python_bin", type=str, default=None)
    parser.add_argument("--activate_venv_path", type=str, default=None)
    parser.add_argument("--apptainer_image", type=str, default=None)
    parser.add_argument("--apptainer_bind", action="append", default=[])
    parser.add_argument(
        "--apptainer_nv",
        action=argparse.BooleanOptionalAction,
        default=None,
    )
    parser.add_argument(
        "--apptainer_cleanenv",
        action=argparse.BooleanOptionalAction,
        default=None,
    )
    parser.add_argument("--apptainer_module", type=str, default=None)
    parser.add_argument("--mail_user", type=str, default=None)
    parser.add_argument("--numeric_impl", choices=["jax", "numpy"], default=None)
    parser.add_argument(
        "--tempo_residual",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Forward --tempo_residual/--no-tempo_residual.",
    )
    parser.add_argument(
        "--tie_initial_spin_offsets",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Forward --tie_initial_spin_offsets/--no-tie_initial_spin_offsets.",
    )
    parser.add_argument(
        "--force_global_system_tag",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Forward --force_global_system_tag/--no-force_global_system_tag.",
    )
    parser.add_argument(
        "--prior",
        action="append",
        default=[],
        help="Forward prior override to each per-object run. Repeatable.",
    )
    parser.add_argument("--dry_run", action="store_true")
    return parser.parse_args(argv)


def discover_targets(
    *,
    data_root: str | Path,
    out_root: str | Path,
    model: str,
    requested_targets: list[str] | None = None,
    skipped_glitching: list[str] | None = None,
) -> list[TargetSpec]:
    data_root = Path(data_root).expanduser()
    out_root = Path(out_root).expanduser()
    if not data_root.exists():
        raise FileNotFoundError(f"UTMOST data root not found: {data_root}")

    requested_targets = list(requested_targets or [])
    if requested_targets:
        names = requested_targets
    else:
        names = [
            path.name
            for path in sorted(data_root.iterdir(), key=lambda p: p.name)
            if path.is_dir()
            and (path / f"{path.name}.par").exists()
            and (path / f"{path.name}.tim").exists()
        ]

    if not names:
        raise ValueError(f"No UTMOST targets found under {data_root}")

    specs: list[TargetSpec] = []
    missing: list[str] = []
    for name in names:
        target_dir = data_root / name
        parfile = target_dir / f"{name}.par"
        timfile = target_dir / f"{name}.tim"
        if not target_dir.is_dir():
            missing.append(f"{name}: target directory not found")
            continue
        if not parfile.exists():
            missing.append(f"{name}: par file not found at {parfile}")
            continue
        if not timfile.exists():
            missing.append(f"{name}: tim file not found at {timfile}")
            continue
        if parfile_has_glep(parfile):
            if skipped_glitching is not None:
                skipped_glitching.append(name)
            continue
        specs.append(
            TargetSpec(
                name=name,
                parfile=parfile,
                timfile=timfile,
                out_directory=out_root / model / name,
                tag=f"{name}_{model}",
            )
        )
    if missing:
        raise FileNotFoundError(
            "Invalid UTMOST target layout:\n" + "\n".join(f"  {item}" for item in missing)
        )
    if not specs:
        raise ValueError(f"No non-glitching UTMOST targets found under {data_root}")
    return specs


def build_submit_argv(args: argparse.Namespace, target: TargetSpec) -> list[str]:
    parts: list[str] = []
    for cfg_path in _flatten_cfg_args(args.src_config):
        parts.extend(["-c", cfg_path])

    parts.extend(
        [
            "--parfile",
            str(target.parfile),
            "--timfile",
            str(target.timfile),
            "--out_directory",
            str(target.out_directory),
            "--tag",
            target.tag,
            "--python_script",
            str(args.python_script),
            "--model",
            str(args.model),
            "--data_mode",
            str(args.data_mode),
        ]
    )

    _append_opt(parts, "--time", args.run_time)
    _append_opt(parts, "--cpus_per_task", args.cpus_per_task)
    _append_opt(parts, "--gpus", args.gpus)
    _append_opt(parts, "--mem", args.mem)
    _append_opt(parts, "--mem_per_cpu", args.mem_per_cpu)
    _append_opt(parts, "--sampler_backend", args.sampler_backend)
    _append_opt(parts, "--num_chains", args.num_chains)
    _append_opt(parts, "--num_warmup", args.num_warmup)
    _append_opt(parts, "--num_samples", args.num_samples)
    _append_opt(parts, "--posterior_resample_count", args.posterior_resample_count)
    _append_opt(parts, "--seed", args.seed)
    _append_opt(parts, "--num_live_points", args.num_live_points)
    _append_opt(parts, "--nested_dlogz", args.nested_dlogz)
    _append_opt(parts, "--acceptance_prob", args.acceptance_prob)
    _append_opt(parts, "--python_bin", args.python_bin)
    _append_opt(parts, "--activate_venv_path", args.activate_venv_path)
    _append_opt(parts, "--apptainer_image", args.apptainer_image)
    for bind_path in args.apptainer_bind:
        parts.extend(["--apptainer_bind", bind_path])
    _append_bool_opt(parts, "--apptainer_nv", args.apptainer_nv)
    _append_bool_opt(parts, "--apptainer_cleanenv", args.apptainer_cleanenv)
    _append_opt(parts, "--apptainer_module", args.apptainer_module)
    _append_opt(parts, "--mail_user", args.mail_user)
    _append_opt(parts, "--numeric_impl", args.numeric_impl)
    _append_bool_opt(parts, "--tempo_residual", args.tempo_residual)
    _append_bool_opt(
        parts, "--tie_initial_spin_offsets", args.tie_initial_spin_offsets
    )
    _append_bool_opt(parts, "--force_global_system_tag", args.force_global_system_tag)

    for prior in args.prior:
        parts.extend(["--prior", prior])
    if args.allow_chain_mismatch:
        parts.append("--allow_chain_mismatch")
    if args.dry_run:
        parts.append("--dry_run")
    return parts


def resolve_submit_configs(
    args: argparse.Namespace,
) -> tuple[list[slurm_pipe.SubmitConfig], list[str], list[str]]:
    skipped_glitching: list[str] = []
    skipped_completed: list[str] = []
    targets = discover_targets(
        data_root=args.data_root,
        out_root=args.out_root,
        model=args.model,
        requested_targets=args.target,
        skipped_glitching=skipped_glitching,
    )
    configs = []
    for target in targets:
        samples_path = target.out_directory / "samples.nc"
        if args.skip_completed and samples_path.exists() and samples_path.stat().st_size > 0:
            skipped_completed.append(target.name)
            continue
        submit_args = slurm_pipe.parse_args(build_submit_argv(args, target))
        configs.append(slurm_pipe.resolve_submit_config(submit_args))
    return configs, skipped_glitching, skipped_completed


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    submit_configs, skipped_glitching, skipped_completed = resolve_submit_configs(args)
    print(f"Prepared {len(submit_configs)} UTMOST job(s) for model={args.model}.")
    if skipped_glitching:
        print(f"Skipped glitching target(s): {', '.join(skipped_glitching)}")
    if skipped_completed:
        print(f"Skipped completed target(s): {', '.join(skipped_completed)}")

    submitted_count = 0
    for cfg in submit_configs:
        result = slurm_pipe.submit_single_target(cfg)
        if result.submitted:
            submitted_count += 1
            print(f"Submitted {cfg.tag}: job_id={result.job_id}")
        else:
            print(f"Dry run for {cfg.tag}. Generated sbatch script:\n")
            print(result.script)
            print("Composed analysis command:\n")
            print(slurm_pipe.build_analysis_command(cfg))
    if submitted_count:
        print(f"Submitted {submitted_count} UTMOST job(s).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
