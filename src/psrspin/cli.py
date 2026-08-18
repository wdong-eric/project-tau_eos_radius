"""Command-line entry point for the canonical runtime."""

import argparse
from pathlib import Path


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="psrspin")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="run one versioned TOML configuration")
    run.add_argument("config", type=Path)
    run.add_argument(
        "--output-directory",
        type=Path,
        help="operational output-path override; model settings remain in TOML",
    )
    run.add_argument("--no-progress", action="store_true")
    return parser


def _execute(config, *, progress_bar: bool) -> None:
    from psrspin.runtime import build_runtime, run_configured_runtime

    run_configured_runtime(build_runtime(config), progress_bar=progress_bar)


def main(argv: list[str] | None = None) -> int:
    from psrspin.config import load_run_config

    args = _parser().parse_args(argv)
    config = load_run_config(args.config)
    if args.output_directory is not None:
        output = config.output.model_copy(
            update={"directory": args.output_directory.expanduser().resolve()}
        )
        config = config.model_copy(update={"output": output})
    _execute(config, progress_bar=not args.no_progress)
    print(f"Saved run artifacts to {config.output.directory}")
    return 0


__all__ = ["main"]


if __name__ == "__main__":
    raise SystemExit(main())
