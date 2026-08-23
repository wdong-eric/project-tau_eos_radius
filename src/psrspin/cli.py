"""Command-line entry point for one PINT-backed psrspin runtime.

The CLI deliberately exposes only operational choices.  Scientific model,
noise, prior, and sampler settings remain in the validated TOML configuration;
the command line may only replace the artifact directory or hide progress
output.
"""

import argparse
from pathlib import Path


def _parser() -> argparse.ArgumentParser:
    """Build the ``psrspin run`` command-line parser.

    Examples
    --------
    Parsing is deterministic and does not read the configuration file:

    >>> args = _parser().parse_args(["run", "example.toml", "--no-progress"])
    >>> (args.command, args.config.name, args.no_progress)
    ('run', 'example.toml', True)
    """
    parser = argparse.ArgumentParser(prog="psrspin")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser(
        "run",
        help="run one PINT-backed TOML configuration",
        description="Run one PINT-backed TOML configuration.",
    )
    run.add_argument("config", type=Path)
    run.add_argument(
        "--output-directory",
        type=Path,
        help="operational output-path override; model settings remain in TOML",
    )
    run.add_argument("--no-progress", action="store_true")
    return parser


def _execute(config, *, progress_bar: bool) -> None:
    """Assemble and run one already validated configuration.

    Imports are deferred so that parser/help use does not import the JAX and
    sampler stack.  The immediate call builds :class:`~psrspin.runtime.RuntimeComponents`
    and delegates artifact persistence to
    :func:`~psrspin.runtime.run_configured_runtime`.

    Examples
    --------
    The internal flow is schematic because it runs the selected sampler:

    .. code-block:: python

        _execute(config, progress_bar=False)

    The return value is ``None``; posterior and provenance artifacts are
    written by the delegated runtime.
    """
    from psrspin.runtime import build_runtime, run_configured_runtime

    run_configured_runtime(build_runtime(config), progress_bar=progress_bar)


def main(argv: list[str] | None = None) -> int:
    """Load a TOML run, apply operational overrides, and execute it.

    Relative paths inside the TOML are resolved against the configuration
    file.  By contrast, ``--output-directory`` is expanded and resolved from
    the invoking process before replacing only ``config.output.directory``.

    Examples
    --------
    A command-line invocation is schematic because it starts inference:

    .. code-block:: text

        psrspin run configs/psrspin.example.toml --output-directory runs/trial

    On success the immediate return code is zero and the resolved artifact
    directory is printed.  The runtime, not this wrapper, creates the persisted
    inference artifacts.
    """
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
