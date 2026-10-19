"""Command-line interface for psrspin inference and posterior plotting.

``psrspin run`` executes one configuration with par/tim or prepared Feather input.
``psrspin corner`` loads posterior samples from a completed run directory and either displays or saves a corner plot.
Scientific model, noise, prior, and sampler settings remain in the validated TOML configuration.
"""

import argparse
from pathlib import Path
from typing import assert_never


def _parser() -> argparse.ArgumentParser:
    """Build the ``psrspin run`` and ``psrspin corner`` command-line parser.

    Examples
    --------
    Parsing is deterministic and does not read the configuration file:

    >>> args = _parser().parse_args(["run", "example.toml", "--no-progress"])
    >>> (args.command, args.config.name, args.no_progress)
    ('run', 'example.toml', True)
    """
    parser = argparse.ArgumentParser(prog="psrspin")
    commands = parser.add_subparsers(dest="command", required=True)
    # run command
    run = commands.add_parser(
        "run",
        help="run one TOML configuration with par/tim or Feather input",
        description="Run one TOML configuration with par/tim or Feather input.",
    )
    _ = run.add_argument("config", type=Path)
    _ = run.add_argument(
        "--output-directory",
        type=Path,
        help="operational output-path override; model settings remain in TOML",
    )
    _ = run.add_argument("--no-progress", action="store_true")
    _ = run.add_argument(
        "--ignore-first-days",
        type=float,
        metavar="DAYS",
        help="override [input].ignore_first_days (elapsed days) to skip early TOAs in the run",
    )
    # corner plot command
    corner = commands.add_parser(
        "corner",
        help="plot posterior samples from a completed run",
        description="Plot posterior samples from a completed psrspin run directory.",
    )
    _ = corner.add_argument("run_directory", type=Path)
    _ = corner.add_argument(
        "--save-to",
        type=Path,
        help="save the corner plot to this path. If not provided, the plot will be displayed.",
    )
    _ = corner.add_argument(
        "--parameters",
        type=str,
        nargs="+",
        help="Specify which parameters to include in the corner plot. If not provided, all parameters will be included.",
    )
    return parser


def _execute(config, *, progress_bar: bool) -> None:
    """Assemble and run one already validated configuration.

    Imports are deferred so that parser/help use does not import the JAX and sampler stack.
    The immediate call builds :class:`~psrspin.runtime.RuntimeComponents`
    and delegates artifact persistence to :func:`~psrspin.runtime.run_configured_runtime`.

    Examples
    --------
    The internal flow is schematic because it runs the selected sampler:

    .. code-block:: python

        _execute(config, progress_bar=False)

    The return value is ``None``; posterior and provenance artifacts are written by the delegated runtime.
    """
    from psrspin.runtime import build_runtime, run_configured_runtime

    run_configured_runtime(build_runtime(config), progress_bar=progress_bar)


def _plot_corner(
    run_directory: Path,
    *,
    save_to: Path | None = None,
    include_parameters: list[str] | None = None,
) -> None:
    """Plot posterior samples from a completed run.

    Imports are deferred so that parser/help use does not import the plotting stack.
    The immediate call loads the persisted posterior samples and delegates
    plotting to :func:`~psrspin.inference.plots.make_cornerplot`.
    Each plotted coordinate uses its exact physical/linear prior or its sole
    matching measurement declaration. Subset selection leaves other patterns
    unused; resolving these priors never reconstructs the timing model.

    Examples
    --------
    The internal flow is schematic because it plots the selected sampler:

    .. code-block:: python

        _plot_corner(Path("runs/trial"), save_to=Path("corner.png"))

    The return value is ``None``; the plot is either displayed or saved to disk.
    """
    import arviz as az
    import matplotlib.pyplot as plt

    from psrspin.config import load_run_config
    from psrspin.inference.plots import PHYSICAL_LATEX_LABELS, make_cornerplot
    from psrspin.parameters import match_parameter_pattern

    output_path = save_to.expanduser().resolve() if save_to is not None else None
    run_dir = run_directory.expanduser().resolve()
    config_path = run_dir / "resolved_config.toml"
    samples_path = run_dir / "samples.nc"
    if not config_path.exists() or not samples_path.exists():
        raise FileNotFoundError(
            f"Run directory {run_dir} is missing local artifacts.  Please ensure that the run completed successfully."
        )
    local_config = load_run_config(config_path)
    local_idata = az.from_netcdf(samples_path)

    # only include parameters that are in the include_parameters and sampled_names lists
    sampled_names = (
        list(local_idata.posterior.data_vars)
        if include_parameters is None
        else include_parameters
    )
    plot_idata = local_idata.copy()
    plot_idata.posterior = plot_idata.posterior[sampled_names]

    param_specs = local_config.parameters.copy()
    for name in sampled_names:
        if name not in param_specs:
            pattern = match_parameter_pattern(name, local_config.measurement.parameters)
            param_specs[name] = local_config.measurement.parameters[pattern]
    prior_support = {}
    prior_axis_scales = {}
    for name in sampled_names:
        spec = param_specs[name]
        if spec.kind == "uniform":
            prior_axis_scales[name] = "linear"
        elif spec.kind == "log_uniform":
            prior_axis_scales[name] = "log"
        elif spec.kind == "fixed":
            raise ValueError(
                f"posterior variable {name!r} is declared fixed in resolved_config.toml"
            )
        else:
            assert_never(spec)
        prior_support[name] = (spec.low, spec.high)

    make_cornerplot(
        idata=plot_idata,
        out_path=output_path,
        prior_support=prior_support,
        prior_axis_scales=prior_axis_scales,
        latex_labels=PHYSICAL_LATEX_LABELS,
        divergences=True,
        title_fmt=".3g",
        plot_datapoints=True,
        fill_contours=True,
        max_n_ticks=4,
        use_math_text=True,
    )
    if save_to is None:
        plt.show()
    else:
        print(f"Saved corner plot to {output_path}")


def main(argv: list[str] | None = None) -> int:
    """Dispatch a configured inference run or completed-run corner plot.

    Paths inside a run TOML are resolved relative to that configuration file.
    Command-line output paths are expanded and resolved from the invoking process.

    ``run`` executes inference and writes the configured run artifacts.
    ``corner`` loads ``resolved_config.toml`` and ``samples.nc`` from an existing run directory, then displays the figure or saves it to ``--save-to``.

    Return zero after the selected command completes successfully.
    """
    from psrspin.config import load_run_config

    args = _parser().parse_args(argv)
    if args.command == "run":
        config = load_run_config(args.config)
        if args.ignore_first_days is not None:
            if config.input is None:
                raise ValueError("--ignore-first-days requires a configured input")
            source = type(config.input).model_validate(
                {
                    **config.input.model_dump(),
                    "ignore_first_days": args.ignore_first_days,
                }
            )
            config = config.model_copy(update={"input": source})
        if args.output_directory is not None:
            output = config.output.model_copy(
                update={"directory": args.output_directory.expanduser().resolve()}
            )
            config = config.model_copy(update={"output": output})
        _execute(config, progress_bar=not args.no_progress)
        print(f"Saved run artifacts to {config.output.directory}")

    elif args.command == "corner":
        _plot_corner(
            args.run_directory, save_to=args.save_to, include_parameters=args.parameters
        )
    return 0


__all__ = ["main"]


if __name__ == "__main__":
    raise SystemExit(main())
