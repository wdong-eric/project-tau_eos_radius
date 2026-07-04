from __future__ import annotations

import argparse
import configparser
from pathlib import Path
from typing import Any


class PipelineCLI:
    """Command line interface for the per-pulsar analysis pipeline."""

    MODEL_CHOICES = ("wtn1c", "strn1c", "strn2c")

    # Map CLI argument names to (section, key, cast_type)
    CONFIG_MAPPABLES: dict[str, tuple[str, str, type]] = {
        "model": ("model_spec", "name", str),
        "parfile": ("data_spec", "parfile", str),
        "dmx_parfile": ("data_spec", "dmx_parfile", str),
        "timfile": ("data_spec", "timfile", str),
        "data_mode": ("data_spec", "data_mode", str),
        "dm_process": ("data_spec", "dm_process", str),
        "numeric_impl": ("data_spec", "numeric_impl", str),
        "tempo_residual": ("data_spec", "tempo_residual", bool),
        "tie_initial_spin_offsets": ("data_spec", "tie_initial_spin_offsets", bool),
        "force_global_system_tag": ("data_spec", "force_global_system_tag", bool),
        "num_warmup": ("sampler_config", "num_warmup", int),
        "num_samples": ("sampler_config", "num_samples", int),
        "posterior_resample_count": (
            "sampler_config",
            "posterior_resample_count",
            str,
        ),
        "num_chains": ("sampler_config", "num_chains", int),
        "seed": ("sampler_config", "seed", int),
        "sampler_backend": ("sampler_config", "sampler_backend", str),
        "num_live_points": ("sampler_config", "num_live_points", int),
        "nested_dlogz": ("sampler_config", "nested_dlogz", float),
        "acceptance_prob": ("sampler_config", "acceptance_prob", float),
    }

    def __init__(self, argv: list[str] | None = None):
        """
        Command line interface for the per-pulsar analysis pipeline.
        This class handles the command line arguments and validates them.
        """
        self.parser = argparse.ArgumentParser(
            description="Per-pulsar Analysis pipeline"
        )
        self._add_inicfg_args()
        self._add_model_args()
        self._add_common_args()
        self._add_output_args()
        self._add_sampler_args()
        self._add_prior_args()
        self._add_diagnostic_args()

        self.args = self.parser.parse_args(argv)
        # set the interpolation to ExtendedInterpolation to allow referencing variables in different sections
        self.src_config = configparser.ConfigParser(
            interpolation=configparser.ExtendedInterpolation(), allow_no_value=True
        )

        self.local_cfg_path = (
            Path(self.args.out_directory).expanduser() / f"{self.args.tag}_cfg.ini"
        )

        # Precedence is "previous run snapshot < explicit config overlays < current CLI"
        # so re-running a tag behaves like resuming the last known configuration.
        self.load_config(self.local_cfg_path)
        if self.args.src_config:
            cfgs = [cfg for sub in self.args.src_config for cfg in sub]
            self.load_config(cfgs)

        self._bootstrap_sections()
        self._merge_cli_overrides()
        self._resolve_effective_args_from_config()
        self._validate_args(self.args)
        self.write_config(self.local_cfg_path)

    def _add_inicfg_args(self):
        inicfg = self.parser.add_argument_group("Configuration File")
        inicfg.add_argument(
            "--src_config",
            "-c",
            help=(
                "Path(s) to config .ini file(s). Multiple files can be supplied; "
                "later files override earlier ones (see the configparser documentation)."
            ),
            default=[],
            nargs="*",
            action="append",
            type=str,
        )

    def _add_model_args(self):
        model = self.parser.add_argument_group("Model Specification")
        model.add_argument(
            "--model",
            type=str,
            default=None,
            choices=self.MODEL_CHOICES,
            help="Timing-noise model to run.",
        )

    def _add_common_args(self):
        common = self.parser.add_argument_group("Data Specification")
        common.add_argument(
            "--parfile",
            type=str,
            default=None,
            help="Path to the parameter par file (required on first run per target).",
        )
        common.add_argument(
            "--dmx_parfile",
            type=str,
            default=None,
            help=(
                "Optional path to a DMX-bearing par file used only for DMX metadata "
                "parsing. Defaults to --parfile."
            ),
        )
        common.add_argument(
            "--timfile",
            type=str,
            default=None,
            help="Path to the TOAs tim file (required on first run per target).",
        )
        common.add_argument(
            "--data_mode",
            type=str,
            default=None,
            choices=["nb", "wb"],
            help="Observation mode: narrowband multichannel TOAs or wideband joint phase+DM.",
        )
        common.add_argument(
            "--numeric_impl",
            default=None,
            choices=["numpy", "jax"],
            help="Numerical implementation to use",
        )
        common.add_argument(
            "--dm_process",
            type=str,
            default=None,
            choices=["rw", "ou"],
            help="DM process model: random walk ('rw') or finite-timescale OU ('ou').",
        )
        common.add_argument(
            "--tempo_residual",
            action=argparse.BooleanOptionalAction,
            default=True,
            help="Use tempo phase residuals instead of pulse-number phase.",
        )
        common.add_argument(
            "--tie_initial_spin_offsets",
            action=argparse.BooleanOptionalAction,
            default=True,
            help=(
                "Tie delta_omgs_0 to delta_omgc_0 - lag. Disable this only when "
                "sampling or fixing delta_omgs_0 explicitly."
            ),
        )
        common.add_argument(
            "--force_global_system_tag",
            action=argparse.BooleanOptionalAction,
            default=False,
            help=(
                "Force every TOA system tag to be GLOBAL instead of using "
                "extracted backend/system flags."
            ),
        )

    def _add_output_args(self):
        output = self.parser.add_argument_group("Output Configuration")
        output.add_argument(
            "--out_directory", help="Output directory", default="./outdir/", type=str
        )
        output.add_argument(
            "--tag",
            help="Tag used in saved outputs/config snapshot",
            default="default_tag",
            type=str,
        )

    def _add_sampler_args(self):
        sampler = self.parser.add_argument_group("Sampler Configuration")
        sampler.add_argument(
            "--sampler_backend",
            type=str,
            default=None,
            choices=["nuts", "nested"],
            help="Sampler backend.",
        )
        sampler.add_argument(
            "--num_warmup", type=int, default=None, help="Number of warmup steps"
        )
        sampler.add_argument(
            "--num_samples", type=int, default=None, help="Number of posterior samples"
        )
        sampler.add_argument(
            "--posterior_resample_count",
            type=str,
            default=None,
            help=(
                "Nested equal-weight posterior resample count. Use a positive integer "
                "or 'ess'. If omitted for nested sampling, --num_samples is used."
            ),
        )
        sampler.add_argument(
            "--num_chains", type=int, default=None, help="Number of chains"
        )
        sampler.add_argument("--seed", type=int, default=None, help="Random seed")
        sampler.add_argument(
            "--acceptance_prob",
            type=float,
            default=None,
            help="Target NUTS acceptance probability (0 < value < 1).",
        )
        sampler.add_argument(
            "--num_live_points",
            type=int,
            default=None,
            help="Nested sampler live-point count.",
        )
        sampler.add_argument(
            "--nested_dlogz",
            type=float,
            default=None,
            help="Nested sampler termination threshold on remaining evidence uncertainty.",
        )

    def _add_prior_args(self):
        prior = self.parser.add_argument_group("Prior Configuration")
        prior.add_argument(
            "--prior",
            action="append",
            default=[],
            help=(
                "Prior override as 'name=kind,...'. "
                "Repeatable, e.g. --prior EFAC=u,0,4 --prior EQUAD=fixed,0.0"
            ),
        )

    def _add_diagnostic_args(self):
        diag = self.parser.add_argument_group("Diagnostics")
        diag.add_argument(
            "--diagnostics_only",
            action="store_true",
            help="Skip NUTS and regenerate diagnostics from saved samples.",
        )
        diag.add_argument(
            "--samples_path",
            type=str,
            default=None,
            help=(
                "Path to saved samples .nc (InferenceData NetCDF) for diagnostics-only runs. "
                "Default: <out_directory>/samples.nc"
            ),
        )
        diag.add_argument(
            "--diagnostic_point",
            type=str,
            default="median",
            choices=["median", "mean"],
            help="Posterior point estimator for state diagnostics.",
        )

    def _bootstrap_sections(self):
        """Ensure all mappable sections exist in the config"""
        for section, _, _ in self.CONFIG_MAPPABLES.values():
            if not self.src_config.has_section(section):
                self.src_config.add_section(section)

    def _set_config_value(self, section: str, key: str, value: Any):
        if isinstance(value, bool):
            self.src_config.set(section, key, "true" if value else "false")
        else:
            self.src_config.set(section, key, str(value))

    def _read_config_value(self, section: str, key: str, cast: type):
        if not self.src_config.has_option(section, key):
            return None
        if cast is bool:
            return self.src_config.getboolean(section, key)
        if cast is int:
            return self.src_config.getint(section, key)
        if cast is float:
            return self.src_config.getfloat(section, key)
        return self.src_config.get(section, key)

    def _merge_cli_overrides(self):
        """Write explicitly provided CLI values into the merged config."""
        for arg_name, (section, key, _cast) in self.CONFIG_MAPPABLES.items():
            cli_value = getattr(self.args, arg_name, None)
            if cli_value is not None:
                self._set_config_value(section, key, cli_value)

        if self.args.prior:
            if not self.src_config.has_section("priors"):
                self.src_config.add_section("priors")
            for entry in self.args.prior:
                name, value = self._parse_prior_override(entry)
                self.src_config.set("priors", name, value)

    @staticmethod
    def _parse_prior_override(entry: str) -> tuple[str, str]:
        if "=" not in entry:
            raise ValueError(
                f"Invalid --prior '{entry}'. Expected format: name=kind,..."
            )
        name, value = entry.split("=", 1)
        name = name.strip()
        value = value.strip()
        if not name or not value:
            raise ValueError(
                f"Invalid --prior '{entry}'. Expected format: name=kind,..."
            )
        return name, value

    def _resolve_effective_args_from_config(self):
        """Fill missing CLI fields from merged config so args reflect effective run state."""
        for arg_name, (section, key, cast) in self.CONFIG_MAPPABLES.items():
            if getattr(self.args, arg_name, None) is not None:
                continue
            # Only backfill values the user did not supply this run.
            cfg_value = self._read_config_value(section, key, cast)
            if cfg_value is not None:
                setattr(self.args, arg_name, cfg_value)
        if self.args.sampler_backend is None:
            self.args.sampler_backend = "nuts"
            self._set_config_value("sampler_config", "sampler_backend", "nuts")
        if self.args.model is None:
            self.args.model = "strn1c"
            self._set_config_value("model_spec", "name", self.args.model)

    def _validate_args(self, args):
        if args.parfile is None or args.timfile is None:
            raise ValueError(
                "Missing required data files: parfile/timfile must be provided either "
                "via CLI (--parfile/--timfile), --src_config, or an existing tag_cfg.ini."
            )

        if not Path(args.parfile).expanduser().exists():
            raise FileNotFoundError(f"Par file not found: {args.parfile}")
        if args.dmx_parfile is not None and not Path(args.dmx_parfile).expanduser().exists():
            raise FileNotFoundError(f"DMX par file not found: {args.dmx_parfile}")
        if not Path(args.timfile).expanduser().exists():
            raise FileNotFoundError(f"Tim file not found: {args.timfile}")

        if args.diagnostics_only:
            if args.samples_path is not None:
                suffix = Path(args.samples_path).suffix.lower()
                if suffix != ".nc":
                    raise ValueError(
                        "--samples_path must point to a '.nc' NetCDF file in diagnostics-only mode."
                    )
            return

        required_always = {
            "numeric_impl": args.numeric_impl,
        }
        missing_always = [k for k, v in required_always.items() if v is None]
        if missing_always:
            raise ValueError(
                "Missing required runtime options: "
                + ", ".join(missing_always)
                + ". Provide them via CLI, --src_config, or an existing tag_cfg.ini."
            )

        if args.model not in self.MODEL_CHOICES:
            expected = "', '".join(self.MODEL_CHOICES)
            raise ValueError(f"Unknown model '{args.model}'. Expected '{expected}'.")

        if args.numeric_impl != "jax":
            raise ValueError(f"model='{args.model}' requires numeric_impl='jax'.")
        if args.data_mode not in (None, "nb"):
            raise ValueError(
                f"model='{args.model}' currently supports data_mode='nb' only."
            )

        required_sampler = {
            "seed": args.seed,
        }
        if args.sampler_backend == "nuts":
            required_sampler["num_samples"] = args.num_samples
            required_sampler["num_warmup"] = args.num_warmup
            required_sampler["num_chains"] = args.num_chains
        elif args.posterior_resample_count is None:
            required_sampler["num_samples"] = args.num_samples
        missing_runtime = [k for k, v in required_sampler.items() if v is None]
        if missing_runtime:
            raise ValueError(
                "Missing required runtime options: "
                + ", ".join(missing_runtime)
                + ". Provide them via CLI, --src_config, or an existing tag_cfg.ini."
            )

        if args.posterior_resample_count is not None:
            if args.sampler_backend != "nested":
                raise ValueError(
                    "--posterior_resample_count is only valid with sampler_backend='nested'."
                )
            self._validate_posterior_resample_count(args.posterior_resample_count)
        if args.acceptance_prob is not None and not (0.0 < args.acceptance_prob < 1.0):
            raise ValueError("--acceptance_prob must be between 0 and 1 (exclusive).")
        if args.num_live_points is not None and args.num_live_points <= 0:
            raise ValueError("--num_live_points must be positive.")
        if args.nested_dlogz is not None and args.nested_dlogz <= 0.0:
            raise ValueError("--nested_dlogz must be positive.")

    @staticmethod
    def _validate_posterior_resample_count(value: str) -> None:
        cleaned = value.strip().lower()
        if cleaned == "ess":
            return
        try:
            count = int(cleaned)
        except ValueError as exc:
            raise ValueError(
                "--posterior_resample_count must be a positive integer or 'ess'."
            ) from exc
        if count <= 0:
            raise ValueError("--posterior_resample_count must be positive.")

    def load_config(self, config_path):
        """Load config from one file path or a list of file paths."""
        self.src_config.read(config_path)

    def write_config(self, output_path: str | Path):
        """Persist effective merged config to output path."""
        path = Path(output_path).expanduser()
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as configfile:
            self.src_config.write(configfile)
