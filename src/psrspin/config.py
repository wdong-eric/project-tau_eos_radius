"""Versioned TOML configuration for the canonical single-pulsar runtime."""

from __future__ import annotations

import tomllib
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Annotated, Literal, assert_never

import numpy as np
import sympy
import tomlkit
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictFloat,
    StrictInt,
    StrictStr,
    field_validator,
    model_validator,
)

from psrspin.parameters import (
    LogUniformParameterSpec,
    ParameterSpec,
    UniformParameterSpec,
    match_parameter_pattern,
)
from psrspin.statespace._shapes import Array, Scalar


class _StrictModel(BaseModel):
    """Base class for all configuration models, with frozen instances, no NaN/Inf and no extra fields allowed."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class PartimInputConfig(_StrictModel):
    kind: Literal["partim"]
    parfile: Path
    timfile: Path
    timing_engine: Literal["tempo2", "pint"]
    feather_path: Path
    allow_reduced_precision: StrictBool = False
    ignore_first_days: StrictFloat = Field(
        default=0.0,
        ge=0.0,
        description="ignore TOAs within this many days of the first TOA",
    )


class FeatherConfig(_StrictModel):
    kind: Literal["feather"]
    path: Path
    ignore_first_days: StrictFloat = Field(
        default=0.0,
        ge=0.0,
        description="ignore TOAs within this many days of the first TOA",
    )


InputConfig = Annotated[PartimInputConfig | FeatherConfig, Field(discriminator="kind")]


class TorqueNoiseConfig(_StrictModel):
    """Declare expressions for the continuous-time torque-noise intensity.

    Rows and columns follow ``(xi_c, xi_s)``, the stochastic torques divided
    by the total moment of inertia. Each expression represents a covariance
    intensity in ``rad^2 s^-3``, multiplying the Dirac delta in the two-time
    noise covariance.

    Construction validates the 2-by-2 string structure. parse_covariance parses
    and simplifies the expressions and verifies symbolic symmetry. Numerical
    validity and positive semidefiniteness are checked separately.
    """

    covariance: tuple[
        tuple[StrictStr, StrictStr],
        tuple[StrictStr, StrictStr],
    ]

    def parse_covariance(self, symbols: Mapping[str, sympy.Expr]) -> sympy.Matrix:
        """Parse scalar covariance expressions and verify symbolic symmetry."""
        cov = sympy.Matrix(
            [
                [
                    sympy.simplify(sympy.sympify(entry, locals=dict(symbols)))
                    for entry in row
                ]
                for row in self.covariance
            ]
        )
        if not cov.is_symmetric():
            raise ValueError(
                f"torque-noise covariance must be symmetric: {self.covariance}"
            )
        return cov

    def compile_covariance(
        self, symbols: Mapping[str, sympy.Expr]
    ) -> tuple[tuple[str, ...], Callable[..., Array]]:
        cov = self.parse_covariance(symbols)
        arg_symbols = tuple(sorted(cov.free_symbols, key=lambda symbol: symbol.name))

        evaluate_cov = sympy.lambdify(arg_symbols, cov, modules="jax")
        param_names = tuple(symbol.name for symbol in arg_symbols)
        return param_names, evaluate_cov


class TwoComponentPhysicalConfig(_StrictModel):
    """Choose the two-component state coordinates and initial/timing priors.

    Defaults retain the original ``(phic, omgc, omgs)`` coordinates and explicit
    initial-lag and phase/spin/spin-down parameters. ``phic_omgc_xsdlag`` uses
    ``(phic, omgc, a)``, where ``a = x_s * (lag - omgc + omgs)``. It removes
    ``lag`` from the required parameters while keeping ``delta_lag_0`` in its
    physical, unscaled units whenever that initial departure is explicit.
    Coordinate choice does not change the meaning of either prior setting.
    """

    kind: Literal["two_component"]
    initial_delta_lag: Literal[
        "stationary_marginalized",
        "scaled_stationary_marginalized",
        "explicit_parameter",
    ] = "explicit_parameter"
    phase_spin_spindown: Literal[
        "improper_flat_marginalized", "explicit_parameters"
    ] = "explicit_parameters"
    state_coordinates: Literal["phic_omgc_omgs", "phic_omgc_xsdlag"] = "phic_omgc_omgs"
    torque_noise: TorqueNoiseConfig

    @property
    def marginalize_initial_delta_lag(self) -> bool:
        return (self.initial_delta_lag == "stationary_marginalized") or (
            self.initial_delta_lag == "scaled_stationary_marginalized"
        )

    @property
    def marginalize_phase_spin_spindown(self) -> bool:
        return self.phase_spin_spindown == "improper_flat_marginalized"


class OneComponentPhysicalConfig(_StrictModel):
    """If `phase_spin_spindown` is omitted, the default is to declare them as explicit parameters."""

    kind: Literal["one_component"]
    phase_spin_spindown: Literal[
        "improper_flat_marginalized", "explicit_parameters"
    ] = "explicit_parameters"

    @property
    def marginalize_phase_spin_spindown(self) -> bool:
        return self.phase_spin_spindown == "improper_flat_marginalized"


PhysicalConfig = Annotated[
    TwoComponentPhysicalConfig | OneComponentPhysicalConfig, Field(discriminator="kind")
]


class GaussianTimingConfig(_StrictModel):
    labels: tuple[StrictStr, ...]
    units: tuple[StrictStr, ...]
    covariance: tuple[tuple[StrictFloat, ...], ...]
    mode: Literal["gaussian_marginalized"] = "gaussian_marginalized"

    @model_validator(mode="after")
    def validate_coordinates(self):
        if not self.labels or len(self.labels) != len(self.units):
            raise ValueError(
                "timing-prior labels and units must be nonempty and aligned"
            )
        if len(set(self.labels)) != len(self.labels):
            raise ValueError("timing-prior labels must be unique")
        if any(not value.strip() for value in (*self.labels, *self.units)):
            raise ValueError("timing-prior labels and units must be nonblank")
        covariance = np.asarray(self.covariance, dtype=np.float64)
        if covariance.shape != (len(self.labels), len(self.labels)):
            raise ValueError("timing-prior covariance must match its labels")
        if not np.array_equal(covariance, covariance.T):
            raise ValueError("timing-prior covariance must be symmetric")
        try:
            np.linalg.cholesky(covariance)
        except np.linalg.LinAlgError as exc:
            raise ValueError("timing-prior covariance must be SPD") from exc
        return self


class FlatTimingConfig(_StrictModel):
    mode: Literal["improper_flat_marginalized"] = "improper_flat_marginalized"


TimingPriorConfig = Annotated[
    GaussianTimingConfig | FlatTimingConfig, Field(discriminator="mode")
]


class SelectedFourierGPConfig(_StrictModel):
    """One power-law GP shared by rows with any of the exact flag values.

    The frequency grid spans the full data set, including unselected rows.
    The selected responses are achromatic; amplitudes and slopes use the
    ordinary Discovery ``<pulsar>_<name>_log10_A`` and ``_gamma`` parameters.
    """

    name: StrictStr
    flag: StrictStr
    values: tuple[StrictStr, ...] = Field(min_length=1)
    n_fourier_modes: StrictInt = Field(gt=0)

    @model_validator(mode="after")
    def validate_identifiers(self):
        if any(not value.strip() for value in (self.name, self.flag, *self.values)):
            raise ValueError(
                "selected Fourier GP names, flags and values must be nonblank"
            )
        if len(set(self.values)) != len(self.values):
            raise ValueError("selected Fourier GP values must be distinct")
        if self.name in {"dmGP", "chromaticGP", "achromaticRobustnessGP"}:
            raise ValueError(
                "selected Fourier GP name collides with a built-in component"
            )
        return self


class LinearComponentsConfig(_StrictModel):
    n_dm_fourier_modes: StrictInt = Field(ge=0)
    n_chromatic_fourier_modes: StrictInt = Field(ge=0)
    n_achromatic_robustness_fourier_modes: StrictInt = Field(ge=0)
    timing: TimingPriorConfig = Field(default_factory=FlatTimingConfig)
    selected_fourier_gps: tuple[SelectedFourierGPConfig, ...] = ()

    @field_validator("selected_fourier_gps")
    @classmethod
    def validate_selected_names(cls, value):
        names = [component.name for component in value]
        if len(set(names)) != len(names):
            raise ValueError("selected Fourier GP names must be distinct")
        return value


class EcorrValueSelectionConfig(_StrictModel):
    """Select rows matching one exact flag-value pair."""

    kind: Literal["value"]
    flag: StrictStr
    value: StrictStr

    @model_validator(mode="after")
    def validate_flag_value(self):
        if not self.flag.strip() or not self.value.strip():
            raise ValueError(
                "flag and value for EcorrValueSelectionConfig must be nonblank"
            )
        return self


class EcorrAllValuesSelectionConfig(_StrictModel):
    """Declare a separate ECORR component for each observed flag value."""

    kind: Literal["all_values"]
    flag: StrictStr

    @model_validator(mode="after")
    def validate_flag_value(self):
        if not self.flag.strip():
            raise ValueError("flag for EcorrAllValuesSelectionConfig must be nonblank")
        return self


EcorrSelectionConfig = Annotated[
    EcorrValueSelectionConfig | EcorrAllValuesSelectionConfig,
    Field(discriminator="kind"),
]


class MeasurementConfig(_StrictModel):
    """Configure measurement groups and the EQUAD variance convention.

    ``selection_flag`` names the exact row-aligned flag used for mutually
    exclusive EFAC/EQUAD groups. Within each group, EFAC is dimensionless,
    while the nominal TOA uncertainty ``sigma_TOA`` and EQUAD are in seconds.
    The diagonal variance, in seconds squared, follows ``equad_convention``:

    ``t2equad``
        ``EFAC**2 * (sigma_TOA**2 + EQUAD**2)``. EFAC scales both the nominal
        TOA uncertainty and EQUAD. Discovery uses the ``_log10_t2equad`` suffix.
    ``tnequad``
        ``EFAC**2 * sigma_TOA**2 + EQUAD**2``. EFAC scales only the nominal
        TOA uncertainty. Discovery uses the ``_log10_tnequad`` suffix.

    Both logarithmic parameters represent ``log10(EQUAD / 1 second)``.
    ``ecorr_selection`` independently declares ECORR components. A ``value``
    entry selects one exact flag-value pair; an ``all_values`` entry requests
    one independent component per observed value of its flag. Flag names and
    values are preserved verbatim. The field is required; an empty sequence
    explicitly declares no ECORR. Distinct selections may overlap in rows,
    with their covariance contributions added. ECORR retains singleton epochs
    and is not included in either diagonal formula above.

    Parsing validates declaration structure. Checking flags against the data,
    expanding ``all_values``, and rejecting duplicate concrete pairs belong
    to the measurement adapter built during runtime assembly.

    ``parameters`` maps case-sensitive, whole-name glob patterns to validated
    prior or fixed-value declarations. Keys are preserved verbatim in resolved
    TOML. Matching occurs downstream against constructed measurement names.
    """

    equad_convention: Literal["t2equad", "tnequad"]
    selection_flag: StrictStr
    parameters: dict[StrictStr, ParameterSpec] = Field(default_factory=dict)
    ecorr_selection: tuple[EcorrSelectionConfig, ...]

    @model_validator(mode="after")
    def validate_settings(self):
        if not self.selection_flag.strip():
            raise ValueError("selection_flag must be nonblank")
        return self

    def parameter_specifications(
        self, parameter_names: tuple[str, ...]
    ) -> dict[str, ParameterSpec]:
        """Expand declarations against the complete set of measurement names.

        Every supplied name must match one pattern, and every pattern must be
        used. The returned mapping follows ``parameter_names`` order; stored
        declarations keep their original wildcard keys.

        Examples
        --------
        >>> measurement = MeasurementConfig(
        ...     selection_flag="be", equad_convention="t2equad",
        ...     ecorr_selection=(),
        ...     parameters={"*_efac": {"kind": "fixed", "value": 1.0}},
        ... )
        >>> specifications = measurement.parameter_specifications(
        ...     ("J1234+5678_A_efac", "J1234+5678_B_efac")
        ... )
        >>> tuple(specifications)
        ('J1234+5678_A_efac', 'J1234+5678_B_efac')
        >>> specifications["J1234+5678_B_efac"].value
        1.0
        """
        matched_patterns = {
            name: match_parameter_pattern(name, self.parameters)
            for name in parameter_names
        }
        unused = set(self.parameters) - set(matched_patterns.values())
        if unused:
            raise ValueError(f"unused measurement parameter patterns: {sorted(unused)}")
        return {
            name: self.parameters[pattern] for name, pattern in matched_patterns.items()
        }


class SamplingBoundsConfig(_StrictModel):
    """Declare a NUTS sampling interval for one uniform or log-uniform parameter.

    Expressions use other declared parameters and the selected parameter's
    native units. Omitted endpoints use its base-prior bounds. The NumPyro
    factory intersects the evaluated interval with the base support and adds
    the log of its retained prior mass to preserve the joint-conditioned target.

    The user must supply expressions defined on the relevant parent support
    whose intervals cover every covariance-valid value in the base prior.
    This coverage is not inferred or checked.
    """

    parameter: StrictStr
    lower: StrictStr | None = None
    upper: StrictStr | None = None

    @model_validator(mode="after")
    def validate_bounds_exist(self):
        if self.lower is not None or self.upper is not None:
            return self
        raise ValueError("sampling bounds require at least one of lower or upper")

    def compile_bounds(
        self,
        symbols: Mapping[str, sympy.Expr],
        prior: UniformParameterSpec | LogUniformParameterSpec,
    ) -> tuple[tuple[str, ...], Callable[..., tuple[Scalar, Scalar]]]:
        """Return sorted dependency names and a JAX evaluator of both endpoints.

        Omitted endpoints use ``prior``; intersection with its support happens
        in the NumPyro model. Undeclared and self-dependent symbols raise
        ``ValueError`` after symbolic simplification.
        """
        lower = sympy.simplify(
            sympy.sympify(
                prior.low if self.lower is None else self.lower, locals=dict(symbols)
            )
        )
        upper = sympy.simplify(
            sympy.sympify(
                prior.high if self.upper is None else self.upper, locals=dict(symbols)
            )
        )
        arg_symbols = tuple(
            sorted((lower.free_symbols | upper.free_symbols), key=lambda s: s.name)
        )
        parameter_names = tuple(symbol.name for symbol in arg_symbols)
        if unknown := set(parameter_names) - set(symbols):
            raise ValueError(
                f"sampling bounds reference undeclared parameters: {sorted(unknown)}"
            )
        if self.parameter in parameter_names:
            raise ValueError(
                f"sampling bounds for {self.parameter!r} cannot depend on itself"
            )

        evaluate_bounds = sympy.lambdify(arg_symbols, (lower, upper), modules="jax")
        return parameter_names, evaluate_bounds


class NUTSSamplerConfig(_StrictModel):
    backend: Literal["nuts"]
    seed: StrictInt = Field(ge=0)
    num_warmup: StrictInt = Field(ge=0)
    num_samples_per_chain: StrictInt = Field(gt=0)
    num_chains: StrictInt = Field(gt=0)
    chain_method: Literal["parallel", "sequential", "vectorized"]
    target_accept: StrictFloat = Field(gt=0.0, lt=1.0)
    checkpoint_every: StrictInt = Field(gt=0)
    reparameterization: SamplingBoundsConfig | None = None


class JaxnsSamplerConfig(_StrictModel):
    backend: Literal["jaxns"]
    seed: StrictInt = Field(ge=0)
    posterior_samples: StrictInt = Field(gt=0)
    root_alloc_degree_per_dim: StrictInt = Field(gt=0)
    # remaining-evidence fraction used to finish each depth pass
    dlogz: StrictFloat = Field(gt=0.0, lt=1.0)
    # target estimated standard deviation of log evidence
    logz_uncertainty: StrictFloat = Field(default=0.05, gt=0.0)
    checkpoint_every_s: StrictFloat = Field(default=1800.0, gt=0.0)
    allocation_target: Literal[
        "uniform", "evidence_improving", "posterior_improving"
    ] = "posterior_improving"
    # independent base-prior draws for estimating the probability P(C_xi is PSD)
    prior_mass_est_draws: StrictInt = Field(default=100_000, gt=0)


SamplerConfig = Annotated[
    NUTSSamplerConfig | JaxnsSamplerConfig, Field(discriminator="backend")
]


class OutputConfig(_StrictModel):
    directory: Path


class BackendConfig(_StrictModel):
    """Select numerical implementations used by the runtime."""

    whitening: Literal["jax", "rust_callback", "rust_ffi"] = "jax"


class RunConfig(_StrictModel):
    schema_version: Literal[3]
    input: InputConfig | None = None
    measurement: MeasurementConfig
    physical: PhysicalConfig
    linear_components: LinearComponentsConfig
    parameters: dict[str, ParameterSpec]
    sampler: SamplerConfig
    backend: BackendConfig = Field(default_factory=BackendConfig)
    output: OutputConfig

    @field_validator("schema_version", mode="before")
    @classmethod
    def validate_schema_version_type(cls, value):
        if type(value) is not int:
            raise ValueError("schema_version must be the integer 3")
        return value

    @field_validator("parameters")
    @classmethod
    def validate_parameter_names(cls, value):
        invalid = [
            name for name in value if not name.strip() or name.startswith("__psrspin_")
        ]
        if invalid:
            raise ValueError(f"invalid public parameter names: {invalid}")
        return value

    @model_validator(mode="after")
    def validate_physical_parameter_consistency(self):
        declared = set(self.parameters)
        required = set()
        marginalized = set()

        phase_spin_spindown = {"delta_phic_0", "delta_omgc_0", "delta_omgc_dot"}
        if self.physical.marginalize_phase_spin_spindown:
            marginalized.update(phase_spin_spindown)
        else:
            required.update(phase_spin_spindown)

        if self.physical.kind == "two_component":
            if self.physical.marginalize_initial_delta_lag:
                marginalized.add("delta_lag_0")
            else:
                required.add("delta_lag_0")

            multiplier = "initial_lag_variance_multiplier"
            if self.physical.initial_delta_lag == "scaled_stationary_marginalized":
                required.add(multiplier)
            elif multiplier in declared:
                raise ValueError(
                    f"{multiplier} requires "
                    "initial_delta_lag='scaled_stationary_marginalized'"
                )

            noise = self.physical.torque_noise
            symbols: dict[str, sympy.Symbol] = {
                name: sympy.Symbol(name, real=True) for name in declared
            }
            covariance = noise.parse_covariance(symbols)
            noise_parameter_names = {symbol.name for symbol in covariance.free_symbols}
            required.update(noise_parameter_names)

        missing_explicit = required - declared
        declared_marginalized = marginalized & declared
        if missing_explicit or declared_marginalized:
            raise ValueError(
                f"physical parameter declarations do not match [physical]: missing explicit parameters={sorted(missing_explicit)}, declared marginalized parameters={sorted(declared_marginalized)}"
            )
        return self


def _resolved(path: Path, base_directory: Path) -> Path:
    expanded = path.expanduser()
    if not expanded.is_absolute():
        expanded = base_directory / expanded
    return expanded.resolve()


def load_run_config(path: str | Path) -> RunConfig:
    """Read strict TOML and resolve every filesystem path against that file."""
    source = Path(path).expanduser().resolve()
    with source.open("rb") as stream:
        config = RunConfig.model_validate(tomllib.load(stream))
    base = source.parent

    input_config: InputConfig | None
    match config.input:
        case PartimInputConfig() as ptcfg:
            input_config = ptcfg.model_copy(
                update={
                    "parfile": _resolved(ptcfg.parfile, base),
                    "timfile": _resolved(ptcfg.timfile, base),
                    "feather_path": _resolved(ptcfg.feather_path, base),
                }
            )
        case FeatherConfig() as fcfg:
            input_config = fcfg.model_copy(update={"path": _resolved(fcfg.path, base)})
        case None:
            input_config = None
        case _:
            assert_never(config.input)

    output = config.output.model_copy(
        update={"directory": _resolved(config.output.directory, base)}
    )

    return config.model_copy(update={"input": input_config, "output": output})


def resolved_config_toml(config: RunConfig) -> str:
    """Serialize the configuration with its current path values as TOML."""
    return tomlkit.dumps(config.model_dump(mode="json", exclude_none=True))


__all__ = [
    "BackendConfig",
    "FeatherConfig",
    "InputConfig",
    "JaxnsSamplerConfig",
    "LinearComponentsConfig",
    "MeasurementConfig",
    "NUTSSamplerConfig",
    "OneComponentPhysicalConfig",
    "OutputConfig",
    "PartimInputConfig",
    "PhysicalConfig",
    "RunConfig",
    "SamplingBoundsConfig",
    "SelectedFourierGPConfig",
    "TimingPriorConfig",
    "TorqueNoiseConfig",
    "TwoComponentPhysicalConfig",
    "load_run_config",
    "resolved_config_toml",
]
