"""One-shot PINT preprocessing for a canonical prepared pulsar.

PINT and the PINT-specific Astropy machinery are imported lazily inside the
loader and its private helper functions.  The resulting
:class:`~psrspin.observations.data.SpinPulsar` wraps a Discovery Pulsar and
contains no live PINT objects, so likelihood and sampler code neither imports
nor calls PINT.

This boundary evaluates the supplied timing model once; it does not fit the
model.  Exact ``Offset``, ``F0``, and ``F1`` design columns are removed because
the physical state-space model owns those directions.  Other PINT timing
columns that are included by ``incfrozen=False`` remain in their original
labeled coordinates for downstream Gaussian or improper-flat marginalization.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from psrspin.observations.data import SpinPulsar

if TYPE_CHECKING:
    from pint.models.timing_model import TimingModel
    from pint.toa import TOAs

SECONDS_PER_DAY = 86400.0
_OWNED_TIMING_LABELS = frozenset({"Offset", "F0", "F1"})


def _unit_text(unit) -> str:
    """Render an Astropy unit with an explicit dimensionless token.

    PINT design-matrix units are retained as exact metadata strings.  Astropy
    normally renders a dimensionless unit as ``""``; replacing only that case
    with ``"dimensionless"`` distinguishes a real unit from missing metadata.

    Examples
    --------
    >>> import astropy.units as u
    >>> _unit_text(u.dimensionless_unscaled)
    'dimensionless'
    >>> _unit_text(u.s / u.Hz)
    's / Hz'
    """
    # Astropy renders dimensionless as an empty string; use an explicit token so
    # a dimensionless derivative is distinguishable from missing unit metadata.
    text = unit.to_string()
    return text if text else "dimensionless"


def _validate_scalar_narrowband_toas(toas) -> None:
    """Validate scalar narrowband rows and pulse-number coverage.

    The adapter rejects ``pp_dm``/``pp_dme`` wideband rows, mixed pulse-number
    coverage, and accepts all-or-none pulse-number coverage. Measurement flag
    selection and coverage are checked by the prepared pulsar's measurement
    view after preprocessing.

    Schematic example
    -----------------
    .. code-block:: python

        _validate_scalar_narrowband_toas(toas)

    Here ``toas`` is a PINT ``TOAs`` object with scalar narrowband rows and
    either complete or absent pulse numbers. The function returns ``None``.
    """
    n_rows = len(toas)
    wideband_rows = [
        row
        for row, flags in enumerate(toas.table["flags"])
        if "pp_dm" in flags or "pp_dme" in flags
    ]
    if wideband_rows:
        raise ValueError(
            "wideband TOAs are not supported by the scalar narrowband adapter; "
            f"found pp_dm/pp_dme flags on rows {wideband_rows}"
        )

    pulse_known = np.zeros(n_rows, dtype=bool)
    for row, flags in enumerate(toas.table["flags"]):
        pulse_known[row] |= "pn" in flags
    if "pulse_number" in toas.table.colnames:
        pulse_column = np.ma.asarray(toas.table["pulse_number"])
        pulse_data = np.asarray(pulse_column.filled(np.nan), dtype=np.float64)
        pulse_known |= ~np.ma.getmaskarray(pulse_column) & np.isfinite(pulse_data)
    if np.any(pulse_known) and not np.all(pulse_known):
        raise ValueError(
            "partial pulse-number coverage is ambiguous; provide pulse numbers "
            "for every TOA or for none"
        )


def _validate_fixed_model(model) -> None:
    """Reject PINT components that overlap psrspin parameter ownership.

    Phase offset is owned by the physical state model, while EFAC, EQUAD,
    ECORR, and GP noise are owned by the Discovery boundary.  This helper
    therefore rejects ``PhaseOffset``/``PHOFF`` and every PINT noise component.
    It does not fit the timing model or require all other timing parameters to
    be frozen; their unfrozen design columns can be retained for later linear
    marginalization.

    Examples
    --------
    >>> from types import SimpleNamespace
    >>> model = SimpleNamespace(components={}, NoiseComponent_list=[])
    >>> _validate_fixed_model(model) is None
    True
    """
    if "PhaseOffset" in model.components or hasattr(model, "PHOFF"):
        raise ValueError(
            "PINT PhaseOffset/PHOFF is not supported because phase offset is owned "
            "by the physical state model"
        )
    if model.NoiseComponent_list:
        names = [
            component.__class__.__name__ for component in model.NoiseComponent_list
        ]
        raise ValueError(
            "PINT noise/scaled-error components are not allowed; EFAC, EQUAD, "
            "ECORR, and GP noise are owned by Discovery: " + ", ".join(names)
        )


def _reject_legacy_scaled_error_commands(toas) -> None:
    """Reject legacy ``.tim`` commands that pre-scale nominal TOA errors.

    PINT applies ``EFAC``, ``EQUAD``, ``T2EFAC``, and ``T2EQUAD`` commands while
    parsing a timing file.  Accepting those already-scaled errors would overlap
    Discovery's measurement-noise ownership, so any such parsed command is a
    hard error.

    Examples
    --------
    >>> from types import SimpleNamespace
    >>> clean = SimpleNamespace(commands=[(["FORMAT", "1"], 1)])
    >>> _reject_legacy_scaled_error_commands(clean) is None
    True
    >>> scaled = SimpleNamespace(commands=[(["EFAC", "2.0"], 1)])
    >>> try:
    ...     _reject_legacy_scaled_error_commands(scaled)
    ... except ValueError as error:
    ...     message = str(error)
    >>> message.startswith("legacy .tim EFAC/EQUAD commands are not allowed")
    True
    """
    forbidden = {"EFAC", "EQUAD", "T2EFAC", "T2EQUAD"}
    commands = [
        tokens
        for tokens, _ in toas.commands
        if tokens and str(tokens[0]).upper() in forbidden
    ]
    if commands:
        rendered = ", ".join(" ".join(map(str, tokens)) for tokens in commands)
        raise ValueError(
            "legacy .tim EFAC/EQUAD commands are not allowed because PINT has "
            "already scaled the nominal errors before the psrspin boundary: " + rendered
        )


def load_spin_pulsar_from_pint(
    parfile: str | Path,
    timfile: str | Path,
    *,
    allow_reduced_precision: bool = False,
) -> SpinPulsar:
    """Evaluate a PINT model once and return a row-aligned SpinPulsar.

    The loader evaluates unweighted arithmetic-mean-centred ``modelF0``
    residuals and the native PINT design matrix without performing a fit.
    This centering defines the residual phase gauge; it does not change
    the physical propagation epoch.

    The adapter rejects PINT phase-offset and noise components, legacy
    timing-file error scaling, wideband rows, and ambiguous pulse-number
    coverage.

    When comparing with an uncentred gauge, translate any explicit
    ``delta_phic_0`` coordinate and its fixed value or bounded prior
    consistently with the removed mean.

    Exact ``Offset``, ``F0``, and ``F1`` columns are removed from that design
    because the physical state model owns phase, spin, and spin-down.  Other
    unfrozen columns retain PINT's labels, units, numerical sign, and mutual
    coordinate system for later Gaussian or improper-flat marginalization.

    Two relative clocks are kept distinct: ``pulsar.toas`` uses PINT's
    barycentric TOA before binary delays, while ``state_time_s`` subtracts the
    full timing-model delay and sets the physical propagation epoch.  Both are
    measured from the same internal long-double preprocessing origin, which is
    not stored in the returned data.

    A single stable sort by ``state_time_s`` is applied to every row product,
    including every flag array. PINT's resolved flags are copied with missing
    values represented by ``None``; PINT may already have consumed ``pn`` and
    ``padd`` into phase columns. Measurement selection is applied downstream.

    Timing-environment settings are resolved by PINT from the supplied
    .par file and its ordinary defaults.
    No timing-model fit is performed.

    Schematic example
    -----------------
    Real PINT inputs and timing artifacts are required, so this is a schematic
    integration example rather than a doctest:

    .. code-block:: python

        spin_pulsar = load_spin_pulsar_from_pint(
            "source.par",
            "source.tim",
        )
        assert spin_pulsar.pulsar.residuals.shape == (spin_pulsar.n_rows,)
        assert np.all(np.diff(spin_pulsar.state_time_s) >= 0.0)

    The returned SpinPulsar is the immediate output. Discovery covariance
    terms, Kalman measurement blocks, and likelihood values are built downstream.
    """
    model, toas = _load_prepared_pint_inputs(
        parfile, timfile, allow_reduced_precision=allow_reduced_precision
    )

    # Keep every PINT import on this side of the fixed-data boundary.
    import astropy.units as u
    from discovery.pulsar import Pulsar
    from pint.residuals import Residuals

    # PINT 1.1.6's AbsPhase.get_TZR_toa omits the requested BIPM version.
    # Our existing phase centering removes the resulting common TZR phase
    # offset; observation clock corrections still follow the timing model.
    # TODO: resolve TZR clock propagation before supporting uncentred/absolute phase.
    residuals = Residuals(toas, model, subtract_mean=True, use_weighted_mean=False)
    residual_s = np.asarray(
        residuals.calc_time_resids(calctype="modelF0").to_value(u.s),
        dtype=np.float64,
    )
    nominal_uncertainty_s = np.asarray(
        toas.get_errors().to_value(u.s), dtype=np.float64
    )
    frequency_mhz = np.asarray(toas.get_freqs().to_value(u.MHz), dtype=np.float64)

    design, design_labels, design_units = model.designmatrix(
        toas, incfrozen=False, incoffset=True
    )
    labels = tuple(design_labels)
    keep = np.asarray(
        [label not in _OWNED_TIMING_LABELS for label in labels], dtype=bool
    )
    retained_labels = tuple(
        label for label in labels if label not in _OWNED_TIMING_LABELS
    )
    retained_units = tuple(
        _unit_text(unit)
        for label, unit in zip(labels, design_units, strict=True)
        if label not in _OWNED_TIMING_LABELS
    )
    retained_design = np.asarray(design[:, keep], dtype=np.float64)

    tdb_mjd = np.asarray(toas.table["tdbld"], dtype=np.longdouble)
    full_delay_day = np.asarray(model.delay(toas).to_value(u.day), dtype=np.longdouble)
    state_mjd = tdb_mjd - full_delay_day
    ssb_mjd = np.asarray(
        model.get_barycentric_toas(toas).to_value(u.day), dtype=np.longdouble
    )
    # Apply one stable physical-time permutation to every row product exactly once.
    order = np.argsort(state_mjd, kind="stable")
    origin_mjd_tdb = np.longdouble(state_mjd[order[0]])
    seconds_per_day = np.longdouble(SECONDS_PER_DAY)
    state_time_s = np.asarray(
        (state_mjd - origin_mjd_tdb) * seconds_per_day, dtype=np.float64
    )
    ssb_toa_s = np.asarray(
        (ssb_mjd - origin_mjd_tdb) * seconds_per_day, dtype=np.float64
    )

    f0_hz = float(model.F0.quantity.to_value(u.Hz))
    omega_ref_rad_s = 2.0 * np.pi * f0_hz

    sky_position_icrs = np.asarray(
        model.ssb_to_psb_xyz_ICRS().to_value(u.dimensionless_unscaled),
        dtype=np.float64,
    )

    discovery_psr = Pulsar()
    discovery_psr.name = model.PSR.value
    discovery_psr.residuals = residual_s[order]
    discovery_psr.toas = ssb_toa_s[order]
    discovery_psr.toaerrs = nominal_uncertainty_s[order]
    discovery_psr.freqs = frequency_mhz[order]
    discovery_psr.pos = sky_position_icrs
    discovery_psr.Mmat = retained_design[order]
    discovery_psr.fitpars = retained_labels
    discovery_psr.flags = {
        flag_name: np.asarray(toas.get_flag_value(flag_name)[0], dtype=object)[order]
        for flag_name in sorted(toas.get_all_flags())
    }

    return SpinPulsar(
        discovery_psr, state_time_s[order], omega_ref_rad_s, retained_units
    )


def _load_prepared_pint_inputs(
    parfile: str | Path,
    timfile: str | Path,
    *,
    allow_reduced_precision: bool = False,
) -> tuple[TimingModel, TOAs]:
    """Load and validate prepared native PINT inputs without fitting."""
    # Require extended ``longdouble`` precision unless explicitly waived.
    if (
        np.finfo(np.longdouble).nmant <= np.finfo(np.float64).nmant
        and not allow_reduced_precision
    ):
        raise RuntimeError(
            "np.longdouble does not provide more precision than float64 on this platform. Re-run only for an explicitly accepted diagnostic/test with allow_reduced_precision=True; production timing preprocessing should use an extended-precision platform."
        )
    par_path = Path(parfile)
    tim_path = Path(timfile)
    if not par_path.is_file():
        raise FileNotFoundError(f"PINT parfile does not exist: {par_path}")
    if not tim_path.is_file():
        raise FileNotFoundError(f"PINT timfile does not exist: {tim_path}")

    from pint.models import get_model_and_toas

    model, toas = get_model_and_toas(
        par_path,
        tim_path,
        usepickle=False,
        tdb_method="default",
        include_pn=True,
        limits="error",
        allow_tcb=False,
        allow_T2=False,
        planets=True,
    )
    _validate_fixed_model(model)
    _reject_legacy_scaled_error_commands(toas)
    _validate_scalar_narrowband_toas(toas)

    return model, toas


__all__ = ["load_spin_pulsar_from_pint"]
