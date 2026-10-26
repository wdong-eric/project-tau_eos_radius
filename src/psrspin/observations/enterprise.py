from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from psrspin.io import atomic_destination
from psrspin.observations.data import SECONDS_PER_DAY
from psrspin.observations.feather import FeatherMetadata, augment_enterprise_feather

if TYPE_CHECKING:
    from enterprise.pulsar import PintPulsar, Tempo2Pulsar

def _prepare_pint_feather_fields(psr: PintPulsar) -> tuple[np.ndarray, FeatherMetadata]:
    from astropy import units as u

    tdb_mjd = np.asarray(psr.pint_toas.table["tdbld"], dtype=np.longdouble)
    full_delay_day = np.asarray(
        psr.model.delay(psr.pint_toas).to_value(u.day), dtype=np.longdouble
    )
    emission_mjd = tdb_mjd - full_delay_day
    origin_mjd = emission_mjd.min()
    state_time_s = np.asarray(
        (emission_mjd - origin_mjd) * np.longdouble(SECONDS_PER_DAY), dtype=np.float64
    )
    state_time_s = state_time_s[psr._isort]

    feather_meta = FeatherMetadata(
        schema_version=1,
        timing_engine="pint",
        time_origin_mjd=str(origin_mjd),
        omega_ref_rad_s=psr.model.F0.quantity.to_value(u.Hz) * 2 * np.pi,
        timing_design_units=[_unit_text(unit) for unit in psr.designmatrix_units],
    )

    return (state_time_s, feather_meta)

def _prepare_tempo2_feather_fields(
    psr: Tempo2Pulsar,
) -> tuple[np.ndarray, FeatherMetadata, np.ndarray]:
    t2psr = psr.t2pulsar

    # toas() exposes bat; DSHK adds a secular-motion delay between bat and bbat.
    # Without DSHK, bat equals the bbat used by Tempo2's spin-phase calculation.
    if "DSHK" in t2psr.pars(which="set"):
        raise NotImplementedError(
            "Tempo2 emission times with DSHK require the secular-motion correction."
        )

    t2psr.residuals()  # Refresh barycentric times and the signed binary correction.
    # T2model.C returns torb = -d2bar, so emission time is bbat + torb/day.
    # Tempo2 2025.02.1 and upstream b74248f78eca instead store bbat - torb/day
    # in pet, which libstempo.pets() exposes. Use the phase calculation's sign
    # directly; shifting the origin cannot remove this orbital-time error.
    # Source: https://bitbucket.org/psrsoft/tempo2/src/b74248f78eca/formResiduals.C#lines-507:511
    emission_mjd = t2psr.toas(updatebats=False) + t2psr.binarydelay() / np.longdouble(
        SECONDS_PER_DAY
    )

    keep = (t2psr.deleted == 0)[psr.isort]
    state_time_mjd = emission_mjd[psr.isort][keep]
    origin_mjd = state_time_mjd.min()
    state_time_s = np.asarray(
        (state_time_mjd - origin_mjd) * np.longdouble(SECONDS_PER_DAY), dtype=np.float64
    )
    feather_meta = FeatherMetadata(
        schema_version=1,
        timing_engine="tempo2",
        time_origin_mjd=str(origin_mjd),
        omega_ref_rad_s=float(2 * np.pi * t2psr["F0"].val),
        timing_design_units=None,
    )

    return (state_time_s, feather_meta, keep)

def export_tempo2_feather(
    parfile: str | Path,
    timfile: str | Path,
    path: str | Path,
    *,
    allow_reduced_precision: bool = False,
) -> None:
    import pyarrow as pa
    from pyarrow import feather

    psr = _load_tempo2_pulsar(
        parfile, timfile, allow_reduced_precision=allow_reduced_precision
    )
    state_time_s, feather_meta, keep = _prepare_tempo2_feather_fields(psr)
    with atomic_destination(Path(path)) as tmp:
        psr.to_feather(tmp)
        table = feather.read_table(tmp)
        table = table.filter(pa.array(keep))

        residual_s = table["residuals"].to_numpy()
        table = table.set_column(
            table.column_names.index("residuals"),
            "residuals",
            pa.array(residual_s - residual_s.mean()),
        )

        feather.write_feather(table, tmp)
        augment_enterprise_feather(tmp, state_time_s, feather_meta)


def export_pint_feather(
    parfile: str | Path,
    timfile: str | Path,
    path: str | Path,
    *,
    allow_reduced_precision: bool = False,
) -> None:
    import pyarrow as pa
    from pyarrow import feather

    psr = _load_pint_pulsar(
        parfile, timfile, allow_reduced_precision=allow_reduced_precision
    )
    toas = psr.pint_toas
    state_time_s, feather_meta = _prepare_pint_feather_fields(psr)

    with atomic_destination(Path(path)) as tmp:
        psr.to_feather(tmp)
        table = feather.read_table(tmp)

        for name in sorted(toas.get_all_flags()):
            native_flags = toas.get_flag_value(name)[0]
            vals = np.asarray(native_flags, dtype=object)[psr._isort]
            col_name = f"flags_{name}"
            col_idx = table.column_names.index(col_name)
            table = table.set_column(
                col_idx, col_name, pa.array(vals, type=pa.string())
            )
        feather.write_feather(table, tmp)

        augment_enterprise_feather(tmp, state_time_s, feather_meta)


def _load_tempo2_pulsar(
    parfile: str | Path, timfile: str | Path, *, allow_reduced_precision: bool = False
) -> Tempo2Pulsar:
    # Require extended ``longdouble`` precision unless explicitly waived.
    if (
        np.finfo(np.longdouble).nmant <= np.finfo(np.float64).nmant
        and not allow_reduced_precision
    ):
        raise RuntimeError(
            "np.longdouble does not provide more precision than float64 on this platform. Re-run only for an explicitly accepted diagnostic/test with allow_reduced_precision=True; production timing preprocessing should use an extended-precision platform."
        )

    from enterprise.pulsar import Pulsar

    return Pulsar(
        str(parfile), str(timfile), timing_package="tempo2", drop_t2pulsar=False
    )


def _load_pint_pulsar(
    parfile: str | Path,
    timfile: str | Path,
    *,
    allow_reduced_precision: bool = False,
) -> PintPulsar:
    # Require extended ``longdouble`` precision unless explicitly waived.
    if (
        np.finfo(np.longdouble).nmant <= np.finfo(np.float64).nmant
        and not allow_reduced_precision
    ):
        raise RuntimeError(
            "np.longdouble does not provide more precision than float64 on this platform. Re-run only for an explicitly accepted diagnostic/test with allow_reduced_precision=True; production timing preprocessing should use an extended-precision platform."
        )

    import astropy.units as u
    from enterprise.pulsar import Pulsar
    from pint.residuals import Residuals

    psr = Pulsar(str(parfile), str(timfile), timing_package="pint", drop_pintpsr=False)
    model, toas = psr.model, psr.pint_toas
    _validate_fixed_model(model)
    _reject_legacy_scaled_error_commands(toas)
    _validate_scalar_narrowband_toas(toas)

    # PINT returns one direction when proper motion is zero.
    # Enterprise requires a direction for every TOA.
    if psr._pos_t.shape == (3,):
        psr._pos_t = np.broadcast_to(psr._pos_t, (len(toas), 3)).copy()

    # PINT 1.1.6's AbsPhase.get_TZR_toa omits the requested BIPM version.
    # Our existing phase centering removes the resulting common TZR phase
    # offset; observation clock corrections still follow the timing model.
    # TODO: resolve TZR clock propagation before supporting uncentred/absolute phase.
    residuals = Residuals(toas, model, subtract_mean=True, use_weighted_mean=False)
    residual_s = np.asarray(
        residuals.calc_time_resids(calctype="modelF0").to_value(u.s), dtype=np.float64
    )
    psr._residuals = residual_s

    return psr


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
    ECORR, and GP noise are owned by psrspin's measurement and linear models. This helper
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
            "ECORR, and GP noise are owned by psrspin's measurement and linear models: "
            + ", ".join(names)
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
