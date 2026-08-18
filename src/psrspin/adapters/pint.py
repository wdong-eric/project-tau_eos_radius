"""One-shot PINT adapter for the fixed :class:`~psrspin.timing_dataset.TimingDataset`.

PINT is imported only inside :func:`load_pint_timing_dataset`.  The resulting
object contains ordinary owned NumPy/string products, so likelihood and
sampler code neither imports nor calls PINT.
"""

from __future__ import annotations

import hashlib
import json
import re
from importlib.metadata import version
from pathlib import Path

import numpy as np

from psrspin.timing_dataset import TimingDataset

_OWNED_TIMING_LABELS = frozenset({"Offset", "F0", "F1"})
_BIPM_RE = re.compile(r"^BIPM\d{4}$")


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _hash_decimal_vector(values: np.ndarray) -> str:
    """Hash a numeric vector through a platform-readable decimal encoding."""
    digest = hashlib.sha256()
    for value in np.asarray(values, dtype=np.longdouble):
        text = np.format_float_scientific(value, unique=True, trim="k", exp_digits=2)
        encoded = text.encode("ascii")
        digest.update(len(encoded).to_bytes(8, "little"))
        digest.update(encoded)
    return digest.hexdigest()


def _input_hashes(parfile: Path, toas) -> tuple[tuple[str, str], ...]:
    paths_and_hashes = {str(parfile.resolve()): _hash_file(parfile)}
    for name, digest in toas.hashes.items():
        path = Path(name)
        resolved = str(path.resolve())
        value = digest.hex() if isinstance(digest, bytes) else str(digest)
        if resolved in paths_and_hashes and paths_and_hashes[resolved] != value:
            raise ValueError(f"conflicting hashes recorded for input file {resolved}")
        paths_and_hashes[resolved] = value
    return tuple(sorted(paths_and_hashes.items()))


def _unit_text(unit) -> str:
    # Astropy renders dimensionless as an empty string; use an explicit token so
    # a dimensionless derivative is distinguishable from missing unit metadata.
    text = unit.to_string()
    return text if text else "dimensionless"


def _validate_scalar_narrowband_toas(toas, *, backend_flag: str) -> list[str]:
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

    values, valid = toas.get_flag_value(backend_flag)
    if len(valid) != n_rows:
        missing = sorted(set(range(n_rows)).difference(valid))
        raise ValueError(
            f"backend flag -{backend_flag} is required on every TOA; missing rows {missing}"
        )
    if any(not isinstance(item, str) for item in values):
        raise TypeError(f"backend flag -{backend_flag} values must be strings")
    if any(not item.strip() for item in values):
        raise ValueError(f"backend flag -{backend_flag} must be nonblank on every TOA")
    return list(values)


def _validate_fixed_model(model) -> None:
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
            "already scaled the nominal errors before the psrspin boundary: "
            + rendered
        )


def _precision_provenance(
    *, allow_reduced_precision: bool
) -> tuple[tuple[str, str], ...]:
    longdouble_nmant = int(np.finfo(np.longdouble).nmant)
    float64_nmant = int(np.finfo(np.float64).nmant)
    reduced = longdouble_nmant <= float64_nmant
    if reduced and not allow_reduced_precision:
        raise RuntimeError(
            "np.longdouble does not provide more precision than float64 on this "
            "platform. Re-run only for an explicitly accepted diagnostic/test with "
            "allow_reduced_precision=True; production timing preprocessing should "
            "use an extended-precision platform."
        )
    return (
        ("allow_reduced_precision", str(bool(allow_reduced_precision)).lower()),
        ("np_float64_nmant", str(float64_nmant)),
        ("np_longdouble_nmant", str(longdouble_nmant)),
        ("precision_mode", "reduced_float64" if reduced else "extended_longdouble"),
    )


def _native_site_times(toas) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Undo PINT's recorded clock/TIME corrections without mutating ``toas``."""
    from astropy.time import TimeDelta
    from pint.pulsar_mjd import time_to_longdouble

    site_time_scale = np.asarray([time.scale for time in toas.table["mjd"]])
    correction_s = np.empty(len(toas), dtype=np.longdouble)
    for row, flags in enumerate(toas.table["flags"]):
        value = flags.get("clkcorr", "0")
        if value is None:
            raise ValueError(f"PINT clkcorr metadata is missing on row {row}")
        try:
            correction_s[row] = np.longdouble(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"PINT clkcorr metadata is nonnumeric on row {row}"
            ) from exc
    if not np.all(np.isfinite(correction_s)):
        raise ValueError("PINT clkcorr metadata must be finite")
    native_mjd = np.asarray(
        [
            time_to_longdouble(corrected_time - TimeDelta(correction, format="sec"))
            for corrected_time, correction in zip(
                toas.table["mjd"], correction_s, strict=True
            )
        ],
        dtype=np.longdouble,
    )
    return native_mjd, site_time_scale, correction_s


def _timing_artifact_provenance(
    *, toas, resolved_ephem: str, correction_s: np.ndarray
) -> tuple[tuple[str, str], ...]:
    """Record the reproducibility artifacts PINT/Astropy expose at runtime."""
    from astropy.utils import iers
    from pint import solar_system_ephemerides

    observatories = toas.observatories
    if any(not isinstance(item, str) for item in observatories):
        raise TypeError("PINT observatory names must be strings")
    records = [
        (
            "clock_corr_info_json",
            json.dumps(toas.clock_corr_info, sort_keys=True, separators=(",", ":")),
        ),
        ("clock_correction_vector_sha256", _hash_decimal_vector(correction_s)),
        ("clock_artifact_hashes", "unavailable_from_PINT_TOAs"),
        ("observatories", ",".join(sorted(observatories))),
    ]

    ephem_key = resolved_ephem.lower()
    ephem_artifact = solar_system_ephemerides.loaded_ephems.get(ephem_key)
    if ephem_key == "builtin":
        records.extend(
            (
                ("ephemeris_artifact", "astropy_builtin_no_external_kernel"),
                ("ephemeris_artifact_sha256", "not_applicable"),
            )
        )
    elif isinstance(ephem_artifact, (str, Path)) and Path(ephem_artifact).is_file():
        artifact_path = Path(ephem_artifact)
        records.extend(
            (
                ("ephemeris_artifact", artifact_path.name),
                ("ephemeris_artifact_sha256", _hash_file(artifact_path)),
            )
        )
    else:
        records.extend(
            (
                ("ephemeris_artifact", "path_not_exposed_by_PINT"),
                ("ephemeris_artifact_sha256", "unavailable"),
            )
        )

    iers_table = iers.earth_orientation_table.get()
    iers_path_value = iers_table.meta.get("data_path")
    iers_path = Path(iers_path_value) if iers_path_value is not None else None
    records.append(("iers_table_class", iers_table.__class__.__name__))
    if iers_path is not None and iers_path.is_file():
        records.extend(
            (
                ("iers_artifact", iers_path.name),
                ("iers_artifact_sha256", _hash_file(iers_path)),
            )
        )
    else:
        records.extend(
            (
                ("iers_artifact", "path_not_exposed_by_Astropy"),
                ("iers_artifact_sha256", "unavailable"),
            )
        )
    return tuple(records)


def load_pint_timing_dataset(
    parfile: str | Path,
    timfile: str | Path,
    *,
    ephem: str,
    include_bipm: bool,
    bipm_version: str | None,
    planets: bool,
    backend_flag: str,
    allow_reduced_precision: bool = False,
) -> TimingDataset:
    """Evaluate one fixed PINT solution and return owned inference products.

    ``include_bipm``, ``planets``, and ``backend_flag`` have no defaults by
    design: callers must make the clock, ephemeris, and noise-grouping choices
    explicit. ``bipm_version`` is mandatory exactly when BIPM corrections are
    enabled.
    """
    if type(include_bipm) is not bool or type(planets) is not bool:
        raise TypeError("include_bipm and planets must be explicit bool values")
    if not isinstance(ephem, str) or not ephem.strip():
        raise ValueError("ephem must be an explicit nonblank PINT ephemeris name")
    if not isinstance(backend_flag, str) or not backend_flag.strip():
        raise ValueError("backend_flag must be nonblank")
    if include_bipm:
        if (
            not isinstance(bipm_version, str)
            or _BIPM_RE.fullmatch(bipm_version) is None
        ):
            raise ValueError(
                "bipm_version must be explicit and formatted BIPMYYYY when include_bipm=True"
            )
    elif bipm_version is not None:
        raise ValueError("bipm_version must be None when include_bipm=False")

    precision = _precision_provenance(allow_reduced_precision=allow_reduced_precision)
    par_path = Path(parfile)
    tim_path = Path(timfile)
    if not par_path.is_file():
        raise FileNotFoundError(f"PINT parfile does not exist: {par_path}")
    if not tim_path.is_file():
        raise FileNotFoundError(f"PINT timfile does not exist: {tim_path}")

    # Keep every PINT import on this side of the fixed-data boundary.
    import astropy
    import astropy.units as u
    import pint
    from pint.models import get_model_and_toas
    from pint.residuals import Residuals

    model, toas = get_model_and_toas(
        par_path,
        tim_path,
        ephem=ephem,
        include_bipm=include_bipm,
        bipm_version=bipm_version,
        planets=planets,
        usepickle=False,
        tdb_method="default",
        include_pn=True,
        limits="error",
        allow_tcb=False,
        allow_T2=False,
        add_tzr_to_model=False,
    )
    _validate_fixed_model(model)
    _reject_legacy_scaled_error_commands(toas)
    backend_values = _validate_scalar_narrowband_toas(toas, backend_flag=backend_flag)

    residuals = Residuals(toas, model, subtract_mean=False)
    residual_s = np.asarray(
        residuals.calc_time_resids(calctype="modelF0", subtract_mean=False).to_value(
            u.s
        ),
        dtype=np.float64,
    )
    nominal_uncertainty_s = np.asarray(
        toas.get_errors().to_value(u.s), dtype=np.float64
    )
    frequency_mhz = np.asarray(toas.get_freqs().to_value(u.MHz), dtype=np.float64)

    design, design_labels, design_units = model.designmatrix(
        toas, incfrozen=False, incoffset=True
    )
    if any(not isinstance(label, str) for label in design_labels):
        raise TypeError("PINT timing-design labels must be strings")
    labels = tuple(design_labels)
    if len(set(labels)) != len(labels):
        raise ValueError("PINT returned duplicate timing-design labels")
    keep = np.asarray(
        [label not in _OWNED_TIMING_LABELS for label in labels], dtype=bool
    )
    removed = tuple(label for label in labels if label in _OWNED_TIMING_LABELS)
    retained_labels = tuple(
        label for label in labels if label not in _OWNED_TIMING_LABELS
    )
    retained_units = tuple(
        _unit_text(unit)
        for label, unit in zip(labels, design_units, strict=True)
        if label not in _OWNED_TIMING_LABELS
    )
    retained_design = np.asarray(design[:, keep], dtype=np.float64)

    site_toa_mjd, site_time_scale, clock_correction_s = _native_site_times(toas)

    tdb_mjd = np.asarray(toas.table["tdbld"], dtype=np.longdouble)
    full_delay_day = np.asarray(model.delay(toas).to_value(u.day), dtype=np.longdouble)
    state_mjd = tdb_mjd - full_delay_day
    ssb_mjd = np.asarray(
        model.get_barycentric_toas(toas).to_value(u.day), dtype=np.longdouble
    )
    if not np.all(np.isfinite(state_mjd)) or not np.all(np.isfinite(ssb_mjd)):
        raise ValueError("PINT produced non-finite SSB or pulse-emission times")

    # Apply one stable physical-time permutation to every row product exactly
    # once, and retain the original PINT table index for auditability.
    order = np.argsort(state_mjd, kind="stable")
    time_origin_mjd_tdb = np.longdouble(state_mjd[order[0]])
    seconds_per_day = np.longdouble(86400.0)
    state_time_s = np.asarray(
        (state_mjd - time_origin_mjd_tdb) * seconds_per_day, dtype=np.float64
    )
    ssb_toa_s = np.asarray(
        (ssb_mjd - time_origin_mjd_tdb) * seconds_per_day, dtype=np.float64
    )

    try:
        row_id = np.asarray(toas.table["index"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("PINT TOAs must retain an integer source table index") from exc
    if row_id.ndim != 1 or row_id.dtype.kind not in "iu":
        raise ValueError("PINT TOAs must retain an integer source table index")

    f0_hz = float(model.F0.quantity.to_value(u.Hz))
    if not np.isfinite(f0_hz) or f0_hz <= 0.0:
        raise ValueError("the fixed PINT model must have finite positive F0")
    omega_ref_rad_s = np.full(len(toas), 2.0 * np.pi * f0_hz, dtype=np.float64)

    sky_position_icrs = np.asarray(
        model.ssb_to_psb_xyz_ICRS().to_value(u.dimensionless_unscaled),
        dtype=np.float64,
    )
    if sky_position_icrs.shape != (3,):
        raise ValueError("PINT model must provide one fixed ICRS sky-position vector")

    clock_info = dict(toas.clock_corr_info)
    resolved_bipm = clock_info.get("bipm_version")
    resolved_include_bipm = bool(clock_info.get("include_bipm"))
    if resolved_include_bipm != include_bipm:
        raise ValueError("PINT resolved include_bipm differently from the request")
    if include_bipm and resolved_bipm != bipm_version:
        raise ValueError(
            "PINT resolved a different BIPM clock version from the request"
        )
    if bool(toas.planets) != planets:
        raise ValueError("PINT resolved planets differently from the request")

    pre_binary_delay_components = []
    for component in model.DelayComponent_list:
        if component.category == "pulsar_system":
            break
        pre_binary_delay_components.append(component.__class__.__name__)
    if not isinstance(toas.ephem, str) or not toas.ephem.strip():
        raise TypeError("PINT must resolve ephem to a nonblank string")
    resolved_ephem = toas.ephem
    if not isinstance(residuals.track_mode, str) or not residuals.track_mode.strip():
        raise TypeError("PINT residual track_mode must be a nonblank string")

    provenance = (
        ("adapter", "psrspin.adapters.pint.load_pint_timing_dataset"),
        ("backend_flag", backend_flag),
        ("ephem_requested", ephem),
        ("ephem_resolved", resolved_ephem),
        ("include_bipm", str(include_bipm).lower()),
        ("bipm_version", bipm_version or "none"),
        ("planets", str(planets).lower()),
        ("tdb_method", "default"),
        ("limits", "error"),
        ("usepickle", "false"),
        ("allow_tcb", "false"),
        ("allow_T2", "false"),
        ("add_tzr_to_model", "false"),
        ("residual_calctype", "modelF0"),
        ("residual_subtract_mean", "false"),
        ("residual_track_mode", residuals.track_mode),
        ("design_sign", "PINT_native"),
        (
            "site_time_definition",
            "input_TOA_timestamp_before_PINT_clkcorr_and_TIME",
        ),
        (
            "ssb_time_definition",
            "PINT_TimingModel.get_barycentric_toas_default_pre_binary_delays",
        ),
        (
            "ssb_removed_delay_components",
            ",".join(pre_binary_delay_components) or "none",
        ),
        ("state_time_definition", "tdbld_minus_full_TimingModel.delay"),
        ("tdb_origin_definition", "first_chronological_state_time"),
        *_timing_artifact_provenance(
            toas=toas,
            resolved_ephem=resolved_ephem,
            correction_s=clock_correction_s,
        ),
        *precision,
    )
    software_versions = (
        ("astropy", astropy.__version__),
        ("astropy-iers-data", version("astropy-iers-data")),
        ("jplephem", version("jplephem")),
        ("numpy", np.__version__),
        ("pint-pulsar", pint.__version__),
        ("pyerfa", version("pyerfa")),
        ("psrspin", version("psrspin")),
    )

    return TimingDataset(
        pulsar_name=model.PSR.value,
        residual_s=residual_s[order],
        site_toa_mjd=site_toa_mjd[order],
        site_time_scale=site_time_scale[order],
        ssb_toa_s=ssb_toa_s[order],
        state_time_s=state_time_s[order],
        time_origin_mjd_tdb=time_origin_mjd_tdb,
        nominal_uncertainty_s=nominal_uncertainty_s[order],
        frequency_mhz=frequency_mhz[order],
        backend_flags=np.asarray(backend_values)[order],
        omega_ref_rad_s=omega_ref_rad_s[order],
        sky_position_icrs=sky_position_icrs,
        timing_design_matrix=retained_design[order],
        timing_design_labels=retained_labels,
        timing_design_units=retained_units,
        removed_owned_labels=removed,
        row_id=row_id[order],
        input_hashes=_input_hashes(par_path, toas),
        software_versions=software_versions,
        provenance=provenance,
    )


__all__ = ["load_pint_timing_dataset"]
