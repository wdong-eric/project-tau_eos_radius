from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Iterable

import numpy as np

from timkf import NP_LONGDOUBLE_TYPE

from ...constants import (
    DAY_TO_SECONDS,
    DEFAULT_RAW_SYSTEM_TAG,
    DEFAULT_SYSTEM_TAG,
    DEFAULT_SYSTEM_TAG_FLAGS,
    DMX_PARAM_RE_MATCH,
)


@dataclass(frozen=True)
class DMXBin:
    """One DMX bin normalized onto the run's relative-time axis."""

    label: str
    dmx_value: float
    dmx_sigma: float
    dmxr1_mjd: float
    dmxr2_mjd: float
    center_time_sec: float
    start_time_sec: float
    end_time_sec: float


DMXMetadata = tuple[DMXBin, ...]


_DMX_PARAM_RE = re.compile(DMX_PARAM_RE_MATCH)


def normalize_system_tag(value: str) -> str:
    """Convert arbitrary system tags into stable prior suffixes."""
    text = str(value).strip()
    if not text:
        return DEFAULT_SYSTEM_TAG
    return text


def _require_nonempty_system_tag(value, *, context: str) -> str:
    text = str(value).strip()
    if not text:
        raise ValueError(
            f"{context} cannot contain empty system tags. "
            "Provide explicit tags, or use force_global_system_tag=True to pool all systems."
        )
    return text


def load_tempopulsar(parfile: str, timfile: str, **t2_kwargs) -> object:
    """Load a libstempo pulsar without fitting model parameters."""
    try:
        import libstempo as t2
    except ImportError as exc:
        raise ImportError(
            "libstempo is required to load real pulsar data files."
        ) from exc
    return t2.tempopulsar(parfile=parfile, timfile=timfile, dofit=False, **t2_kwargs)


def parse_dmx_metadata_from_parfile(
    parfile: str | Path,
    *,
    reference_mjd: float,
) -> DMXMetadata | None:
    """Parse DMX bins from a parfile and align them to the run's time origin."""

    grouped: dict[str, dict[str, float]] = {}
    for lineno, raw_line in enumerate(Path(parfile).read_text().splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue

        fields = line.split()
        match = _DMX_PARAM_RE.match(fields[0])
        if match is None:
            continue

        kind, suffix = match.groups()
        if kind == "DMX":
            if len(fields) < 4:
                raise ValueError(
                    f"DMX parameter '{fields[0]}' on line {lineno} is missing its uncertainty."
                )
            value = float(fields[1])
            sigma = float(fields[3])
            if not np.isfinite(sigma) or sigma <= 0.0:
                raise ValueError(
                    f"DMX parameter '{fields[0]}' on line {lineno} requires a positive finite uncertainty."
                )
            grouped.setdefault(suffix, {})["dmx_value"] = value
            grouped[suffix]["dmx_sigma"] = sigma
            continue

        if len(fields) < 2:
            raise ValueError(
                f"DMX boundary parameter '{fields[0]}' on line {lineno} is missing its value."
            )
        key = "dmxr1_mjd" if kind == "DMXR1" else "dmxr2_mjd"
        grouped.setdefault(suffix, {})[key] = float(fields[1])

    if not grouped:
        return None

    bins: list[DMXBin] = []
    required_keys = ("dmx_value", "dmx_sigma", "dmxr1_mjd", "dmxr2_mjd")
    ref = float(reference_mjd)
    for suffix in sorted(grouped):
        payload = grouped[suffix]
        missing = [key for key in required_keys if key not in payload]
        if missing:
            raise ValueError(
                f"DMX bin '{suffix}' in {parfile} is incomplete; missing {missing}."
            )

        start_mjd = float(payload["dmxr1_mjd"])
        end_mjd = float(payload["dmxr2_mjd"])
        if (
            not np.isfinite(start_mjd)
            or not np.isfinite(end_mjd)
            or end_mjd < start_mjd
        ):
            raise ValueError(
                f"DMX bin '{suffix}' in {parfile} has invalid DMXR1/DMXR2 bounds."
            )

        start_sec = (start_mjd - ref) * DAY_TO_SECONDS
        end_sec = (end_mjd - ref) * DAY_TO_SECONDS
        bins.append(
            DMXBin(
                label=suffix,
                dmx_value=float(payload["dmx_value"]),
                dmx_sigma=float(payload["dmx_sigma"]),
                dmxr1_mjd=start_mjd,
                dmxr2_mjd=end_mjd,
                center_time_sec=0.5 * (start_sec + end_sec),
                start_time_sec=start_sec,
                end_time_sec=end_sec,
            )
        )
    return tuple(bins)


def _extract_sorted_base_toa_arrays(
    psr,
    system_tag_flags: tuple[str, ...] = DEFAULT_SYSTEM_TAG_FLAGS,
    *,
    force_global_system_tag: bool = False,
) -> dict[str, np.ndarray | float]:
    """Extract sorted TOA-level arrays shared by narrowband and wideband modes."""
    # sorted index
    isort = np.asarray(psr.pets()).argsort()
    # pulse emission times (pets) is in units of days
    pets = np.asarray(psr.pets()[isort], dtype=NP_LONGDOUBLE_TYPE)
    # time in seconds, shifted so that the first pet is 0
    times_toa = (pets - pets[0]) * DAY_TO_SECONDS

    # phase \propto pulse_number
    pn = np.asarray(psr.pulse_number[isort], dtype=NP_LONGDOUBLE_TYPE)
    # phase relative to the first pulse (i.e. set the phase of the first pulse to 0)
    phase_pn = (pn - pn[0]) * (2 * np.pi)

    # Use residuals() instead of phaseresiduals() to avoid implicit conversion by libstempo
    # which uses residuals() * "F0".val internally.
    time_res_s = np.asarray(
        psr.residuals(removemean=False)[isort], dtype=NP_LONGDOUBLE_TYPE
    )
    # set the zero point of the residuals to the first TOA
    time_res_s -= time_res_s[0]

    # f_0 is in units of Hz
    f_0 = NP_LONGDOUBLE_TYPE(psr["F0"].val)
    # f_dot is in units of Hz/s
    f_dot = NP_LONGDOUBLE_TYPE(psr["F1"].val)
    # PEPOCH is in units of days (MJD)
    pe_epoch = NP_LONGDOUBLE_TYPE(psr["PEPOCH"].val)
    # update f_0 deterministically to all pets
    f_0_at_all_toas = f_0 + f_dot * (pets - pe_epoch) * DAY_TO_SECONDS

    # tempo residuals are in units of seconds -> convert to phase residuals (to second order)
    phase_res = time_res_s * (2 * np.pi * f_0_at_all_toas)
    # toaerrs are in units of us -> convert to seconds
    toa_errors_sec = np.asarray(psr.toaerrs[isort], dtype=NP_LONGDOUBLE_TYPE) * 1e-6
    # phase measurement error (to second order)
    var_phase = (toa_errors_sec * f_0_at_all_toas * (2 * np.pi)) ** 2
    # record the frequency channel
    freq_mhz = np.asarray(psr.freqs[isort], dtype=NP_LONGDOUBLE_TYPE)

    if force_global_system_tag:
        raw_system_tag = np.full(isort.shape[0], DEFAULT_RAW_SYSTEM_TAG, dtype=object)
        system_tag = np.full(raw_system_tag.shape, DEFAULT_SYSTEM_TAG, dtype=object)
    else:
        raw_system_tag = _extract_raw_system_tags_required(
            psr, isort=isort, preferred_flag_keys=system_tag_flags
        )
        system_tag = np.asarray(
            [
                _require_nonempty_system_tag(v, context="Extracted TOA system tags")
                for v in raw_system_tag
            ],
            dtype=object,
        )

    return {
        "sort_index": np.asarray(isort, dtype=np.int32),
        "pets_mjd": np.asarray(pets, dtype=NP_LONGDOUBLE_TYPE),
        "times_toa_sec": np.asarray(times_toa, dtype=NP_LONGDOUBLE_TYPE),
        "phase_pn_rad": np.asarray(phase_pn, dtype=NP_LONGDOUBLE_TYPE),
        "phase_tempo_resid_rad": np.asarray(phase_res, dtype=NP_LONGDOUBLE_TYPE),
        "var_phase_rad2": np.asarray(var_phase, dtype=NP_LONGDOUBLE_TYPE),
        "freq_mhz": np.asarray(freq_mhz, dtype=NP_LONGDOUBLE_TYPE),
        "raw_system_tag_toa": np.asarray(raw_system_tag, dtype=object),
        "system_tag_toa": np.asarray(system_tag, dtype=object),
        "omgc0_par": float(f_0_at_all_toas[0] * (2 * np.pi)),
        "omgc_dot_par": float(f_dot * (2 * np.pi)),
    }


def _extract_required_flagvals(
    psr,
    *,
    flag_name: str,
    isort: np.ndarray,
) -> np.ndarray:
    """Return a required numeric tim-file flag sorted into TOA order."""
    # Wideband mode depends on explicit per-TOA DM measurements living in tim-file flags.
    if not hasattr(psr, "flagvals"):
        raise ValueError(
            f"Wideband mode requires TOA flag '{flag_name}', but libstempo flag access is unavailable."
        )
    try:
        vals = psr.flagvals(flag_name)
    except (KeyError, ValueError, RuntimeError) as exc:
        raise ValueError(
            f"Wideband mode requires TOA flag '{flag_name}', but it could not be read."
        ) from exc

    arr = np.asarray(vals, dtype=object).reshape(-1)
    if arr.shape[0] != isort.shape[0]:
        raise ValueError(
            f"Wideband mode requires TOA flag '{flag_name}' for every TOA."
        )
    try:
        out = np.asarray([float(v) for v in arr], dtype=NP_LONGDOUBLE_TYPE)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Wideband mode requires numeric TOA flag '{flag_name}' for every TOA."
        ) from exc
    return out[isort]


def _extract_raw_system_tags_required(
    psr, isort: np.ndarray, preferred_flag_keys: Iterable[str]
) -> np.ndarray:
    """Extract raw system tags from libstempo flags or fail loudly."""

    def _normalize_candidate(vals) -> np.ndarray | None:
        if vals is None:
            return None
        arr = np.asarray(vals, dtype=object).reshape(-1)
        if arr.shape[0] != isort.shape[0]:
            return None
        try:
            out = np.array(
                [
                    _require_nonempty_system_tag(
                        v,
                        context="Extracted TOA system tags",
                    )
                    for v in arr
                ],
                dtype=object,
            )
        except ValueError:
            return None
        return out[isort]

    # Common libstempo API path.
    if hasattr(psr, "flagvals"):
        for key in preferred_flag_keys:
            try:
                vals = psr.flagvals(str(key))
            except (KeyError, ValueError, RuntimeError):
                continue
            norm = _normalize_candidate(vals)
            if norm is not None:
                return norm

    preferred = ", ".join(str(key) for key in preferred_flag_keys)
    raise ValueError(
        "System-tag metadata is required to build per-system noise parameters. "
        f"None of the preferred TOA flags ({preferred}) produced one non-empty tag per TOA. "
        "Provide explicit tags, or use force_global_system_tag=True to pool all systems."
    )


def _normalize_sorted_raw_system_tags(
    raw_system_tag_toa,
    *,
    system_tag_toa,
    n_toa: int,
    isort: np.ndarray,
    error_message: str,
    force_global_system_tag: bool = False,
) -> np.ndarray:
    if force_global_system_tag:
        return np.full(n_toa, DEFAULT_RAW_SYSTEM_TAG, dtype=object)

    if raw_system_tag_toa is None:
        if system_tag_toa is None:
            raise ValueError(
                "System tags must be provided explicitly for TOA inputs. "
                "Pass raw_system_tag_toa or system_tag_toa, or use force_global_system_tag=True."
            )
        raw_system_tag_toa = system_tag_toa

    raw_tags = np.asarray(raw_system_tag_toa, dtype=object).reshape(-1)
    if raw_tags.shape[0] != n_toa:
        raise ValueError(error_message)

    return np.asarray(
        [
            _require_nonempty_system_tag(v, context="raw_system_tag_toa")
            for v in raw_tags[isort]
        ],
        dtype=object,
    )


def _normalize_sorted_system_tags(
    system_tag_toa,
    *,
    raw_system_tag: np.ndarray,
    n_toa: int,
    isort: np.ndarray,
    error_message: str,
    force_global_system_tag: bool = False,
) -> np.ndarray:
    if force_global_system_tag:
        return np.full(n_toa, DEFAULT_SYSTEM_TAG, dtype=object)

    if system_tag_toa is None:
        return np.asarray(
            [
                _require_nonempty_system_tag(v, context="raw_system_tag_toa")
                for v in raw_system_tag
            ],
            dtype=object,
        )

    tags = np.asarray(system_tag_toa, dtype=object).reshape(-1)
    if tags.shape[0] != n_toa:
        raise ValueError(error_message)
    return np.asarray(
        [
            _require_nonempty_system_tag(v, context="system_tag_toa")
            for v in tags[isort]
        ],
        dtype=object,
    )


def _ordered_system_tags(system_tag: np.ndarray) -> tuple[str, ...]:
    return tuple(dict.fromkeys(str(v) for v in system_tag.tolist()).keys())


def _prepare_sorted_toa_inputs(
    *,
    times_toa_sec,
    numeric_arrays: dict[str, object],
    raw_system_tag_toa=None,
    system_tag_toa=None,
    rebase_to_zero: bool,
    empty_message: str,
    length_message: str,
    raw_system_tag_length_message: str,
    system_tag_length_message: str,
    force_global_system_tag: bool = False,
) -> dict[str, np.ndarray | tuple[str, ...]]:
    """Sort parallel TOA arrays once and normalize optional system metadata."""
    times = np.asarray(times_toa_sec, dtype=NP_LONGDOUBLE_TYPE).reshape(-1)
    coerced = {
        name: np.asarray(values, dtype=NP_LONGDOUBLE_TYPE).reshape(-1)
        for name, values in numeric_arrays.items()
    }

    n_toa = times.shape[0]
    if n_toa == 0:
        raise ValueError(empty_message)
    if any(arr.shape[0] != n_toa for arr in coerced.values()):
        raise ValueError(length_message)

    isort = np.argsort(times)
    times = times[isort]
    if rebase_to_zero:
        times = times - times[0]

    raw_system_tag = _normalize_sorted_raw_system_tags(
        raw_system_tag_toa,
        system_tag_toa=system_tag_toa,
        n_toa=n_toa,
        isort=isort,
        error_message=raw_system_tag_length_message,
        force_global_system_tag=force_global_system_tag,
    )
    system_tag = _normalize_sorted_system_tags(
        system_tag_toa,
        raw_system_tag=raw_system_tag,
        n_toa=n_toa,
        isort=isort,
        error_message=system_tag_length_message,
        force_global_system_tag=force_global_system_tag,
    )

    out: dict[str, np.ndarray | tuple[str, ...]] = {
        "times": times,
        "raw_system_tag": raw_system_tag,
        "system_tag": system_tag,
        "system_tags_unique": _ordered_system_tags(system_tag),
    }
    for name, arr in coerced.items():
        out[name] = arr[isort]
    return out
