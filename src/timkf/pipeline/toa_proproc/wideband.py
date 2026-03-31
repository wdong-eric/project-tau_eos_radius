import os
from contextlib import contextmanager
from pathlib import Path
from dataclasses import dataclass
import re
import tempfile
from typing import Literal

import numpy as np

from timkf import NP_LONGDOUBLE_TYPE
from timkf.constants import WIDEBAND_SYSTEM_TAG_FLAGS, WIDEBAND_DM_FLAG
from .toa_preprocessing import (
    _extract_sorted_base_toa_arrays,
    _extract_required_flagvals,
    _prepare_sorted_toa_inputs,
    load_tempopulsar,
)

_DM_POLY_RE = re.compile(r"DM\d+")


def _should_strip_wideband_dm_param(param_name: str) -> bool:
    token = str(param_name).strip().upper()
    if token in {"DMDATA", "DMX"}:
        return True
    if token.startswith(("DMX_", "DMXR1_", "DMXR2_", "DMJUMP")):
        return True
    # Remove DM polynomials as well so the stripped par leaves only a constant DM
    # for the state-space model to subtract deterministically.
    return _DM_POLY_RE.fullmatch(token) is not None


def write_wideband_global_dm_parfile(
    parfile: str, *, directory: str | Path | None = None
) -> str:
    """Create a temporary par copy that keeps only a constant deterministic DM."""
    src = Path(parfile).expanduser()
    if not src.exists():
        raise FileNotFoundError(f"Par file not found: {parfile}")

    with src.open("r", encoding="utf-8") as handle:
        lines = handle.readlines()

    kept_lines: list[str] = []
    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            kept_lines.append(line)
            continue
        param_name = stripped.split()[0]
        if _should_strip_wideband_dm_param(param_name):
            continue
        kept_lines.append(line)

    with tempfile.NamedTemporaryFile(
        "w",
        encoding="utf-8",
        suffix=".par",
        prefix=f"{src.stem}_globaldm_",
        dir=directory,
        delete=False,
    ) as handle:
        handle.writelines(kept_lines)
        return handle.name


@contextmanager
def temporary_wideband_global_dm_parfile(parfile: str):
    tmp_par_path = write_wideband_global_dm_parfile(parfile)
    try:
        yield tmp_par_path
    finally:
        try:
            os.unlink(tmp_par_path)
        except FileNotFoundError:
            pass


def extract_wideband_sorted_toa_arrays_from_psr(
    psr,
    *,
    dm_global: float,
    system_tag_flags: tuple[str, ...] = WIDEBAND_SYSTEM_TAG_FLAGS,
    force_global_system_tag: bool = False,
) -> dict[str, np.ndarray | float]:
    """Extract sorted wideband TOA arrays with explicit DM measurements."""
    arrays = _extract_sorted_base_toa_arrays(
        psr,
        system_tag_flags=system_tag_flags,
        force_global_system_tag=force_global_system_tag,
    )
    isort = np.asarray(arrays["sort_index"], dtype=np.int32)

    pp_dm = _extract_required_flagvals(psr, flag_name=WIDEBAND_DM_FLAG[0], isort=isort)
    pp_dme = _extract_required_flagvals(psr, flag_name=WIDEBAND_DM_FLAG[1], isort=isort)
    if not np.all(np.isfinite(pp_dm)):
        raise ValueError(
            f"Wideband mode requires finite '{WIDEBAND_DM_FLAG[0]}' values for every TOA."
        )
    if not np.all(np.isfinite(pp_dme)) or np.any(pp_dme <= 0):
        raise ValueError(
            f"Wideband mode requires positive finite '{WIDEBAND_DM_FLAG[1]}' values for every TOA."
        )

    arrays.update(
        {
            # The latent DM state models residual DM about a global deterministic
            # reference, so subtract that reference immediately at load time.
            "dm_residual": np.asarray(
                pp_dm - NP_LONGDOUBLE_TYPE(dm_global), dtype=NP_LONGDOUBLE_TYPE
            ),
            "var_dm": np.asarray(pp_dme**2, dtype=NP_LONGDOUBLE_TYPE),
        }
    )
    return arrays


@dataclass(frozen=True)
class WidebandTOAPayload:
    """TOA-native wideband payload with one phase+DM pair per TOA."""

    times_toa: np.ndarray
    phase_tempo_resid: np.ndarray
    var_phase: np.ndarray
    dm_residual: np.ndarray
    var_dm: np.ndarray
    freq_mhz: np.ndarray
    system_tag: np.ndarray
    system_tags_unique: tuple[str, ...]
    omgc0_par: float
    omgc_dot_par: float
    psr: object | None
    phase_unit: Literal["radian"] = "radian"
    data_mode: Literal["wb"] = "wb"

    def to_model_inputs(
        self, phase_source: Literal["tempo_residual"] = "tempo_residual"
    ) -> dict[str, object]:
        """Return arrays expected by TwoComponentPhaseModelWithDM."""
        if phase_source != "tempo_residual":
            raise ValueError(
                "Wideband payload only supports phase_source='tempo_residual'"
            )
        return {
            "times": np.asarray(self.times_toa, dtype=NP_LONGDOUBLE_TYPE),
            "data": np.asarray(
                np.stack((self.phase_tempo_resid, self.dm_residual), axis=-1),
                dtype=NP_LONGDOUBLE_TYPE,
            ),
            "meas_cov_diag": np.asarray(
                np.stack((self.var_phase, self.var_dm), axis=-1),
                dtype=NP_LONGDOUBLE_TYPE,
            ),
            "nu_ep_MHz": np.asarray(self.freq_mhz, dtype=NP_LONGDOUBLE_TYPE),
            "system_tag_by_epoch": self.system_tag,
        }


def build_wideband_payload_from_toas(
    *,
    times_toa_sec,
    phase_tempo_resid_rad,
    var_phase_rad2,
    dm_residual,
    var_dm,
    freq_mhz,
    omgc0_par,
    omgc_dot_par,
    psr=None,
    raw_system_tag_toa=None,
    system_tag_toa=None,
    force_global_system_tag: bool = False,
) -> WidebandTOAPayload:
    """Build a TOA-native wideband payload from flat TOA-level arrays."""
    prepared = _prepare_sorted_toa_inputs(
        times_toa_sec=times_toa_sec,
        numeric_arrays={
            "phase_res": phase_tempo_resid_rad,
            "var_phase": var_phase_rad2,
            "dm": dm_residual,
            "dm_var": var_dm,
            "nu": freq_mhz,
        },
        raw_system_tag_toa=raw_system_tag_toa,
        system_tag_toa=system_tag_toa,
        rebase_to_zero=True,
        empty_message="Wideband TOA arrays cannot be empty",
        length_message="All wideband TOA-level arrays must share the same length",
        raw_system_tag_length_message="raw_system_tag_toa must have the same length as wideband TOA arrays",
        system_tag_length_message="system_tag_toa must have the same length as wideband TOA arrays",
        force_global_system_tag=force_global_system_tag,
    )
    times = np.asarray(prepared["times"], dtype=NP_LONGDOUBLE_TYPE)
    phase_res = np.asarray(prepared["phase_res"], dtype=NP_LONGDOUBLE_TYPE)
    var_phase = np.asarray(prepared["var_phase"], dtype=NP_LONGDOUBLE_TYPE)
    dm = np.asarray(prepared["dm"], dtype=NP_LONGDOUBLE_TYPE)
    dm_var = np.asarray(prepared["dm_var"], dtype=NP_LONGDOUBLE_TYPE)
    nu = np.asarray(prepared["nu"], dtype=NP_LONGDOUBLE_TYPE)
    system_tag = np.asarray(prepared["system_tag"], dtype=object)

    return WidebandTOAPayload(
        times_toa=np.asarray(times, dtype=NP_LONGDOUBLE_TYPE),
        phase_tempo_resid=np.asarray(phase_res, dtype=NP_LONGDOUBLE_TYPE),
        var_phase=np.asarray(var_phase, dtype=NP_LONGDOUBLE_TYPE),
        dm_residual=np.asarray(dm, dtype=NP_LONGDOUBLE_TYPE),
        var_dm=np.asarray(dm_var, dtype=NP_LONGDOUBLE_TYPE),
        freq_mhz=np.asarray(nu, dtype=NP_LONGDOUBLE_TYPE),
        system_tag=np.asarray(system_tag, dtype=object),
        system_tags_unique=tuple(prepared["system_tags_unique"]),
        omgc0_par=float(omgc0_par),
        omgc_dot_par=float(omgc_dot_par),
        psr=psr,
    )


def load_wideband(
    parfile: str,
    timfile: str,
    *,
    system_tag_flags: tuple[str, ...] = WIDEBAND_SYSTEM_TAG_FLAGS,
    force_global_system_tag: bool = False,
) -> WidebandTOAPayload:
    """Load real wideband TOAs into a TOA-native payload."""
    # This stripped par is only for inference-time loading; the source par
    # on disk is left untouched.
    with temporary_wideband_global_dm_parfile(parfile) as tmp_par_path:
        psr = load_tempopulsar(parfile=tmp_par_path, timfile=timfile)
        arrays = extract_wideband_sorted_toa_arrays_from_psr(
            psr=psr,
            dm_global=float(psr["DM"].val),
            system_tag_flags=system_tag_flags,
            force_global_system_tag=force_global_system_tag,
        )
        return build_wideband_payload_from_toas(
            times_toa_sec=arrays["times_toa_sec"],
            phase_tempo_resid_rad=arrays["phase_tempo_resid_rad"],
            var_phase_rad2=arrays["var_phase_rad2"],
            dm_residual=arrays["dm_residual"],
            var_dm=arrays["var_dm"],
            freq_mhz=arrays["freq_mhz"],
            omgc0_par=arrays["omgc0_par"],
            omgc_dot_par=arrays["omgc_dot_par"],
            psr=psr,
            raw_system_tag_toa=arrays["raw_system_tag_toa"],
            system_tag_toa=arrays.get("system_tag_toa"),
            force_global_system_tag=force_global_system_tag,
        )
