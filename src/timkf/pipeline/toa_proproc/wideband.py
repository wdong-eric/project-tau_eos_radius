from dataclasses import dataclass
from typing import Literal

import numpy as np

from timkf import NP_LONGDOUBLE_TYPE
from timkf.constants import WIDEBAND_SYSTEM_TAG_FLAGS, WIDEBAND_DM_FLAG
from .toa_preprocessing import (
    DMXMetadata,
    _extract_sorted_base_toa_arrays,
    _extract_required_flagvals,
    _prepare_sorted_toa_inputs,
    load_tempopulsar,
    parse_dmx_metadata_from_parfile,
)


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
            "first_toa_mjd": float(arrays["pets_mjd"][0]),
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
    dmx_metadata: DMXMetadata | None = None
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
    dmx_metadata: DMXMetadata | None = None,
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
        dmx_metadata=dmx_metadata,
    )


def load_wideband(
    parfile: str,
    timfile: str,
    *,
    system_tag_flags: tuple[str, ...] = WIDEBAND_SYSTEM_TAG_FLAGS,
    force_global_system_tag: bool = False,
    dmx_parfile: str | None = None,
) -> WidebandTOAPayload:
    """Load real wideband TOAs from a user-prepared parfile into a payload."""
    psr = load_tempopulsar(parfile=parfile, timfile=timfile)
    arrays = extract_wideband_sorted_toa_arrays_from_psr(
        psr=psr,
        dm_global=float(psr["DM"].val),
        system_tag_flags=system_tag_flags,
        force_global_system_tag=force_global_system_tag,
    )
    dmx_metadata = parse_dmx_metadata_from_parfile(
        dmx_parfile if dmx_parfile is not None else parfile,
        reference_mjd=float(arrays["first_toa_mjd"]),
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
        dmx_metadata=dmx_metadata,
        raw_system_tag_toa=arrays["raw_system_tag_toa"],
        system_tag_toa=arrays.get("system_tag_toa"),
        force_global_system_tag=force_global_system_tag,
    )
