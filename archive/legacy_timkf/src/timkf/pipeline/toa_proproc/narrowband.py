import logging
from dataclasses import dataclass
from typing import Literal

import numpy as np

from timkf import NP_LONGDOUBLE_TYPE
from timkf.constants import (
    DEFAULT_GAP_THRESHOLD_SEC,
    DEFAULT_SYSTEM_TAG_FLAGS,
)

from .toa_preprocessing import (
    DMXMetadata,
    _extract_sorted_base_toa_arrays,
    _prepare_sorted_toa_inputs,
    load_tempopulsar,
    parse_dmx_metadata_from_parfile,
)

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)


@dataclass(frozen=True)
class NarrowbandTOAPayload:
    """Epoch-local real-data payload for DM/KF modeling."""

    times_toa: np.ndarray
    phase_pn: np.ndarray
    phase_tempo_resid: np.ndarray
    var_phase: np.ndarray
    freq_mhz: np.ndarray
    epoch_id: np.ndarray
    system_tag: np.ndarray

    times_epoch: np.ndarray
    phase_pn_by_epoch: tuple[np.ndarray, ...]
    phase_tempo_resid_by_epoch: tuple[np.ndarray, ...]
    var_by_epoch: tuple[np.ndarray, ...]
    nu_by_epoch: tuple[np.ndarray, ...]
    system_tag_by_epoch: tuple[np.ndarray, ...]
    system_tags_unique: tuple[str, ...]

    omgc0_par: float
    omgc_dot_par: float
    psr: object | None
    gap_threshold_sec: float
    dmx_metadata: DMXMetadata | None = None
    phase_unit: Literal["radian"] = "radian"
    data_mode: Literal["nb"] = "nb"

    def to_model_inputs(
        self,
        phase_source: Literal["pulse_number", "tempo_residual"] = "tempo_residual",
    ) -> dict[str, object]:
        """Return arrays expected by TwoComponentPhaseModelWithDM."""
        if phase_source == "pulse_number":
            data = self.phase_pn_by_epoch
        elif phase_source == "tempo_residual":
            data = self.phase_tempo_resid_by_epoch
        else:
            raise ValueError(
                "phase_source must be one of {'pulse_number', 'tempo_residual'}"
            )

        return {
            "times": np.asarray(self.times_epoch, dtype=NP_LONGDOUBLE_TYPE),
            "data": [np.asarray(v, dtype=NP_LONGDOUBLE_TYPE) for v in data],
            "meas_cov_diag": [
                np.asarray(v, dtype=NP_LONGDOUBLE_TYPE) for v in self.var_by_epoch
            ],
            "nu_ep_MHz": [
                np.asarray(v, dtype=NP_LONGDOUBLE_TYPE) for v in self.nu_by_epoch
            ],
            "system_tag_by_epoch": self.system_tag_by_epoch,
        }


def _ragged_by_epoch(
    values: np.ndarray, epoch_id: np.ndarray, *, dtype=NP_LONGDOUBLE_TYPE
) -> tuple[np.ndarray, ...]:
    arr = np.asarray(values)
    eid = np.asarray(epoch_id, dtype=np.int32)
    n_epoch = int(eid.max()) + 1
    return tuple(
        np.asarray(arr[eid == e], dtype=dtype).reshape(-1) for e in range(n_epoch)
    )


def assign_epoch_ids_gap(
    times_toa_sec: np.ndarray, gap_threshold_sec: float = DEFAULT_GAP_THRESHOLD_SEC
) -> np.ndarray:
    """Cluster sorted TOAs into epochs using a simple time-gap threshold."""
    times = np.asarray(times_toa_sec, dtype=NP_LONGDOUBLE_TYPE).reshape(-1)
    if times.size == 0:
        raise ValueError("times_toa_sec cannot be empty")
    if gap_threshold_sec <= 0:
        raise ValueError("gap_threshold_sec must be positive")

    epoch_id = np.zeros(times.shape[0], dtype=np.int32)
    epoch_id[1:] = np.cumsum(np.diff(times) > float(gap_threshold_sec), dtype=np.int32)
    # log info
    logger.info(
        f"Assigned {int(epoch_id.max()) + 1} epochs using gap threshold {gap_threshold_sec:.3f} sec"
    )
    logger.info(
        f"Maximum intra-epoch gap: {float(np.max(np.diff(times)[epoch_id[1:] == epoch_id[:-1]])):.3f} sec"
    )
    logger.info(
        f"Minimum inter-epoch gap: {float(np.min(np.diff(times)[epoch_id[1:] != epoch_id[:-1]])):.3f} sec"
    )
    width_epochs = []
    for e in range(int(epoch_id.max()) + 1):
        idx = epoch_id == e
        width_epochs.append(float(np.max(times[idx]) - np.min(times[idx])))
    logger.info(
        f"Maximum fractional difference between epoch widths and inter-epoch gaps: {float(np.max(np.abs(width_epochs[:-1] / (width_epochs[:-1] - np.diff(times)[epoch_id[1:] != epoch_id[:-1]])))):.3e}"
    )
    logger.info(
        f"Maximum fractional difference between epoch widths and inter-epoch gaps: {float(np.max(np.abs(width_epochs[1:] / (width_epochs[1:] - np.diff(times)[epoch_id[1:] != epoch_id[:-1]])))):.3e}"
    )
    return epoch_id


def compute_epoch_times_inverse_variance(
    times_toa_sec: np.ndarray, var_phase_rad2: np.ndarray, epoch_id: np.ndarray
) -> np.ndarray:
    """Compute one representative epoch time via inverse-variance weighting."""
    times = np.asarray(times_toa_sec, dtype=NP_LONGDOUBLE_TYPE).reshape(-1)
    var = np.asarray(var_phase_rad2, dtype=NP_LONGDOUBLE_TYPE).reshape(-1)
    eid = np.asarray(epoch_id, dtype=np.int32).reshape(-1)

    if not (times.size == var.size == eid.size):
        raise ValueError(
            "times_toa_sec, var_phase_rad2, epoch_id must have same length"
        )

    n_epoch = int(eid.max()) + 1
    out = np.zeros(n_epoch, dtype=NP_LONGDOUBLE_TYPE)
    for e in range(n_epoch):
        idx = eid == e
        t = times[idx]
        v = var[idx]
        w = np.where(np.isfinite(v) & (v > 0), 1.0 / v, 0.0)
        wsum = float(np.sum(w))
        if wsum > 0:
            out[e] = float(np.sum(w * t) / wsum)
        else:
            out[e] = float(np.mean(t))
    return out


def extract_narrowband_sorted_toa_arrays_from_psr(
    psr,
    system_tag_flags: tuple[str, ...] = DEFAULT_SYSTEM_TAG_FLAGS,
    *,
    force_global_system_tag: bool = False,
) -> dict[str, np.ndarray | float]:
    """Extract and sort TOA-level arrays from a tempo/libstempo pulsar object."""
    arrays = _extract_sorted_base_toa_arrays(
        psr,
        system_tag_flags=system_tag_flags,
        force_global_system_tag=force_global_system_tag,
    )
    return {
        "times_toa_sec": arrays["times_toa_sec"],
        "first_toa_mjd": float(arrays["pets_mjd"][0]),
        "phase_pn_rad": arrays["phase_pn_rad"],
        "phase_tempo_resid_rad": arrays["phase_tempo_resid_rad"],
        "var_phase_rad2": arrays["var_phase_rad2"],
        "freq_mhz": arrays["freq_mhz"],
        "raw_system_tag_toa": arrays["raw_system_tag_toa"],
        "system_tag_toa": arrays["system_tag_toa"],
        "omgc0_par": arrays["omgc0_par"],
        "omgc_dot_par": arrays["omgc_dot_par"],
    }


def build_narrowband_payload_from_toas(
    *,
    times_toa_sec,
    phase_pn_rad,
    phase_tempo_resid_rad,
    var_phase_rad2,
    freq_mhz,
    omgc0_par,
    omgc_dot_par,
    psr=None,
    gap_threshold_sec: float = DEFAULT_GAP_THRESHOLD_SEC,
    dmx_metadata: DMXMetadata | None = None,
    raw_system_tag_toa=None,
    system_tag_toa=None,
    data_mode: str = "nb",
    force_global_system_tag: bool = False,
) -> NarrowbandTOAPayload:
    """Build a narrowband epoch-local payload from flat TOA-level arrays."""
    if data_mode != "nb":
        raise ValueError(
            "build_narrowband_payload_from_toas only supports narrowband data. "
            "Use build_wideband_payload_from_toas for wideband TOAs."
        )

    prepared = _prepare_sorted_toa_inputs(
        times_toa_sec=times_toa_sec,
        numeric_arrays={
            "phase_pn": phase_pn_rad,
            "phase_res": phase_tempo_resid_rad,
            "var": var_phase_rad2,
            "nu": freq_mhz,
        },
        raw_system_tag_toa=raw_system_tag_toa,
        system_tag_toa=system_tag_toa,
        rebase_to_zero=False,
        empty_message="TOA arrays cannot be empty",
        length_message="All TOA-level arrays must share the same length",
        raw_system_tag_length_message="raw_system_tag_toa must have the same length as TOA arrays",
        system_tag_length_message="system_tag_toa must have the same length as TOA arrays",
        force_global_system_tag=force_global_system_tag,
    )
    times = prepared["times"]
    phase_pn = prepared["phase_pn"]
    phase_res = prepared["phase_res"]
    var = prepared["var"]
    nu = prepared["nu"]
    system_tag = prepared["system_tag"]

    epoch_id = assign_epoch_ids_gap(times, gap_threshold_sec=float(gap_threshold_sec))
    # Narrowband keeps the historical "epoch of channels" abstraction because each
    # epoch can contribute multiple frequency channels to one KF update.
    times_epoch = compute_epoch_times_inverse_variance(times, var, epoch_id)

    phase_pn_by_epoch = _ragged_by_epoch(phase_pn, epoch_id)
    phase_res_by_epoch = _ragged_by_epoch(phase_res, epoch_id)
    var_by_epoch = _ragged_by_epoch(var, epoch_id)
    nu_by_epoch = _ragged_by_epoch(nu, epoch_id)
    system_tag_by_epoch = _ragged_by_epoch(system_tag, epoch_id, dtype=object)
    return NarrowbandTOAPayload(
        times_toa=times,
        phase_pn=phase_pn,
        phase_tempo_resid=phase_res,
        var_phase=var,
        freq_mhz=nu,
        epoch_id=epoch_id,
        system_tag=system_tag,
        times_epoch=times_epoch,
        phase_pn_by_epoch=phase_pn_by_epoch,
        phase_tempo_resid_by_epoch=phase_res_by_epoch,
        var_by_epoch=var_by_epoch,
        nu_by_epoch=nu_by_epoch,
        system_tag_by_epoch=system_tag_by_epoch,
        system_tags_unique=tuple(prepared["system_tags_unique"]),
        omgc0_par=float(omgc0_par),
        omgc_dot_par=float(omgc_dot_par),
        psr=psr,
        gap_threshold_sec=float(gap_threshold_sec),
        dmx_metadata=dmx_metadata,
        data_mode=data_mode,
    )


def load_narrowband(
    parfile: str,
    timfile: str,
    *,
    system_tag_flags: tuple[str, ...] = DEFAULT_SYSTEM_TAG_FLAGS,
    gap_threshold_sec: float = DEFAULT_GAP_THRESHOLD_SEC,
    force_global_system_tag: bool = False,
    dmx_parfile: str | None = None,
) -> NarrowbandTOAPayload:
    """Load real narrowband TOAs into an epoch-local payload."""
    psr = load_tempopulsar(parfile=parfile, timfile=timfile)
    arrays = extract_narrowband_sorted_toa_arrays_from_psr(
        psr=psr,
        system_tag_flags=system_tag_flags,
        force_global_system_tag=force_global_system_tag,
    )
    dmx_metadata = parse_dmx_metadata_from_parfile(
        dmx_parfile if dmx_parfile is not None else parfile,
        reference_mjd=float(arrays["first_toa_mjd"]),
    )
    return build_narrowband_payload_from_toas(
        times_toa_sec=arrays["times_toa_sec"],
        phase_pn_rad=arrays["phase_pn_rad"],
        phase_tempo_resid_rad=arrays["phase_tempo_resid_rad"],
        var_phase_rad2=arrays["var_phase_rad2"],
        freq_mhz=arrays["freq_mhz"],
        omgc0_par=arrays["omgc0_par"],
        omgc_dot_par=arrays["omgc_dot_par"],
        psr=psr,
        gap_threshold_sec=gap_threshold_sec,
        dmx_metadata=dmx_metadata,
        raw_system_tag_toa=arrays["raw_system_tag_toa"],
        system_tag_toa=arrays.get("system_tag_toa"),
        force_global_system_tag=force_global_system_tag,
    )
