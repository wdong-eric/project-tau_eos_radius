from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Literal

import numpy as np

from ..constants import DAY_TO_SECONDS
from timkf import NP_LONGDOUBLE_TYPE


DEFAULT_GAP_THRESHOLD_SEC = 1800.0
DEFAULT_SYSTEM_LABEL = "UNKNOWN"
DEFAULT_SYSTEM_FLAG_KEYS: tuple[str, ...] = ("sys", "be", "f", "group", "g")


def extract_sorted_toa_arrays_from_psr(
    psr, system_flag_keys: tuple[str, ...] = DEFAULT_SYSTEM_FLAG_KEYS
) -> dict[str, np.ndarray | float]:
    """Extract and sort TOA-level arrays from a tempo/libstempo pulsar object."""
    # sorted index
    isort = np.asarray(psr.pets()).argsort()
    # pulse emission times (pets) is in units of days
    pets = np.asarray(psr.pets()[isort], dtype=NP_LONGDOUBLE_TYPE)
    # time in seconds, shifted so that the first pet is 0
    times_toa = (pets - pets[0]) * DAY_TO_SECONDS

    # phase \propto pulse_number
    phase_pn = np.asarray(psr.pulse_number[isort], dtype=NP_LONGDOUBLE_TYPE)
    # phase relative to the first pulse (i.e. set the phase of the first pulse to 0)
    phase_pn = (phase_pn - phase_pn[0]) * (2 * np.pi)

    phase_res = np.asarray(psr.phaseresiduals()[isort], dtype=NP_LONGDOUBLE_TYPE)
    phase_res = phase_res * (2 * np.pi)

    # f_0 is in units of Hz
    f_0 = NP_LONGDOUBLE_TYPE(psr["F0"].val)
    # f_dot is in units of Hz/s
    f_dot = NP_LONGDOUBLE_TYPE(psr["F1"].val)
    # PEPOCH is in units of days (MJD)
    pe_epoch = NP_LONGDOUBLE_TYPE(psr["PEPOCH"].val)
    # update f_0 deterministically to the first pet
    f_0_at_first_toa = f_0 + f_dot * (pets[0] - pe_epoch) * DAY_TO_SECONDS

    # toaerrs are in units of us -> convert to seconds
    toa_errors_sec = np.asarray(psr.toaerrs[isort], dtype=NP_LONGDOUBLE_TYPE) * 1e-6
    # phase measurement error (to leading order)
    var_phase = (toa_errors_sec * f_0_at_first_toa * (2 * np.pi)) ** 2
    # record the frequency channel
    freq_mhz = np.asarray(psr.freqs[isort], dtype=NP_LONGDOUBLE_TYPE)

    system_label = _extract_system_labels_best_effort(
        psr, isort=isort, preferred_flag_keys=system_flag_keys
    )

    return {
        "times_toa_sec": np.asarray(times_toa, dtype=NP_LONGDOUBLE_TYPE),
        "phase_pn_rad": np.asarray(phase_pn, dtype=NP_LONGDOUBLE_TYPE),
        "phase_tempo_resid_rad": np.asarray(phase_res, dtype=NP_LONGDOUBLE_TYPE),
        "var_phase_rad2": np.asarray(var_phase, dtype=NP_LONGDOUBLE_TYPE),
        "freq_mhz": np.asarray(freq_mhz, dtype=NP_LONGDOUBLE_TYPE),
        "system_label_toa": np.asarray(system_label, dtype=object),
        "omgc0_par": float(f_0_at_first_toa * (2 * np.pi)),
        "omgc_dot_par": float(f_dot * (2 * np.pi)),
    }


def assign_epoch_ids_gap(
    times_toa_sec: np.ndarray, gap_threshold_sec: float = DEFAULT_GAP_THRESHOLD_SEC
) -> np.ndarray:
    """Cluster sorted TOAs into epochs using a simple time-gap threshold."""
    times = np.asarray(times_toa_sec, dtype=np.float64).reshape(-1)
    if times.size == 0:
        raise ValueError("times_toa_sec cannot be empty")
    if gap_threshold_sec <= 0:
        raise ValueError("gap_threshold_sec must be positive")

    epoch_id = np.zeros(times.shape[0], dtype=np.int32)
    current = 0
    for i in range(1, times.shape[0]):
        if (times[i] - times[i - 1]) > float(gap_threshold_sec):
            current += 1
        epoch_id[i] = current
    return epoch_id


def compute_epoch_times_inverse_variance(
    times_toa_sec: np.ndarray, var_phase_rad2: np.ndarray, epoch_id: np.ndarray
) -> np.ndarray:
    """Compute one representative epoch time via inverse-variance weighting."""
    times = np.asarray(times_toa_sec, dtype=np.float64).reshape(-1)
    var = np.asarray(var_phase_rad2, dtype=np.float64).reshape(-1)
    eid = np.asarray(epoch_id, dtype=np.int32).reshape(-1)

    if not (times.size == var.size == eid.size):
        raise ValueError(
            "times_toa_sec, var_phase_rad2, epoch_id must have same length"
        )

    n_epoch = int(eid.max()) + 1
    out = np.zeros(n_epoch, dtype=np.float64)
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


def _ragged_by_epoch(
    values: np.ndarray, epoch_id: np.ndarray
) -> tuple[np.ndarray, ...]:
    arr = np.asarray(values)
    eid = np.asarray(epoch_id, dtype=np.int32)
    n_epoch = int(eid.max()) + 1
    out: list[np.ndarray] = []
    for e in range(n_epoch):
        out.append(np.asarray(arr[eid == e], dtype=np.float64).reshape(-1))
    return tuple(out)


def _extract_system_labels_best_effort(
    psr, isort: np.ndarray, preferred_flag_keys: Iterable[str]
) -> np.ndarray:
    """Best-effort extraction of system labels from libstempo flags."""

    def _norm(vals):
        if vals is None:
            return None
        arr = np.asarray(vals, dtype=object).reshape(-1)
        if arr.shape[0] != isort.shape[0]:
            return None
        out = np.array([str(v).strip() for v in arr], dtype=object)
        out = np.where(out == "", DEFAULT_SYSTEM_LABEL, out)
        return out[isort]

    # Common libstempo API path.
    if hasattr(psr, "flagvals"):
        for key in preferred_flag_keys:
            try:
                vals = psr.flagvals(str(key))
                norm = _norm(vals)
                if norm is not None:
                    return norm
            except Exception:
                continue

    # Fallback to known per-TOA arrays if available.
    for attr in ("telescopes", "tel"):
        if hasattr(psr, attr):
            norm = _norm(getattr(psr, attr))
            if norm is not None:
                return norm

    return np.full(isort.shape[0], DEFAULT_SYSTEM_LABEL, dtype=object)


@dataclass(frozen=True)
class RealDataPayload:
    """Epoch-local real-data payload for DM/KF modeling."""

    times_toa: np.ndarray
    phase_pn: np.ndarray
    phase_tempo_resid: np.ndarray
    var_phase: np.ndarray
    freq_mhz: np.ndarray
    epoch_id: np.ndarray
    system_label: np.ndarray

    times_epoch: np.ndarray
    phase_pn_by_epoch: tuple[np.ndarray, ...]
    phase_tempo_resid_by_epoch: tuple[np.ndarray, ...]
    var_by_epoch: tuple[np.ndarray, ...]
    nu_by_epoch: tuple[np.ndarray, ...]
    system_by_epoch: tuple[tuple[str, ...], ...]

    omgc0_par: float
    omgc_dot_par: float
    psr: object | None
    gap_threshold_sec: float
    phase_unit: Literal["radian"] = "radian"

    def to_model_inputs(
        self,
        phase_source: Literal["pulse_number", "tempo_residual"] = "pulse_number",
    ) -> tuple[np.ndarray, list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
        """Return arrays expected by TwoComponentPhaseModelWithDM."""
        if phase_source == "pulse_number":
            data = self.phase_pn_by_epoch
        elif phase_source == "tempo_residual":
            data = self.phase_tempo_resid_by_epoch
        else:
            raise ValueError(
                "phase_source must be one of {'pulse_number', 'tempo_residual'}"
            )

        return (
            np.asarray(self.times_epoch, dtype=np.float64),
            [np.asarray(v, dtype=np.float64) for v in data],
            [np.asarray(v, dtype=np.float64) for v in self.var_by_epoch],
            [np.asarray(v, dtype=np.float64) for v in self.nu_by_epoch],
        )


def build_epoch_payload_from_toa_arrays(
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
    system_label_toa=None,
) -> RealDataPayload:
    """Build epoch-local payload from flat TOA-level arrays."""
    times = np.asarray(times_toa_sec, dtype=np.float64).reshape(-1)
    phase_pn = np.asarray(phase_pn_rad, dtype=np.float64).reshape(-1)
    phase_res = np.asarray(phase_tempo_resid_rad, dtype=np.float64).reshape(-1)
    var = np.asarray(var_phase_rad2, dtype=np.float64).reshape(-1)
    nu = np.asarray(freq_mhz, dtype=np.float64).reshape(-1)

    n = times.shape[0]
    if n == 0:
        raise ValueError("TOA arrays cannot be empty")
    if not (
        phase_pn.shape[0] == phase_res.shape[0] == var.shape[0] == nu.shape[0] == n
    ):
        raise ValueError("All TOA-level arrays must share the same length")

    isort = np.argsort(times)
    times = times[isort]
    phase_pn = phase_pn[isort]
    phase_res = phase_res[isort]
    var = var[isort]
    nu = nu[isort]

    if system_label_toa is None:
        system_label = np.full(n, DEFAULT_SYSTEM_LABEL, dtype=object)
    else:
        labels = np.asarray(system_label_toa, dtype=object).reshape(-1)
        if labels.shape[0] != n:
            raise ValueError("system_label_toa must have the same length as TOA arrays")
        system_label = labels[isort]
        system_label = np.array([str(v).strip() for v in system_label], dtype=object)
        system_label = np.where(system_label == "", DEFAULT_SYSTEM_LABEL, system_label)

    epoch_id = assign_epoch_ids_gap(times, gap_threshold_sec=float(gap_threshold_sec))
    times_epoch = compute_epoch_times_inverse_variance(times, var, epoch_id)

    phase_pn_by_epoch = _ragged_by_epoch(phase_pn, epoch_id)
    phase_res_by_epoch = _ragged_by_epoch(phase_res, epoch_id)
    var_by_epoch = _ragged_by_epoch(var, epoch_id)
    nu_by_epoch = _ragged_by_epoch(nu, epoch_id)

    n_epoch = int(epoch_id.max()) + 1
    system_by_epoch: list[tuple[str, ...]] = []
    for e in range(n_epoch):
        vals = np.asarray(system_label[epoch_id == e], dtype=object).reshape(-1)
        unique = tuple(sorted({str(v) for v in vals if str(v).strip() != ""}))
        if len(unique) == 0:
            unique = (DEFAULT_SYSTEM_LABEL,)
        system_by_epoch.append(unique)

    return RealDataPayload(
        times_toa=np.asarray(times, dtype=NP_LONGDOUBLE_TYPE),
        phase_pn=np.asarray(phase_pn, dtype=NP_LONGDOUBLE_TYPE),
        phase_tempo_resid=np.asarray(phase_res, dtype=NP_LONGDOUBLE_TYPE),
        var_phase=np.asarray(var, dtype=NP_LONGDOUBLE_TYPE),
        freq_mhz=np.asarray(nu, dtype=NP_LONGDOUBLE_TYPE),
        epoch_id=np.asarray(epoch_id, dtype=np.int32),
        system_label=np.asarray(system_label, dtype=object),
        times_epoch=np.asarray(times_epoch, dtype=NP_LONGDOUBLE_TYPE),
        phase_pn_by_epoch=tuple(
            np.asarray(v, dtype=NP_LONGDOUBLE_TYPE) for v in phase_pn_by_epoch
        ),
        phase_tempo_resid_by_epoch=tuple(
            np.asarray(v, dtype=NP_LONGDOUBLE_TYPE) for v in phase_res_by_epoch
        ),
        var_by_epoch=tuple(
            np.asarray(v, dtype=NP_LONGDOUBLE_TYPE) for v in var_by_epoch
        ),
        nu_by_epoch=tuple(np.asarray(v, dtype=NP_LONGDOUBLE_TYPE) for v in nu_by_epoch),
        system_by_epoch=tuple(system_by_epoch),
        omgc0_par=float(omgc0_par),
        omgc_dot_par=float(omgc_dot_par),
        psr=psr,
        gap_threshold_sec=float(gap_threshold_sec),
    )


class PulsarDataLoader:
    """Load pulsar timing data into epoch-local arrays for DM/KF inference."""

    def __init__(
        self,
        dtype: str,
        software: str = "tempo",
        *,
        gap_threshold_sec: float = DEFAULT_GAP_THRESHOLD_SEC,
        system_flag_keys: tuple[str, ...] = DEFAULT_SYSTEM_FLAG_KEYS,
    ):
        self.supported_software = ["tempo"]
        self.supported_dtypes = ["numpy", "jax"]

        self.software = software
        self._validate_software()
        self.dtype = dtype
        self._validate_dtype()
        self.gap_threshold_sec = float(gap_threshold_sec)
        self.system_flag_keys = tuple(system_flag_keys)

    def _validate_software(self):
        if self.software not in self.supported_software:
            raise ValueError(
                f"Software {self.software} not supported. Currently only supported: {', '.join(self.supported_software)}"
            )

    def _validate_dtype(self):
        if self.dtype not in self.supported_dtypes:
            raise ValueError(
                f"Data type {self.dtype} not supported. Currently only supported: {', '.join(self.supported_dtypes)}"
            )

    def load(self, parfile: str, timfile: str) -> RealDataPayload:
        """Load real TOAs and return an epoch-local payload."""
        try:
            import libstempo as t2
        except Exception as exc:
            raise ImportError(
                "libstempo is required to load real pulsar data files."
            ) from exc

        psr = t2.tempopulsar(parfile=parfile, timfile=timfile)
        arrays = extract_sorted_toa_arrays_from_psr(
            psr=psr, system_flag_keys=self.system_flag_keys
        )

        return build_epoch_payload_from_toa_arrays(
            times_toa_sec=arrays["times_toa_sec"],
            phase_pn_rad=arrays["phase_pn_rad"],
            phase_tempo_resid_rad=arrays["phase_tempo_resid_rad"],
            var_phase_rad2=arrays["var_phase_rad2"],
            freq_mhz=arrays["freq_mhz"],
            omgc0_par=arrays["omgc0_par"],
            omgc_dot_par=arrays["omgc_dot_par"],
            psr=psr,
            gap_threshold_sec=self.gap_threshold_sec,
            system_label_toa=arrays["system_label_toa"],
        )
