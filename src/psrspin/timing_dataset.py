"""Row-aligned timing products used by the inference runtime.

``TimingDataset`` is the plain-data boundary between one fixed timing-model
evaluation and sampling; no PINT objects cross it.  The two relative clocks
have different meanings: ``ssb_toa_s`` is the pre-binary-delay barycentric
clock used by timing and GP responses, while ``state_time_s`` is the
full-delay-corrected pulse-emission clock used by the physical state model.
Both are measured from ``time_origin_mjd_tdb``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

_OWNED_TIMING_LABELS = frozenset({"Offset", "F0", "F1"})


@dataclass(slots=True, eq=False)
class TimingDataset:
    """Fixed scientific arrays with one shared row order and time origin.

    Canonical loaders validate the completed dataset once before returning it;
    internal inference code then trusts this typed boundary.  Retained
    timing-design columns must not include the exact labels ``Offset``, ``F0``,
    or ``F1``, because those directions belong to the physical
    phase/spin/spin-down model.
    """

    pulsar_name: str
    residual_s: np.ndarray
    site_toa_mjd: np.ndarray
    site_time_scale: np.ndarray
    ssb_toa_s: np.ndarray
    state_time_s: np.ndarray
    time_origin_mjd_tdb: np.longdouble
    nominal_uncertainty_s: np.ndarray
    frequency_mhz: np.ndarray
    backend_flags: np.ndarray
    omega_ref_rad_s: float
    sky_position_icrs: np.ndarray
    timing_design_matrix: np.ndarray
    timing_design_labels: tuple[str, ...]
    timing_design_units: tuple[str, ...]

    def validate(self) -> None:
        """Diagnose the compact scientific contract without mutating data."""
        if not isinstance(self.pulsar_name, str):
            raise TypeError("pulsar_name must be a string")
        if not self.pulsar_name.strip():
            raise ValueError("pulsar_name must be nonblank")

        if self.residual_s.ndim != 1:
            raise ValueError("residual_s must be 1-dimensional")
        n_rows = self.residual_s.size
        if n_rows == 0:
            raise ValueError("TimingDataset must contain at least one row")

        for name in (
            "site_toa_mjd",
            "site_time_scale",
            "ssb_toa_s",
            "state_time_s",
            "nominal_uncertainty_s",
            "frequency_mhz",
            "backend_flags",
        ):
            values = getattr(self, name)
            if values.ndim != 1 or values.size != n_rows:
                raise ValueError(f"{name} must be 1-dimensional and have {n_rows} rows")

        for name in (
            "residual_s",
            "site_toa_mjd",
            "ssb_toa_s",
            "state_time_s",
            "nominal_uncertainty_s",
            "frequency_mhz",
        ):
            if not np.all(np.isfinite(getattr(self, name))):
                raise ValueError(f"{name} must be finite")
        if not np.isfinite(self.time_origin_mjd_tdb):
            raise ValueError("time_origin_mjd_tdb must be finite")
        for name in ("nominal_uncertainty_s", "frequency_mhz"):
            if np.any(getattr(self, name) <= 0.0):
                raise ValueError(f"{name} must be positive")
        if np.ndim(self.omega_ref_rad_s) != 0:
            raise ValueError("omega_ref_rad_s must be a scalar")
        if not np.isfinite(self.omega_ref_rad_s) or self.omega_ref_rad_s <= 0.0:
            raise ValueError("omega_ref_rad_s must be finite and positive")

        for name in ("site_time_scale", "backend_flags"):
            values = getattr(self, name)
            if any(not isinstance(item, str) for item in values):
                raise TypeError(f"{name} values must be strings")
            if any(not item.strip() for item in values):
                raise ValueError(f"{name} values must be nonblank")

        if self.state_time_s[0] != 0.0:
            raise ValueError("state_time_s must start at zero")
        if np.any(np.diff(self.state_time_s) < 0.0):
            raise ValueError("state_time_s must be chronologically nondecreasing")
        position = self.sky_position_icrs
        if position.shape != (3,) or not np.all(np.isfinite(position)):
            raise ValueError("sky_position_icrs must be a finite length-3 vector")
        if not np.isclose(np.linalg.norm(position), 1.0, rtol=1.0e-10, atol=1.0e-12):
            raise ValueError("sky_position_icrs must be a unit vector")

        design = self.timing_design_matrix
        if design.ndim != 2 or design.shape[0] != n_rows:
            raise ValueError("timing_design_matrix must have shape (n_rows, n_columns)")
        if not np.all(np.isfinite(design)):
            raise ValueError("timing_design_matrix must be finite")

        labels = self.timing_design_labels
        units = self.timing_design_units
        for name, values in (
            ("timing_design_labels", labels),
            ("timing_design_units", units),
        ):
            if any(not isinstance(item, str) for item in values):
                raise TypeError(f"{name} values must be strings")
        if design.shape[1] != len(labels) or len(labels) != len(units):
            raise ValueError(
                "timing design matrix columns, labels, and units must have "
                "equal lengths"
            )
        if len(set(labels)) != len(labels):
            raise ValueError("timing_design_labels must be unique")
        if any(not label.strip() for label in labels):
            raise ValueError("timing_design_labels must be nonblank")
        if any(not unit.strip() for unit in units):
            raise ValueError("timing_design_units must be explicit and nonblank")
        retained_owned = _OWNED_TIMING_LABELS.intersection(labels)
        if retained_owned:
            raise ValueError(
                "retained PINT design labels duplicate physical-model ownership: "
                + ", ".join(sorted(retained_owned))
            )

    @property
    def n_rows(self) -> int:
        """Return the number of timing observations."""
        return self.residual_s.size


__all__ = ["TimingDataset"]
