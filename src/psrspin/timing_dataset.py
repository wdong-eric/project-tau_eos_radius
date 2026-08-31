"""Row-aligned timing products used by the inference runtime.

``PreparedTimingData`` is the plain-data boundary between one fixed timing-model
evaluation and sampling; no PINT objects cross it.  The two relative clocks
have different meanings: ``ssb_toa_s`` is the pre-binary-delay barycentric
clock used by timing and GP responses, while ``state_time_s`` is the
full-delay-corrected pulse-emission clock used by the physical state model.
Both are measured from the same internal preprocessing origin, which is not
stored in the prepared data.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np

_OWNED_TIMING_LABELS = frozenset({"Offset", "F0", "F1"})


@dataclass(slots=True, eq=False)
class PreparedTimingData:
    """Fixed scientific arrays with one shared row order.

    Construction validates the completed data once; internal inference code
    then trusts this typed boundary.  Retained
    timing-design columns must not include the exact labels ``Offset``, ``F0``,
    or ``F1``, because those directions belong to the physical
    phase/spin/spin-down model.
    """

    pulsar_name: str
    residual_s: np.ndarray
    ssb_toa_s: np.ndarray
    state_time_s: np.ndarray
    nominal_uncertainty_s: np.ndarray
    frequency_mhz: np.ndarray
    backend_flags: np.ndarray
    omega_ref_rad_s: float
    sky_position_icrs: np.ndarray
    timing_design_matrix: np.ndarray
    timing_design_labels: tuple[str, ...]
    timing_design_units: tuple[str, ...]

    @property
    def n_rows(self) -> int:
        """Return the number of timing observations."""
        return self.residual_s.size

    def to_timing_observation_view(self) -> SimpleNamespace:
        """Return a view of the timing dataset as a simple namespace with only fields needed for :class:`~psrspin.observations.timing_blocks.TimingObservationModel`.

        :return: A simple namespace with the following attributes:
            - residual_s: The timing residuals in seconds.
            - state_time_s: The pulse-emission times in seconds.
            - ssb_toa_s: The barycentric arrival times in seconds.
            - nominal_uncertainty_s: The nominal uncertainties in seconds.
            - omega_ref_rad_s: The reference angular frequency in radians per second.
        :rtype: SimpleNamespace
        """
        return SimpleNamespace(
            residual_s=self.residual_s,
            state_time_s=self.state_time_s,
            ssb_toa_s=self.ssb_toa_s,
            nominal_uncertainty_s=self.nominal_uncertainty_s,
            omega_ref_rad_s=self.omega_ref_rad_s,
        )

    def to_discovery_measurement_view(self) -> SimpleNamespace:
        """
        The dataset's relative SSB clock is translated to a small positive clock
        before calling Discovery, preserving float64 sub-second differences and
        keeping selected rows distinct from backend rows that Discovery masks to
        zero.  Both global and per-backend epoch memberships are checked before the view is returned.
        """
        from discovery import signals

        minimum = float(np.min(self.ssb_toa_s))
        # The smallest selected TOA must also sit more than Discovery's one-second
        # quantization width above the masked zero rows of other backends.
        # The minimum input time is mapped to exactly two seconds.
        translation = 2.0 - minimum
        translated_toa_s = self.ssb_toa_s + translation
        if not np.all(np.isfinite(translated_toa_s)) or np.any(translated_toa_s <= 1.0):
            raise ValueError(
                "Discovery quantization TOAs must be finite and more than one second "
                "above masked zero rows"
            )
        if not np.array_equal(
            signals.quantize(self.ssb_toa_s), signals.quantize(translated_toa_s)
        ):
            raise ValueError(
                "Positive Discovery clock translation changed global epoch membership"
            )
        for backend in np.unique(self.backend_flags):
            selected = self.backend_flags == backend
            if not np.array_equal(
                signals.quantize(self.ssb_toa_s[selected]),
                signals.quantize(translated_toa_s[selected]),
            ):
                raise ValueError(
                    "Positive Discovery clock translation changed a backend's ECORR "
                    "epoch membership"
                )
        return SimpleNamespace(
            name=self.pulsar_name,
            toas=translated_toa_s,
            toaerrs=self.nominal_uncertainty_s,
            backend_flags=self.backend_flags,
            pos=self.sky_position_icrs,
        )

    def to_discovery_fourier_view(self) -> SimpleNamespace:
        """Return a view of the timing dataset as a simple namespace with only fields
        needed for constructing the discovery Fourier design matrix, as part of the
        :class:`~psrspin.adapters.discovery_linear_model.DiscoveryLinearModel` build.

        :return: A simple namespace with the following attributes:
            - name: The name of the pulsar.
            - toas: The barycentric arrival times (SSB) of the pulses in seconds.
                The ``toas`` uses the SSB-relative clock (`ssb_toa_s`) measured from
                the shared internal preprocessing origin, without the
                measurement-view positive shift.  The origin itself is not stored.
            - freqs: The observing frequencies in MHz.
            - pos: The sky position of the pulsar in ICRS coordinates.
        :rtype: SimpleNamespace
        """
        return SimpleNamespace(
            name=self.pulsar_name,
            toas=self.ssb_toa_s,
            freqs=self.frequency_mhz,
            pos=self.sky_position_icrs,
        )

    def to_discovery_det_timing_design_view(self) -> SimpleNamespace:
        """Return a view of the timing dataset as a simple namespace with only fields needed for constructing the deterministic timing design matrix, as part of the :class:`~psrspin.adapters.discovery_linear_model.DiscoveryLinearModel` build.

        :return: A simple namespace with the following attributes:
            - matrix: The timing design matrix.
            - labels: The labels for the timing design matrix columns.
            - units: The units for the timing design matrix columns.
        :rtype: SimpleNamespace
        """
        return SimpleNamespace(
            matrix=self.timing_design_matrix,
            labels=self.timing_design_labels,
            units=self.timing_design_units,
        )

    def __post_init__(self) -> None:
        """Diagnose the compact scientific contract without mutating data."""
        if not isinstance(self.pulsar_name, str):
            raise TypeError("pulsar_name must be a string")
        if not self.pulsar_name.strip():
            raise ValueError("pulsar_name must be nonblank")

        if self.residual_s.ndim != 1:
            raise ValueError("residual_s must be 1-dimensional")
        n_rows = self.residual_s.size
        if n_rows == 0:
            raise ValueError("PreparedTimingData must contain at least one row")

        for name in (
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
            "ssb_toa_s",
            "state_time_s",
            "nominal_uncertainty_s",
            "frequency_mhz",
        ):
            if not np.all(np.isfinite(getattr(self, name))):
                raise ValueError(f"{name} must be finite")
        for name in ("nominal_uncertainty_s", "frequency_mhz"):
            if np.any(getattr(self, name) <= 0.0):
                raise ValueError(f"{name} must be positive")
        if np.ndim(self.omega_ref_rad_s) != 0:
            raise ValueError("omega_ref_rad_s must be a scalar")
        if not np.isfinite(self.omega_ref_rad_s) or self.omega_ref_rad_s <= 0.0:
            raise ValueError("omega_ref_rad_s must be finite and positive")

        if any(not isinstance(item, str) for item in self.backend_flags):
            raise TypeError("backend_flags values must be strings")
        if any(not item.strip() for item in self.backend_flags):
            raise ValueError("backend_flags values must be nonblank")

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


__all__ = ["PreparedTimingData"]
