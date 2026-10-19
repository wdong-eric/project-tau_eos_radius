"""Row-aligned timing products used by the inference runtime.

``SpinPulsar`` wraps a Discovery Pulsar as the plain-data boundary between one
fixed timing-model evaluation and sampling; no PINT objects cross it. The two
relative clocks have different meanings: ``pulsar.toas`` is the pre-binary-delay barycentric
clock used by timing and GP responses, while ``state_time_s`` is the
full-delay-corrected pulse-emission clock used by the physical state model.
Both are measured from the same internal preprocessing origin, which is not
stored in the prepared data.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Literal, Self, assert_never

import numpy as np

if TYPE_CHECKING:
    from discovery.pulsar import Pulsar
    from jaxtyping import Float64

SECONDS_PER_DAY = 86400.0
_OWNED_TIMING_LABELS = frozenset({"Offset", "F0", "F1"})


@dataclass(slots=True, eq=False)
class SpinPulsar:
    """A Discovery Pulsar plus the physical clock and reference spin frequency.

    Construction validates one shared row order for all arrays. The wrapped
    pulsar owns residuals, SSB times, uncertainties, frequencies, position,
    retained timing columns, and flags; no live PINT objects are retained.
    Exact ``Offset``, ``F0``, and ``F1`` columns are excluded because the physical
    phase/spin/spin-down model owns those directions.
    """

    pulsar: Pulsar
    state_time_s: Float64[np.ndarray, "n_rows"]  # noqa
    omega_ref_rad_s: float
    timing_design_units: tuple[str, ...] | None = None

    @classmethod
    def from_feather(cls, path: str | Path) -> Self:
        from discovery import signals
        from discovery.pulsar import Pulsar
        from pyarrow import feather

        from .feather import FeatherMetadata

        path = Path(path)
        table = feather.read_table(path)
        metadata = FeatherMetadata.model_validate_json(
            table.schema.metadata[b"psrspin"]
        )
        discovery_psr = Pulsar.read_feather(path)
        state_time_s = table["state_time_s"].to_numpy()
        for name in discovery_psr.flags:
            # Discovery stringifies null flags;
            # Arrow preserves None separately from the literal string "None".
            discovery_psr.flags[name] = np.asarray(
                table[f"flags_{name}"].to_pylist(), dtype=object
            )
        # convert python list from json to np.array
        discovery_psr.pos = np.asarray(discovery_psr.pos)

        # barycentric toas relative to origin
        absolute_ssb_toa_s = np.asarray(discovery_psr.toas, dtype=np.longdouble)
        origin_s = np.longdouble(metadata.time_origin_mjd) * np.longdouble(
            SECONDS_PER_DAY
        )
        ssb_toa_s = np.asarray(absolute_ssb_toa_s - origin_s, dtype=np.float64)
        if not np.array_equal(
            signals.quantize(discovery_psr.toas), signals.quantize(ssb_toa_s)
        ):
            raise ValueError("Feather clock rebasing changed global epoch membership")

        # Keep every row array and flag aligned in stable emission-time order.
        order = np.argsort(state_time_s, kind="stable")
        state_time_s = state_time_s[order]
        discovery_psr.toas = ssb_toa_s
        row_fields = Pulsar.columns + Pulsar.vector_columns + Pulsar.tensor_columns
        for name in row_fields:
            if hasattr(discovery_psr, name):
                setattr(discovery_psr, name, getattr(discovery_psr, name)[order])
        for name in discovery_psr.flags:
            discovery_psr.flags[name] = discovery_psr.flags[name][order]
        discovery_psr.mintoa = np.min(discovery_psr.toas)
        discovery_psr.maxtoa = np.max(discovery_psr.toas)

        # Remove Offset, F0, and F1, which belong to the physical model,
        # using one mask for the design matrix, labels, and available units.
        labels = discovery_psr.fitpars
        units = metadata.timing_design_units
        keep = np.asarray(
            [label not in _OWNED_TIMING_LABELS for label in labels], dtype=bool
        )
        retained_units = (
            None
            if units is None
            else tuple(unit for unit, retain in zip(units, keep, strict=True) if retain)
        )
        discovery_psr.Mmat = discovery_psr.Mmat[:, keep]
        discovery_psr.fitpars = tuple(
            label for label, retain in zip(labels, keep, strict=True) if retain
        )

        return cls(
            pulsar=discovery_psr,
            state_time_s=state_time_s,
            omega_ref_rad_s=metadata.omega_ref_rad_s,
            timing_design_units=retained_units,
        )

    @classmethod
    def from_partim(
        cls,
        parfile: str | Path,
        timfile: str | Path,
        *,
        timing_engine: Literal["tempo2", "pint"],
        feather_path: str | Path,
        allow_reduced_precision: bool = False,
    ) -> Self:
        """Export par/tim inputs and load the resulting Feather file.

        Repeated Tempo2 loads can crash; use a fresh Python process for each Tempo2 export.
        """
        from psrspin.observations.enterprise import (
            export_pint_feather,
            export_tempo2_feather,
        )

        if timing_engine == "tempo2":
            export_tempo2_feather(
                parfile,
                timfile,
                feather_path,
                allow_reduced_precision=allow_reduced_precision,
            )
        elif timing_engine == "pint":
            export_pint_feather(
                parfile,
                timfile,
                feather_path,
                allow_reduced_precision=allow_reduced_precision,
            )
        else:
            assert_never(timing_engine)

        return cls.from_feather(feather_path)

    @property
    def n_rows(self) -> int:
        """Return the number of timing observations."""
        return self.pulsar.residuals.size

    def __post_init__(self):
        """Validate the pulsar."""
        if not isinstance(self.pulsar.name, str) or not self.pulsar.name.strip():
            raise ValueError("pulsar.name must be a nonblank string")
        if self.pulsar.residuals.size == 0:
            raise ValueError("pulsar.residuals must be non-empty")
        if self.pulsar.residuals.ndim != 1 or not np.all(
            np.isfinite(self.pulsar.residuals)
        ):
            raise ValueError("pulsar.residuals must be a finite 1-dimensional array")
        for name in ("toas", "toaerrs", "freqs"):
            values = getattr(self.pulsar, name)
            if (
                values.ndim != 1
                or not np.all(np.isfinite(values))
                or values.size != self.n_rows
            ):
                raise ValueError(
                    f"pulsar.{name} must be a finite 1-dimensional array of size {self.n_rows}"
                )
        if (
            self.state_time_s.ndim != 1
            or self.state_time_s.size != self.n_rows
            or not np.all(np.isfinite(self.state_time_s))
        ):
            raise ValueError(
                f"state_time_s must be a finite 1-dimensional array of size {self.n_rows}"
            )
        if self.state_time_s[0] != 0.0 or np.any(np.diff(self.state_time_s) < 0.0):
            raise ValueError(
                "state_time_s must start at zero and be chronologically nondecreasing"
            )
        for name in ("toaerrs", "freqs"):
            values = getattr(self.pulsar, name)
            if np.any(values <= 0.0):
                raise ValueError(f"pulsar.{name} must be positive")

        if (
            np.ndim(self.omega_ref_rad_s) != 0
            or not np.isfinite(self.omega_ref_rad_s)
            or self.omega_ref_rad_s <= 0.0
        ):
            raise ValueError("omega_ref_rad_s must be a finite positive scalar")
        # metadata validation
        pos = self.pulsar.pos
        if pos.shape != (3,) or not np.all(np.isfinite(pos)):
            raise ValueError("pulsar.pos must be a finite length-3 vector")
        if not np.isclose(np.linalg.norm(pos), 1.0, rtol=1.0e-10, atol=1.0e-12):
            raise ValueError("pulsar.pos must be a unit vector")
        # timing design validation
        design = self.pulsar.Mmat
        labels = self.pulsar.fitpars
        units = self.timing_design_units
        if design.ndim != 2 or design.shape[0] != self.n_rows:
            raise ValueError("pulsar.Mmat must have shape (n_rows, n_columns)")
        if not np.all(np.isfinite(design)):
            raise ValueError("pulsar.Mmat must be finite")
        if any(not isinstance(label, str) for label in labels):
            raise TypeError("pulsar.fitpars values must be strings")
        if len(set(labels)) != len(labels):
            raise ValueError("pulsar.fitpars must be unique")
        if any(not label.strip() for label in labels):
            raise ValueError("pulsar.fitpars must be nonblank")
        if design.shape[1] != len(labels):
            raise ValueError(
                "pulsar.Mmat columns and pulsar.fitpars must have equal lengths"
            )
        retained_owned = _OWNED_TIMING_LABELS.intersection(labels)
        if retained_owned:
            raise ValueError(
                f"retained PINT design labels duplicate physical-model ownership: {', '.join(sorted(retained_owned))}"
            )
        if units is not None:
            if len(units) != len(labels):
                raise ValueError(
                    "timing_design_units must have the same length as pulsar.fitpars"
                )
            if any(not isinstance(unit, str) for unit in units):
                raise TypeError("timing_design_units values must be strings")
            if any(not unit.strip() for unit in units):
                raise ValueError("timing_design_units must be nonblank")
        # flags
        for name, values in self.pulsar.flags.items():
            if not isinstance(name, str) or not name.strip():
                raise ValueError(f"pulsar.flags key {name!r} must be a nonblank string")
            if values.ndim != 1 or values.size != self.n_rows:
                raise ValueError(
                    f"pulsar.flags[{name!r}] must be a 1-dimensional array "
                    f"of size {self.n_rows}"
                )
            if any(
                value is not None and not isinstance(value, str) for value in values
            ):
                raise TypeError(
                    f"pulsar.flags[{name!r}] values must be strings or None"
                )

    def to_timing_observation_view(self) -> SimpleNamespace:
        """Return the fields needed by the physical timing observation model.

        :return: A simple namespace with the following attributes:
            - residual_s: The timing residuals in seconds.
            - state_time_s: The pulse-emission times in seconds.
            - ssb_toa_s: The barycentric arrival times in seconds.
            - nominal_uncertainty_s: The nominal uncertainties in seconds.
            - omega_ref_rad_s: The reference angular frequency in radians per second.
        :rtype: SimpleNamespace
        """
        return SimpleNamespace(
            residual_s=self.pulsar.residuals,
            state_time_s=self.state_time_s,
            ssb_toa_s=self.pulsar.toas,
            nominal_uncertainty_s=self.pulsar.toaerrs,
            omega_ref_rad_s=self.omega_ref_rad_s,
        )

    def to_discovery_fourier_view(self) -> SimpleNamespace:
        """Return the fields needed for the Discovery Fourier design matrix in the
        :class:`~psrspin.observations.design.DiscoveryLinearModel` build.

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
            name=self.pulsar.name,
            toas=self.pulsar.toas,
            freqs=self.pulsar.freqs,
            pos=self.pulsar.pos,
        )

    def to_discovery_det_timing_design_view(self) -> SimpleNamespace:
        """Return a view used to construct the deterministic timing design matrix.

        This view supplies the fields required by the
        :class:`~psrspin.observations.design.DiscoveryLinearModel` build.

        :return: A simple namespace with the following attributes:
            - matrix: The timing design matrix.
            - labels: The labels for the timing design matrix columns.
            - units: The units for the timing design matrix columns.
        :rtype: SimpleNamespace
        """
        return SimpleNamespace(
            matrix=self.pulsar.Mmat,
            labels=tuple(self.pulsar.fitpars),
            units=self.timing_design_units,
        )

    def to_discovery_measurement_view(self, *, selection_flag: str) -> SimpleNamespace:
        """
        The pulsar's relative SSB clock is translated to a small positive clock
        before calling Discovery, preserving float64 sub-second differences and
        keeping selected rows distinct from backend rows that Discovery masks to
        zero.  Both global and per-backend epoch memberships are checked before the view is returned.
        """
        from discovery import signals

        # resolve and validate the selected flag before quantization
        if selection_flag not in self.pulsar.flags:
            raise ValueError(
                f"Measurement flag {selection_flag!r} not found in pulsar.flags"
            )
        backend_flags = self.pulsar.flags[selection_flag]
        if any(value is None or not value.strip() for value in backend_flags):
            raise ValueError(
                f"Measurement flag {selection_flag!r} must be nonblank on every TOA"
            )

        minimum = float(np.min(self.pulsar.toas))
        # The smallest selected TOA must also sit more than Discovery's one-second
        # quantization width above the masked zero rows of other backends.
        # The minimum input time is mapped to exactly two seconds.
        translation = 2.0 - minimum
        translated_toa_s = self.pulsar.toas + translation
        if not np.all(np.isfinite(translated_toa_s)) or np.any(translated_toa_s <= 1.0):
            raise ValueError(
                "Discovery quantization TOAs must be finite and more than one second "
                "above masked zero rows"
            )
        if not np.array_equal(
            signals.quantize(self.pulsar.toas), signals.quantize(translated_toa_s)
        ):
            raise ValueError(
                "Positive Discovery clock translation changed global epoch membership"
            )
        for backend in np.unique(backend_flags):
            selected = backend_flags == backend
            if not np.array_equal(
                signals.quantize(self.pulsar.toas[selected]),
                signals.quantize(translated_toa_s[selected]),
            ):
                raise ValueError(
                    "Positive Discovery clock translation changed a backend's ECORR "
                    "epoch membership"
                )
        return SimpleNamespace(
            name=self.pulsar.name,
            toas=translated_toa_s,
            toaerrs=self.pulsar.toaerrs,
            backend_flags=backend_flags,
            pos=self.pulsar.pos,
        )


__all__ = ["SpinPulsar"]
