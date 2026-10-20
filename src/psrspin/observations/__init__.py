"""Canonical observation-side timing data and likelihood components.

This package owns prepared timing data, Enterprise PINT/Tempo2 preprocessing,
Feather input, pinned-Discovery measurement noise and marginalized design
construction, and timing-block observation geometry. Physical dynamics and
Kalman propagation remain in :mod:`psrspin.statespace`; sampler execution
remains in :mod:`psrspin.inference`.
"""

from .data import SECONDS_PER_DAY, SpinPulsar
from .timing_blocks import (
    TimingMeasurementBlocks,
    TimingObservationModel,
    build_timing_observation_model,
)

__all__ = [
    "SECONDS_PER_DAY",
    "SpinPulsar",
    "TimingMeasurementBlocks",
    "TimingObservationModel",
    "build_timing_observation_model",
]
