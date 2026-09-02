"""Canonical observation-side timing data and likelihood components.

This package owns prepared timing data, one-shot PINT preprocessing,
pinned-Discovery measurement noise and marginalized design construction, and
timing-block observation geometry. Physical dynamics and Kalman propagation
remain in :mod:`psrspin.statespace`; sampler execution remains in
:mod:`psrspin.inference`.
"""

from .data import PreparedTimingData
from .pint import load_pint_timing_dataset
from .timing_blocks import (
    TimingMeasurementBlocks,
    TimingObservationModel,
    build_timing_observation_model,
)

__all__ = [
    "PreparedTimingData",
    "TimingMeasurementBlocks",
    "TimingObservationModel",
    "build_timing_observation_model",
    "load_pint_timing_dataset",
]
