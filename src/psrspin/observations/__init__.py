"""Canonical observation-side timing data and likelihood components.

This package owns prepared timing data, one-shot PINT preprocessing,
pinned-Discovery measurement noise and marginalized design construction, and
timing-block observation geometry. Physical dynamics and Kalman propagation
remain in :mod:`psrspin.statespace`; sampler execution remains in
:mod:`psrspin.inference`.
"""

from .data import SpinPulsar
from .pint import SECONDS_PER_DAY, load_spin_pulsar_from_pint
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
    "load_spin_pulsar_from_pint",
]
