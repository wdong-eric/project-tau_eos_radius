from .base import ModelConfig
from .two_component.phase_dm.phase_dm import TwoComponentPhaseModelWithDM

# Backward-compatible alias used by older code paths.
TwoComponentPhaseModel = TwoComponentPhaseModelWithDM

__all__ = [
    "ModelConfig",
    "TwoComponentPhaseModel",
    "TwoComponentPhaseModelWithDM",
]
