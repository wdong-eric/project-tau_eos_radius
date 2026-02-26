from .base import ModelConfig, MyBaseModel
from .two_component.phase_dm.phase_dm import TwoComponentPhaseModelWithDM

# Backward-compatible alias used by older code paths.
TwoComponentPhaseModel = TwoComponentPhaseModelWithDM

__all__ = [
    "ModelConfig",
    "MyBaseModel",
    "TwoComponentPhaseModel",
    "TwoComponentPhaseModelWithDM",
]
