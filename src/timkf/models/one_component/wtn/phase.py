from ..strn.phase import STRN1CPhaseModel


class WTN1CPhaseModel(STRN1CPhaseModel):
    """Deterministic one-component WTN null: a thin wrapper around STRN1CPhaseModel that fixes Qc=0."""

    def prepare(self, params):
        if "Qc" in params:
            raise ValueError("WTN fixes Qc=0; omit Qc or use STRN.")
        return super().prepare({**params, "Qc": 0.0})
