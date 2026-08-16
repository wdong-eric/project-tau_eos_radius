from ..strn.phase import STRN1CPhaseModel


class WTN1CPhaseModel(STRN1CPhaseModel):
    """Deterministic one-component WTN null: a thin wrapper around STRN1CPhaseModel that fixes Qc=0."""

    def _params_with_fixed_qc(self, params):
        if "Qc" in params:
            raise ValueError("WTN fixes Qc=0; omit Qc or use STRN.")
        return {**params, "Qc": 0.0}

    def _make_dynamic_kf_terms(self, params):
        return super()._make_dynamic_kf_terms(self._params_with_fixed_qc(params))

    def prepare(self, params):
        return super().prepare(params)
