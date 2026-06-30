from __future__ import annotations

import configparser
from dataclasses import dataclass

import numpy as np
import pytest

import scripts.run_single_model as run_single_model
from timkf.models import TwoComponentPhaseModel, WTN1CPhaseModel


@dataclass(frozen=True)
class DummyPayload:
    omgc0_par: float = 1.0
    system_tags_unique: tuple[str, ...] = ("GLOBAL",)


def _cfg(model_name: str) -> configparser.ConfigParser:
    cfg = configparser.ConfigParser()
    cfg.read_dict(
        {
            "model_spec": {"name": model_name},
            "data_spec": {
                "data_mode": "nb",
                "numeric_impl": "jax",
                "tie_initial_spin_offsets": "true",
            },
        }
    )
    return cfg


def _model_kwargs() -> dict[str, object]:
    return {
        "times": np.array([0.0, 10.0, 30.0], dtype=np.float64),
        "data": [
            np.array([0.0], dtype=np.float64),
            np.array([1.0e-4], dtype=np.float64),
            np.array([2.0e-4], dtype=np.float64),
        ],
        "meas_cov_diag": [
            np.array([1.0e-6], dtype=np.float64),
            np.array([1.0e-6], dtype=np.float64),
            np.array([1.0e-6], dtype=np.float64),
        ],
        "system_tag_by_epoch": [
            np.array(["GLOBAL"], dtype=object),
            np.array(["GLOBAL"], dtype=object),
            np.array(["GLOBAL"], dtype=object),
        ],
    }


@pytest.mark.parametrize(
    ("model_name", "expected_cls"),
    [
        ("wtn1c", WTN1CPhaseModel),
        ("strn2c", TwoComponentPhaseModel),
    ],
)
def test_build_model_context_supports_population_model_names(
    model_name: str,
    expected_cls: type,
):
    context = run_single_model._build_model_context(
        _cfg(model_name),
        DummyPayload(),
        _model_kwargs(),
    )

    assert isinstance(context.model, expected_cls)
    assert context.supports_state_diagnostic is False


def test_build_model_context_wtn_transform_does_not_require_qc():
    context = run_single_model._build_model_context(
        _cfg("wtn1c"),
        DummyPayload(),
        _model_kwargs(),
    )

    params = context.transform_fn(
        {
            "delta_phic_0": 0.0,
            "z_delta_omgc_0": 0.0,
            "z_delta_omgc_dot": 0.0,
            "EFAC_GLOBAL": 1.0,
            "EQUAD_GLOBAL": 0.0,
            "jitter_GLOBAL": 0.0,
        }
    )

    assert "Qc" not in params


def test_build_model_context_rejects_legacy_two_component_name():
    with pytest.raises(ValueError, match="Unknown model 'two_component'"):
        run_single_model._build_model_context(
            _cfg("two_component"),
            DummyPayload(),
            _model_kwargs(),
        )
