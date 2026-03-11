import os

import numpy as np
import pytest

from timkf.kalman import KalmanFilterStandard
from timkf.models import ModelConfig, TwoComponentPhaseModelWithDM
from timkf.pipeline.data_handling import (
    PulsarDataLoader,
    assign_epoch_ids_gap,
    compute_epoch_times_inverse_variance,
    build_epoch_payload_from_toa_arrays,
    extract_sorted_toa_arrays_from_psr,
    DEFAULT_SYSTEM_LABEL,
)


def test_assign_epoch_ids_gap_mixed_spacing():
    times = np.array([0.0, 8.0, 15.0, 1200.0, 1205.0, 5000.0], dtype=np.float64)
    epoch_id = assign_epoch_ids_gap(times, gap_threshold_sec=60.0)
    assert np.array_equal(epoch_id, np.array([0, 0, 0, 1, 1, 2], dtype=np.int32))


def test_compute_epoch_times_inverse_variance_matches_weighted_mean():
    times = np.array([10.0, 20.0, 100.0, 112.0], dtype=np.float64)
    var = np.array([1.0, 4.0, 9.0, 1.0], dtype=np.float64)
    epoch = np.array([0, 0, 1, 1], dtype=np.int32)
    out = compute_epoch_times_inverse_variance(times, var, epoch)

    expected0 = (10.0 * 1.0 + 20.0 * 0.25) / (1.0 + 0.25)
    expected1 = (100.0 * (1.0 / 9.0) + 112.0 * 1.0) / ((1.0 / 9.0) + 1.0)
    assert np.allclose(out, np.array([expected0, expected1], dtype=np.float64))


def test_build_payload_ragged_and_phase_selection_and_system_fallback():
    # Intentionally unsorted TOAs to verify internal sorting.
    times = np.array([100.0, 0.0, 5.0, 101.0, 500.0], dtype=np.float64)
    phase_pn = np.array([1.0, 0.0, 0.2, 1.2, 2.5], dtype=np.float64)
    phase_res = np.array([0.8, -0.1, 0.1, 1.0, 2.2], dtype=np.float64)
    var = np.array([4.0, 1.0, 1.0, 4.0, 2.0], dtype=np.float64)
    freq = np.array([1400.0, 800.0, 900.0, 1600.0, 700.0], dtype=np.float64)

    payload = build_epoch_payload_from_toa_arrays(
        times_toa_sec=times,
        phase_pn_rad=phase_pn,
        phase_tempo_resid_rad=phase_res,
        var_phase_rad2=var,
        freq_mhz=freq,
        omgc0_par=120.0,
        omgc_dot_par=-1e-10,
        gap_threshold_sec=30.0,
    )

    assert np.all(np.diff(payload.times_toa) >= 0.0)
    assert payload.times_epoch.shape == (3,)
    assert [arr.size for arr in payload.phase_pn_by_epoch] == [2, 2, 1]
    assert [arr.size for arr in payload.nu_by_epoch] == [2, 2, 1]
    assert all(lbl == DEFAULT_SYSTEM_LABEL for lbl in payload.system_label)
    assert payload.system_by_epoch[0] == (DEFAULT_SYSTEM_LABEL,)

    t_pn, y_pn, r_pn, nu_pn = payload.to_model_inputs("pulse_number")
    t_rs, y_rs, r_rs, nu_rs = payload.to_model_inputs("tempo_residual")
    assert t_pn.shape == (3,)
    assert len(y_pn) == len(r_pn) == len(nu_pn) == 3
    assert len(y_rs) == len(r_rs) == len(nu_rs) == 3
    assert not np.allclose(np.concatenate(y_pn), np.concatenate(y_rs))


def test_extract_sorted_toa_arrays_from_psr_fake_object():
    class _Param:
        def __init__(self, val):
            self.val = val

    class _FakePsr:
        def __init__(self):
            self._pets = np.array([2.0, 1.0, 1.01], dtype=np.float64)
            self.pulse_number = np.array([102, 100, 101], dtype=np.float64)
            self.toaerrs = np.array([1.0, 1.0, 1.0], dtype=np.float64)  # us
            self.freqs = np.array([1400.0, 700.0, 900.0], dtype=np.float64)
            self._phase_res = np.array([0.02, 0.00, 0.01], dtype=np.float64)
            self._flag_sys = np.array(["A", "A", "B"], dtype=object)
            self._params = {
                "F0": _Param(10.0),
                "F1": _Param(0.0),
                "PEPOCH": _Param(0.0),
            }

        def pets(self):
            return self._pets

        def phaseresiduals(self):
            return self._phase_res

        def flagvals(self, key):
            if key == "sys":
                return self._flag_sys
            return None

        def __getitem__(self, key):
            return self._params[key]

    arrays = extract_sorted_toa_arrays_from_psr(_FakePsr())
    assert arrays["times_toa_sec"].shape == (3,)
    assert np.all(np.diff(arrays["times_toa_sec"]) >= 0.0)
    assert arrays["phase_pn_rad"].shape == (3,)
    assert arrays["phase_tempo_resid_rad"].shape == (3,)
    assert arrays["var_phase_rad2"].shape == (3,)
    assert arrays["freq_mhz"].shape == (3,)
    assert arrays["system_label_toa"].tolist() == ["A", "B", "A"]


def test_payload_to_model_inputs_integration_smoke():
    rng = np.random.default_rng(42)

    n_epoch = 20
    t_epoch = np.arange(n_epoch, dtype=np.float64) * 86400.0
    phase_pn = []
    phase_res = []
    var = []
    freq = []
    times = []
    for te in t_epoch:
        m = int(rng.integers(2, 5))
        dt = np.linspace(0.0, 2.0, m, dtype=np.float64)
        times.append(te + dt)
        phase_pn.append(rng.normal(0.0, 1e-4, size=m))
        phase_res.append(rng.normal(0.0, 1e-4, size=m))
        var.append(np.full(m, 5e-7, dtype=np.float64))
        freq.append(np.sort(rng.choice(np.array([700.0, 900.0, 1400.0, 2200.0]), size=m, replace=False)))

    payload = build_epoch_payload_from_toa_arrays(
        times_toa_sec=np.concatenate(times),
        phase_pn_rad=np.concatenate(phase_pn),
        phase_tempo_resid_rad=np.concatenate(phase_res),
        var_phase_rad2=np.concatenate(var),
        freq_mhz=np.concatenate(freq),
        omgc0_par=120.0,
        omgc_dot_par=-1e-10,
        gap_threshold_sec=30.0,
    )
    times_m, y_by_epoch, r_by_epoch, nu_by_epoch = payload.to_model_inputs("pulse_number")

    cfg = ModelConfig(
        numeric_impl="numpy",
        subtract_linear_trend=False,
        subtract_quadratic_trend=False,
        Omega_ref=120.0,
        Omega_dot_ref=0.0,
        IS_RESIDUAL=False,
    )
    model = TwoComponentPhaseModelWithDM(
        model_config=cfg,
        times=times_m,
        data=y_by_epoch,
        measurement_cov_diag=r_by_epoch,
        nu_ep_MHz=nu_by_epoch,
    )
    params = {
        "tau": 20.0,
        "lag": 2e-3,
        "delta_omgc_dot": -1e-10,
        "ratio": 8.0,
        "Qc": 1e-24,
        "Qs": 1e-24,
        "Qdm": 1e-8,
        "delta_phic_0": 0.0,
        "delta_phis_0": 0.0,
        "delta_omgc_0": 0.01,
        "delta_omgs_0": 0.0,
        "delta_dm_0": 0.0,
        "EFAC": 1.0,
        "EQUAD": 0.0,
        "jitter": 0.0,
    }
    ll = KalmanFilterStandard(model.prepare(params)).get_likelihood()
    assert np.isfinite(float(ll))


@pytest.mark.skipif(
    os.environ.get("TIMKF_TEST_PARFILE") is None
    or os.environ.get("TIMKF_TEST_TIMFILE") is None,
    reason="Set TIMKF_TEST_PARFILE and TIMKF_TEST_TIMFILE to run real-data loader smoke test",
)
def test_loader_real_file_optional_env():
    pytest.importorskip("libstempo")
    loader = PulsarDataLoader(gap_threshold_sec=1800.0)
    payload = loader.load(
        parfile=os.environ["TIMKF_TEST_PARFILE"],
        timfile=os.environ["TIMKF_TEST_TIMFILE"],
    )
    assert payload.times_epoch.size > 0
    assert len(payload.phase_pn_by_epoch) == payload.times_epoch.size
