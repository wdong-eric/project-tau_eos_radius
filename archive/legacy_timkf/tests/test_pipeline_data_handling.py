import os
from pathlib import Path

import numpy as np
import pytest

from timkf.constants import SECONDS_PER_DAY, DEFAULT_SYSTEM_TAG
from timkf.kalman import KalmanFilterStandard
from timkf.models import TwoComponentPhaseModelWithDM
from timkf.pipeline.data_loader import PulsarDataLoader
from timkf.pipeline.toa_proproc.narrowband import (
    assign_epoch_ids_gap,
    build_narrowband_payload_from_toas,
    compute_epoch_times_inverse_variance,
    extract_narrowband_sorted_toa_arrays_from_psr,
)
from timkf.pipeline.toa_proproc.wideband import (
    build_wideband_payload_from_toas,
    load_wideband,
)
from timkf.pipeline.toa_proproc.toa_preprocessing import (
    DMXBin,
    _extract_required_flagvals,
    normalize_system_tag,
    parse_dmx_metadata_from_parfile,
)


WB_PARFILE = Path(
    "/Users/Eric.Dong/Downloads/NANOGrav15yr_PulsarTiming_v2.0.1/wideband/par/J0740+6620_PINT_20230131.wb.par"
)
WB_TIMFILE = Path(
    "/Users/Eric.Dong/Downloads/NANOGrav15yr_PulsarTiming_v2.0.1/wideband/tim/J0740+6620_PINT_20230131.wb.tim"
)


def _phase_dm_params(system_tags_unique: tuple[str, ...]) -> dict[str, float]:
    params = {
        "tau": 20.0,
        "lag": 2e-3,
        "delta_omgc_dot": -1e-10,
        "ratio": 1.0 / 9.0,
        "Q_xitot": 1e-24,
        "p_xic": 0.2,
        "Qdm": 1e-8,
        "delta_phic_0": 0.0,
        "delta_phis_0": 0.0,
        "delta_omgc_0": 0.01,
        "delta_dm_0": 0.0,
    }
    for system_tag in system_tags_unique:
        params[f"EFAC_{system_tag}"] = 1.0
        params[f"EQUAD_{system_tag}"] = 0.0
        params[f"DMEFAC_{system_tag}"] = 1.0
        params[f"DMEQUAD_{system_tag}"] = 0.0
    return params


def _sample_dmx_metadata():
    return (
        DMXBin(
            label="0001",
            dmx_value=0.12,
            dmx_sigma=0.01,
            dmxr1_mjd=58000.0,
            dmxr2_mjd=58001.0,
            center_time_sec=0.5 * SECONDS_PER_DAY,
            start_time_sec=0.0,
            end_time_sec=1.0 * SECONDS_PER_DAY,
        ),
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


def test_parse_dmx_metadata_from_parfile_normalizes_relative_times(tmp_path):
    parfile = tmp_path / "with_dmx.par"
    parfile.write_text(
        "\n".join(
            [
                "PSR J0000+0000",
                "DMX_0001 0.12 1 0.01",
                "DMXR1_0001 58000.0",
                "DMXR2_0001 58001.0",
                "DMX_0002 -0.03 1 0.02",
                "DMXR1_0002 58010.5",
                "DMXR2_0002 58012.0",
            ]
        )
    )

    dmx = parse_dmx_metadata_from_parfile(parfile, reference_mjd=57999.5)

    assert dmx is not None
    assert [entry.label for entry in dmx] == ["0001", "0002"]
    assert np.isclose(dmx[0].start_time_sec, 0.5 * SECONDS_PER_DAY)
    assert np.isclose(dmx[0].end_time_sec, 1.5 * SECONDS_PER_DAY)
    assert np.isclose(dmx[0].center_time_sec, 1.0 * SECONDS_PER_DAY)
    assert np.isclose(dmx[1].center_time_sec, 11.75 * SECONDS_PER_DAY)


def test_parse_dmx_metadata_from_parfile_requires_uncertainty(tmp_path):
    parfile = tmp_path / "missing_sigma.par"
    parfile.write_text(
        "\n".join(
            [
                "DMX_0001 0.12 1",
                "DMXR1_0001 58000.0",
                "DMXR2_0001 58001.0",
            ]
        )
    )

    with pytest.raises(ValueError, match="missing its uncertainty"):
        parse_dmx_metadata_from_parfile(parfile, reference_mjd=58000.0)


def test_parse_dmx_metadata_from_parfile_requires_complete_triplets(tmp_path):
    parfile = tmp_path / "missing_boundary.par"
    parfile.write_text(
        "\n".join(
            [
                "DMX_0001 0.12 1 0.01",
                "DMXR1_0001 58000.0",
            ]
        )
    )

    with pytest.raises(ValueError, match="incomplete"):
        parse_dmx_metadata_from_parfile(parfile, reference_mjd=58000.0)


def test_parse_dmx_metadata_from_parfile_returns_none_when_absent(tmp_path):
    parfile = tmp_path / "no_dmx.par"
    parfile.write_text("PSR J0000+0000\nF0 100.0\n")

    assert parse_dmx_metadata_from_parfile(parfile, reference_mjd=58000.0) is None


def test_build_payload_ragged_and_phase_selection_with_explicit_system_tags():
    times = np.array([100.0, 0.0, 5.0, 101.0, 500.0], dtype=np.float64)
    phase_pn = np.array([1.0, 0.0, 0.2, 1.2, 2.5], dtype=np.float64)
    phase_res = np.array([0.8, -0.1, 0.1, 1.0, 2.2], dtype=np.float64)
    var = np.array([4.0, 1.0, 1.0, 4.0, 2.0], dtype=np.float64)
    freq = np.array([1400.0, 800.0, 900.0, 1600.0, 700.0], dtype=np.float64)
    dmx_metadata = _sample_dmx_metadata()

    payload = build_narrowband_payload_from_toas(
        times_toa_sec=times,
        phase_pn_rad=phase_pn,
        phase_tempo_resid_rad=phase_res,
        var_phase_rad2=var,
        freq_mhz=freq,
        system_tag_toa=np.array(["A", "A", "A", "B", "B"], dtype=object),
        omgc0_par=120.0,
        omgc_dot_par=-1e-10,
        gap_threshold_sec=30.0,
        dmx_metadata=dmx_metadata,
    )

    assert np.all(np.diff(payload.times_toa) >= 0.0)
    assert payload.times_epoch.shape == (3,)
    assert [arr.size for arr in payload.phase_pn_by_epoch] == [2, 2, 1]
    assert [arr.size for arr in payload.nu_by_epoch] == [2, 2, 1]
    assert payload.system_tag.tolist() == ["A", "A", "A", "B", "B"]
    assert payload.system_tags_unique == ("A", "B")
    assert payload.data_mode == "nb"
    assert payload.dmx_metadata == dmx_metadata

    inputs_pn = payload.to_model_inputs("pulse_number")
    inputs_rs = payload.to_model_inputs("tempo_residual")
    t_pn = inputs_pn["times"]
    y_pn = inputs_pn["data"]
    r_pn = inputs_pn["meas_cov_diag"]
    nu_pn = inputs_pn["nu_ep_MHz"]
    t_rs = inputs_rs["times"]
    y_rs = inputs_rs["data"]
    r_rs = inputs_rs["meas_cov_diag"]
    nu_rs = inputs_rs["nu_ep_MHz"]
    assert t_pn.shape == (3,)
    assert len(y_pn) == len(r_pn) == len(nu_pn) == 3
    assert len(y_rs) == len(r_rs) == len(nu_rs) == 3
    assert not np.allclose(np.concatenate(y_pn), np.concatenate(y_rs))


def test_build_payload_requires_explicit_system_tags():
    with pytest.raises(ValueError, match="System tags must be provided explicitly"):
        build_narrowband_payload_from_toas(
            times_toa_sec=np.array([100.0, 0.0, 5.0], dtype=np.float64),
            phase_pn_rad=np.array([1.0, 0.0, 0.2], dtype=np.float64),
            phase_tempo_resid_rad=np.array([0.8, -0.1, 0.1], dtype=np.float64),
            var_phase_rad2=np.array([4.0, 1.0, 1.0], dtype=np.float64),
            freq_mhz=np.array([1400.0, 800.0, 900.0], dtype=np.float64),
            omgc0_par=120.0,
            omgc_dot_par=-1e-10,
            gap_threshold_sec=30.0,
        )


def test_build_narrowband_payload_can_force_global_system_tag():
    payload = build_narrowband_payload_from_toas(
        times_toa_sec=np.array([0.0, 5.0, 100.0], dtype=np.float64),
        phase_pn_rad=np.array([0.0, 0.2, 1.0], dtype=np.float64),
        phase_tempo_resid_rad=np.array([0.1, 0.3, 1.2], dtype=np.float64),
        var_phase_rad2=np.array([1.0, 1.0, 2.0], dtype=np.float64),
        freq_mhz=np.array([1400.0, 800.0, 700.0], dtype=np.float64),
        omgc0_par=120.0,
        omgc_dot_par=0.0,
        system_tag_toa=np.array(["A", "B", "A"], dtype=object),
        gap_threshold_sec=30.0,
        force_global_system_tag=True,
    )

    assert payload.system_tag.tolist() == [DEFAULT_SYSTEM_TAG] * 3
    assert payload.system_tags_unique == (DEFAULT_SYSTEM_TAG,)
    assert all(
        np.all(epoch_tags == DEFAULT_SYSTEM_TAG) for epoch_tags in payload.system_tag_by_epoch
    )


def test_build_epoch_payload_rejects_wideband_inputs():
    with pytest.raises(ValueError, match="build_wideband_payload_from_toas"):
        build_narrowband_payload_from_toas(
            times_toa_sec=np.array([0.0, 1.0], dtype=np.float64),
            phase_pn_rad=np.array([0.0, 0.1], dtype=np.float64),
            phase_tempo_resid_rad=np.array([1.0, 2.0], dtype=np.float64),
            var_phase_rad2=np.array([10.0, 20.0], dtype=np.float64),
            freq_mhz=np.array([1400.0, 800.0], dtype=np.float64),
            omgc0_par=120.0,
            omgc_dot_par=0.0,
            data_mode="wb",
        )


def test_extract_narrowband_sorted_toa_arrays_from_psr_fake_object():
    class _Param:
        def __init__(self, val):
            self.val = val

    class _FakePsr:
        def __init__(self):
            self._pets = np.array([2.0, 1.0, 1.01], dtype=np.float64)
            self.pulse_number = np.array([102, 100, 101], dtype=np.float64)
            self.toaerrs = np.array([1.0, 1.0, 1.0], dtype=np.float64)
            self.freqs = np.array([1400.0, 700.0, 900.0], dtype=np.float64)
            self._time_res = np.array([0.02, 0.03, 0.01], dtype=np.float64)
            self._flag_sys = np.array(["A", "A", "B"], dtype=object)
            self._params = {
                "F0": _Param(10.0),
                "F1": _Param(0.0),
                "PEPOCH": _Param(0.0),
            }

        def pets(self):
            return self._pets

        def residuals(self, removemean=False):
            assert removemean is False
            return self._time_res

        def flagvals(self, key):
            if key == "sys":
                return self._flag_sys
            return None

        def __getitem__(self, key):
            return self._params[key]

    arrays = extract_narrowband_sorted_toa_arrays_from_psr(
        _FakePsr(), system_tag_flags=("sys",)
    )
    assert arrays["times_toa_sec"].shape == (3,)
    assert np.all(np.diff(arrays["times_toa_sec"]) >= 0.0)
    assert arrays["phase_pn_rad"].shape == (3,)
    assert arrays["phase_tempo_resid_rad"].shape == (3,)
    expected_time_res_s = np.array([0.03, 0.01, 0.02], dtype=np.float64)
    np.testing.assert_allclose(
        arrays["phase_tempo_resid_rad"],
        -2.0 * np.pi * 10.0 * expected_time_res_s,
    )
    assert arrays["phase_tempo_resid_rad"][0] != 0.0
    assert arrays["var_phase_rad2"].shape == (3,)
    assert arrays["freq_mhz"].shape == (3,)
    assert arrays["raw_system_tag_toa"].tolist() == ["A", "B", "A"]
    assert arrays["system_tag_toa"].tolist() == ["A", "B", "A"]


def test_extract_narrowband_sorted_toa_arrays_skips_missing_preferred_flag():
    class _Param:
        def __init__(self, val):
            self.val = val

    class _FakePsr:
        def __init__(self):
            self._pets = np.array([2.0, 1.0, 1.01], dtype=np.float64)
            self.pulse_number = np.array([102, 100, 101], dtype=np.float64)
            self.toaerrs = np.array([1.0, 1.0, 1.0], dtype=np.float64)
            self.freqs = np.array([1400.0, 700.0, 900.0], dtype=np.float64)
            self._time_res = np.array([0.02, 0.00, 0.01], dtype=np.float64)
            self._flag_f = np.array(["A", "A", "B"], dtype=object)
            self._params = {
                "F0": _Param(10.0),
                "F1": _Param(0.0),
                "PEPOCH": _Param(0.0),
            }

        def pets(self):
            return self._pets

        def residuals(self, removemean=False):
            assert removemean is False
            return self._time_res

        def flagvals(self, key):
            if key == "group":
                raise KeyError(key)
            if key == "f":
                return self._flag_f
            return None

        def __getitem__(self, key):
            return self._params[key]

    arrays = extract_narrowband_sorted_toa_arrays_from_psr(
        _FakePsr(), system_tag_flags=("group", "f")
    )
    assert arrays["raw_system_tag_toa"].tolist() == ["A", "B", "A"]
    assert arrays["system_tag_toa"].tolist() == ["A", "B", "A"]


def test_extract_narrowband_sorted_toa_arrays_requires_system_tags():
    class _Param:
        def __init__(self, val):
            self.val = val

    class _FakePsr:
        def __init__(self):
            self._pets = np.array([2.0, 1.0, 1.01], dtype=np.float64)
            self.pulse_number = np.array([102, 100, 101], dtype=np.float64)
            self.toaerrs = np.array([1.0, 1.0, 1.0], dtype=np.float64)
            self.freqs = np.array([1400.0, 700.0, 900.0], dtype=np.float64)
            self._time_res = np.array([0.02, 0.00, 0.01], dtype=np.float64)
            self._params = {
                "F0": _Param(10.0),
                "F1": _Param(0.0),
                "PEPOCH": _Param(0.0),
            }

        def pets(self):
            return self._pets

        def residuals(self, removemean=False):
            assert removemean is False
            return self._time_res

        def flagvals(self, key):
            del key
            return None

        def __getitem__(self, key):
            return self._params[key]

    with pytest.raises(ValueError, match="System-tag metadata is required"):
        extract_narrowband_sorted_toa_arrays_from_psr(_FakePsr(), system_tag_flags=("sys",))


def test_extract_required_flagvals_reports_unreadable_required_flag():
    class _FakePsr:
        def flagvals(self, key):
            raise KeyError(key)

    with pytest.raises(ValueError, match="could not be read"):
        _extract_required_flagvals(
            _FakePsr(), flag_name="pp_dm", isort=np.array([0, 1], dtype=np.int32)
        )


def test_extract_required_flagvals_requires_numeric_values():
    class _FakePsr:
        def flagvals(self, key):
            assert key == "pp_dm"
            return np.array(["1.0", "bad"], dtype=object)

    with pytest.raises(ValueError, match="requires numeric TOA flag 'pp_dm'"):
        _extract_required_flagvals(
            _FakePsr(), flag_name="pp_dm", isort=np.array([0, 1], dtype=np.int32)
        )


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
        freq.append(
            np.sort(
                rng.choice(
                    np.array([700.0, 900.0, 1400.0, 2200.0]), size=m, replace=False
                )
            )
        )

    payload = build_narrowband_payload_from_toas(
        times_toa_sec=np.concatenate(times),
        phase_pn_rad=np.concatenate(phase_pn),
        phase_tempo_resid_rad=np.concatenate(phase_res),
        var_phase_rad2=np.concatenate(var),
        freq_mhz=np.concatenate(freq),
        system_tag_toa=np.full(np.concatenate(times).shape, DEFAULT_SYSTEM_TAG, dtype=object),
        omgc0_par=120.0,
        omgc_dot_par=-1e-10,
        gap_threshold_sec=30.0,
    )
    model = TwoComponentPhaseModelWithDM(
        **payload.to_model_inputs("pulse_number"),
        omega_ref=payload.omgc0_par,
        data_mode=payload.data_mode,
        dm_process="rw",
        numeric_impl="numpy",
    )
    params = {
        "tau": 20.0,
        "lag": 2e-3,
        "delta_omgc_dot": -1e-10,
        "ratio": 1.0 / 9.0,
        "Q_xitot": 1e-24,
        "p_xic": 0.2,
        "Qdm": 1e-8,
        "delta_phic_0": 0.0,
        "delta_phis_0": 0.0,
        "delta_omgc_0": 0.01,
        "delta_dm_0": 0.0,
    }
    for system_tag in payload.system_tags_unique:
        params[f"EFAC_{system_tag}"] = 1.0
        params[f"EQUAD_{system_tag}"] = 0.0
        params[f"jitter_{system_tag}"] = 0.0
    ll = KalmanFilterStandard(model.prepare(params)).get_likelihood()
    assert np.isfinite(float(ll))
    assert model.data_mode == "nb"


def test_payload_to_model_inputs_builds_narrowband_model():
    payload = build_narrowband_payload_from_toas(
        times_toa_sec=np.array([0.0, 1.0, 120.0], dtype=np.float64),
        phase_pn_rad=np.array([0.0, 0.1, 0.2], dtype=np.float64),
        phase_tempo_resid_rad=np.array([1.0, 2.0, 3.0], dtype=np.float64),
        var_phase_rad2=np.array([10.0, 20.0, 30.0], dtype=np.float64),
        freq_mhz=np.array([1400.0, 800.0, 700.0], dtype=np.float64),
        system_tag_toa=np.array([DEFAULT_SYSTEM_TAG] * 3, dtype=object),
        omgc0_par=120.0,
        omgc_dot_par=0.0,
        gap_threshold_sec=30.0,
    )

    model = TwoComponentPhaseModelWithDM(
        **payload.to_model_inputs("tempo_residual"),
        omega_ref=payload.omgc0_par,
        data_mode=payload.data_mode,
        dm_process="rw",
        numeric_impl="numpy",
    )

    assert model.data_mode == "nb"
    assert model.n_obs == payload.times_epoch.size


def test_build_wideband_payload_keeps_toa_alignment_and_has_no_epoch_fields():
    dmx_metadata = _sample_dmx_metadata()
    payload = build_wideband_payload_from_toas(
        times_toa_sec=np.array([120.0, 0.0, 1.0], dtype=np.float64),
        phase_tempo_resid_rad=np.array([3.0, 1.0, 2.0], dtype=np.float64),
        var_phase_rad2=np.array([30.0, 10.0, 20.0], dtype=np.float64),
        dm_residual=np.array([0.03, 0.01, 0.02], dtype=np.float64),
        var_dm=np.array([0.7, 0.5, 0.6], dtype=np.float64),
        freq_mhz=np.array([700.0, 1400.0, 800.0], dtype=np.float64),
        raw_system_tag_toa=np.array(
            ["Rcvr1_2_GUPPI", "Rcvr1_2_GUPPI", "Rcvr_800_GUPPI"], dtype=object
        ),
        system_tag_toa=np.array(
            ["rcvr1_2_guppi", "rcvr1_2_guppi", "rcvr_800_guppi"], dtype=object
        ),
        omgc0_par=120.0,
        omgc_dot_par=0.0,
        dmx_metadata=dmx_metadata,
    )

    assert payload.data_mode == "wb"
    assert not hasattr(payload, "times_epoch")
    assert np.allclose(payload.times_toa, np.array([0.0, 1.0, 120.0]))
    assert np.allclose(payload.phase_tempo_resid, np.array([1.0, 2.0, 3.0]))
    assert np.allclose(payload.var_phase, np.array([10.0, 20.0, 30.0]))
    assert np.allclose(payload.dm_residual, np.array([0.01, 0.02, 0.03]))
    assert np.allclose(payload.var_dm, np.array([0.5, 0.6, 0.7]))
    assert np.allclose(payload.freq_mhz, np.array([1400.0, 800.0, 700.0]))
    assert payload.system_tag.tolist() == [
        "rcvr1_2_guppi",
        "rcvr_800_guppi",
        "rcvr1_2_guppi",
    ]
    assert payload.system_tags_unique == ("rcvr1_2_guppi", "rcvr_800_guppi")
    assert payload.dmx_metadata == dmx_metadata


def test_build_wideband_payload_can_force_global_system_tag():
    payload = build_wideband_payload_from_toas(
        times_toa_sec=np.array([120.0, 0.0, 1.0], dtype=np.float64),
        phase_tempo_resid_rad=np.array([3.0, 1.0, 2.0], dtype=np.float64),
        var_phase_rad2=np.array([30.0, 10.0, 20.0], dtype=np.float64),
        dm_residual=np.array([0.03, 0.01, 0.02], dtype=np.float64),
        var_dm=np.array([0.7, 0.5, 0.6], dtype=np.float64),
        freq_mhz=np.array([700.0, 1400.0, 800.0], dtype=np.float64),
        system_tag_toa=np.array(["rcvr1_2_guppi", "rcvr_800_guppi", "legacy"], dtype=object),
        omgc0_par=120.0,
        omgc_dot_par=0.0,
        force_global_system_tag=True,
    )

    assert payload.system_tag.tolist() == [DEFAULT_SYSTEM_TAG] * 3
    assert payload.system_tags_unique == (DEFAULT_SYSTEM_TAG,)


def test_loader_dispatches_to_typed_entrypoints(monkeypatch):
    loader = PulsarDataLoader()
    narrowband_token = object()
    wideband_token = object()

    monkeypatch.setattr(
        loader,
        "load_narrowband",
        lambda parfile, timfile, dmx_parfile=None: (
            narrowband_token
            if dmx_parfile == "dmx.par"
            else None
        ),
    )
    monkeypatch.setattr(
        loader,
        "load_wideband",
        lambda parfile, timfile, dmx_parfile=None: (
            wideband_token
            if dmx_parfile == "dmx.par"
            else None
        ),
    )

    assert loader.load("a.par", "a.tim", data_mode="nb", dmx_parfile="dmx.par") is narrowband_token
    assert loader.load("a.par", "a.tim", data_mode="wb", dmx_parfile="dmx.par") is wideband_token


def test_wideband_payload_builds_per_system_phase_and_dm_noise_rows():
    payload = build_wideband_payload_from_toas(
        times_toa_sec=np.array([0.0, 120.0], dtype=np.float64),
        phase_tempo_resid_rad=np.array([1.0, 2.0], dtype=np.float64),
        var_phase_rad2=np.array([10.0, 20.0], dtype=np.float64),
        dm_residual=np.array([0.01, 0.02], dtype=np.float64),
        var_dm=np.array([0.5, 0.6], dtype=np.float64),
        freq_mhz=np.array([1400.0, 800.0], dtype=np.float64),
        system_tag_toa=np.array(["rcvr1_2_guppi", "rcvr_800_guppi"], dtype=object),
        omgc0_par=120.0,
        omgc_dot_par=0.0,
    )

    model = TwoComponentPhaseModelWithDM(
        **payload.to_model_inputs(),
        omega_ref=payload.omgc0_par,
        data_mode=payload.data_mode,
        dm_process="rw",
        numeric_impl="numpy",
    )
    params = {
        "tau": 20.0,
        "lag": 2e-3,
        "delta_omgc_dot": -1e-10,
        "ratio": 1.0 / 9.0,
        "Q_xitot": 1e-24,
        "p_xic": 0.2,
        "Qdm": 1e-8,
        "delta_phic_0": 0.0,
        "delta_phis_0": 0.0,
        "delta_omgc_0": 0.01,
        "delta_dm_0": 0.0,
        "EFAC_rcvr1_2_guppi": 2.0,
        "EQUAD_rcvr1_2_guppi": 0.1,
        "DMEFAC_rcvr1_2_guppi": 3.0,
        "DMEQUAD_rcvr1_2_guppi": 0.2,
        "EFAC_rcvr_800_guppi": 4.0,
        "EQUAD_rcvr_800_guppi": 0.3,
        "DMEFAC_rcvr_800_guppi": 5.0,
        "DMEQUAD_rcvr_800_guppi": 0.4,
    }
    prepared = model.prepare(params)
    diag0 = np.diagonal(np.asarray(prepared.R[0]), axis1=0, axis2=1)
    diag1 = np.diagonal(np.asarray(prepared.R[1]), axis1=0, axis2=1)
    assert np.allclose(
        diag0,
        np.array(
            [
                (10.0 + 0.1**2) * 2.0**2,
                (0.5 + 0.2**2) * 3.0**2,
            ],
            dtype=np.float64,
        ),
    )
    assert np.allclose(
        diag1,
        np.array(
            [
                (20.0 + 0.3**2) * 4.0**2,
                (0.6 + 0.4**2) * 5.0**2,
            ],
            dtype=np.float64,
        ),
    )


def test_normalize_system_tag_preserves_case_and_punctuation():
    assert normalize_system_tag("Rcvr1_2.GUPPI") == "Rcvr1_2.GUPPI"
    assert normalize_system_tag("  ") == "GLOBAL"
    assert normalize_system_tag("  Rcvr1_2.GUPPI  ") == "Rcvr1_2.GUPPI"


def test_load_wideband_uses_provided_parfile_path(monkeypatch, tmp_path):
    seen = {}

    def _fake_load_tempopulsar(*, parfile, timfile, **kwargs):
        seen["parfile"] = parfile
        seen["timfile"] = timfile
        seen["kwargs"] = kwargs

        class _Param:
            def __init__(self, val):
                self.val = val

        class _FakePsr:
            def __init__(self):
                self._pets = np.array([1.0, 2.0], dtype=np.float64)
                self.pulse_number = np.array([10.0, 11.0], dtype=np.float64)
                self.toaerrs = np.array([1.0, 1.0], dtype=np.float64)
                self.freqs = np.array([1400.0, 800.0], dtype=np.float64)
                self._time_res = np.array([0.0, 0.1], dtype=np.float64)
                self._flag_sys = np.array(["A", "A"], dtype=object)
                self._flag_dm = np.array([1.0, 1.5], dtype=np.float64)
                self._flag_dme = np.array([0.1, 0.2], dtype=np.float64)
                self._params = {"DM": _Param(1.0), "F0": _Param(10.0), "F1": _Param(0.0), "PEPOCH": _Param(0.0)}

            def pets(self):
                return self._pets

            def residuals(self, removemean=False):
                assert removemean is False
                return self._time_res

            def flagvals(self, key):
                if key == "group":
                    return self._flag_sys
                if key == "pp_dm":
                    return self._flag_dm
                if key == "pp_dme":
                    return self._flag_dme
                return None

            def __getitem__(self, key):
                return self._params[key]

        return _FakePsr()

    monkeypatch.setattr(
        "timkf.pipeline.toa_proproc.wideband.load_tempopulsar",
        _fake_load_tempopulsar,
    )
    monkeypatch.setattr(
        "timkf.pipeline.toa_proproc.wideband.parse_dmx_metadata_from_parfile",
        lambda parfile, *, reference_mjd: (
            seen.setdefault("dmx_parfile", parfile),
            None,
        )[1],
    )

    parfile = tmp_path / "user_supplied.par"
    parfile.write_text("PSR J0000+0000\n")
    payload = load_wideband(parfile=str(parfile), timfile="/tmp/user_supplied.tim")

    assert seen["parfile"] == str(parfile)
    assert seen["dmx_parfile"] == str(parfile)
    assert seen["timfile"] == "/tmp/user_supplied.tim"
    assert payload.system_tags_unique == ("A",)
    assert payload.dmx_metadata is None


def test_load_wideband_uses_dmx_parfile_only_for_dmx_metadata(monkeypatch, tmp_path):
    seen = {}

    def _fake_load_tempopulsar(*, parfile, timfile, **kwargs):
        seen["parfile"] = parfile
        seen["timfile"] = timfile

        class _Param:
            def __init__(self, val):
                self.val = val

        class _FakePsr:
            def __init__(self):
                self._pets = np.array([1.0, 2.0], dtype=np.float64)
                self.pulse_number = np.array([10.0, 11.0], dtype=np.float64)
                self.toaerrs = np.array([1.0, 1.0], dtype=np.float64)
                self.freqs = np.array([1400.0, 800.0], dtype=np.float64)
                self._time_res = np.array([0.0, 0.1], dtype=np.float64)
                self._flag_sys = np.array(["A", "A"], dtype=object)
                self._flag_dm = np.array([1.0, 1.5], dtype=np.float64)
                self._flag_dme = np.array([0.1, 0.2], dtype=np.float64)
                self._params = {"DM": _Param(1.0), "F0": _Param(10.0), "F1": _Param(0.0), "PEPOCH": _Param(0.0)}

            def pets(self):
                return self._pets

            def residuals(self, removemean=False):
                assert removemean is False
                return self._time_res

            def flagvals(self, key):
                if key == "group":
                    return self._flag_sys
                if key == "pp_dm":
                    return self._flag_dm
                if key == "pp_dme":
                    return self._flag_dme
                return None

            def __getitem__(self, key):
                return self._params[key]

        return _FakePsr()

    monkeypatch.setattr(
        "timkf.pipeline.toa_proproc.wideband.load_tempopulsar",
        _fake_load_tempopulsar,
    )
    monkeypatch.setattr(
        "timkf.pipeline.toa_proproc.wideband.parse_dmx_metadata_from_parfile",
        lambda parfile, *, reference_mjd: (
            seen.setdefault("dmx_parfile", parfile),
            _sample_dmx_metadata(),
        )[1],
    )

    parfile = tmp_path / "model.par"
    dmx_parfile = tmp_path / "dmx_only.par"
    parfile.write_text("PSR J0000+0000\n")
    dmx_parfile.write_text("PSR J0000+0000\n")

    payload = load_wideband(
        parfile=str(parfile),
        timfile="/tmp/user_supplied.tim",
        dmx_parfile=str(dmx_parfile),
    )

    assert seen["parfile"] == str(parfile)
    assert seen["dmx_parfile"] == str(dmx_parfile)
    assert payload.dmx_metadata == _sample_dmx_metadata()


@pytest.mark.skipif(
    (not WB_PARFILE.exists())
    or (not WB_TIMFILE.exists())
    or (os.environ.get("TEMPO2") is None),
    reason="Wideband smoke test requires shipped J0740 files and TEMPO2",
)
def test_loader_real_wideband_file_optional_smoke():
    pytest.importorskip("libstempo")
    loader = PulsarDataLoader(gap_threshold_sec=1800.0)
    payload = loader.load_wideband(parfile=str(WB_PARFILE), timfile=str(WB_TIMFILE))
    assert payload.times_toa.size > 1
    assert not hasattr(payload, "times_epoch")
    assert payload.dmx_metadata is not None
    assert payload.dmx_metadata[0].start_time_sec <= payload.dmx_metadata[0].center_time_sec
    assert payload.dmx_metadata[0].center_time_sec <= payload.dmx_metadata[0].end_time_sec

    model = TwoComponentPhaseModelWithDM(
        **payload.to_model_inputs(),
        omega_ref=payload.omgc0_par,
        data_mode=payload.data_mode,
        dm_process="rw",
        numeric_impl="numpy",
    )
    ll = KalmanFilterStandard(
        model.prepare(_phase_dm_params(payload.system_tags_unique))
    ).get_likelihood()
    assert np.isfinite(float(ll))
