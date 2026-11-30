"""
Automated safety, hallucination-blocking, and adversarial probe tests covering:
  - 17 Sensor probes (Tier-1 Universal & Tier-2 10-Class Dual GRU)
  - 4 Cloud probes (dead collector, NaN, Gaussian noise, extreme OOD)
  - Low-resonance 15-roller outer fault detection
  - Healthy 3:1 gearbox stage false-alarm prevention
  - Real CWRU IR_014 CRITICAL escalation & non-vacuous conformal set
"""
import numpy as np
import pandas as pd
import pytest
import scipy.io as sio

from vectoguard.engine import DataPacket, Domain


def _make_bearing_fault_signal(
    fs: float,
    n_samples: int,
    f_shaft: float,
    f_fault: float,
    f_res: float,
    amp_impact: float = 2.0,
    amp_shaft: float = 0.2,
    noise_std: float = 0.08,
    seed: int = 42,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(n_samples) / fs
    sig = amp_shaft * np.sin(2 * np.pi * f_shaft * t) + noise_std * rng.standard_normal(n_samples)
    if f_fault > 0 and amp_impact > 0:
        period = 1.0 / f_fault
        t_imp = 0.0
        while t_imp < t[-1]:
            mask = t >= t_imp
            dt = t[mask] - t_imp
            sig[mask] += amp_impact * np.exp(-dt / 0.0025) * np.sin(2 * np.pi * f_res * dt)
            t_imp += period
    return sig


def _send_sensor(engine, sig, mode: str, sid: str, fs: float = 48000.0, f_shaft: float = 29.5,
                 dataset: str = "CWRU", n_ticks: int = 12, extra_meta: dict | None = None):
    engine.reset_source(sid, delete_persisted=True)
    res = None
    for i in range(n_ticks):
        meta = {
            "sensor_mode": mode,
            "sample_rate": fs,
            "f_shaft": f_shaft,
            "dataset": dataset,
            "use_online_calibration": False,
            "persist_calibration": False,
        }
        if extra_meta:
            meta.update(extra_meta)
        res = engine.process_packet(DataPacket(
            timestamp=float(i), domain=Domain.SENSOR, source_id=sid, values=sig, metadata=meta,
        ))
    return res


@pytest.mark.parametrize("mode", ["universal_3class", "cwru_10class"])
def test_sensor_zero_and_dc_idle_gate(engine, mode):
    for name, sig in [("constant_zeros", np.zeros(2048)), ("constant_dc_5.0", np.full(2048, 5.0))]:
        res = _send_sensor(engine, sig, mode, f"t_{mode}_{name}", n_ticks=12)
        assert res.severity == "MACHINE_IDLE"
        assert res.predicted_class == "Normal"
        assert res.is_anomaly is False
        assert res.predicted_class in res.prediction_set


@pytest.mark.parametrize("mode", ["universal_3class", "cwru_10class"])
def test_sensor_invalid_data_rejected(engine, mode):
    nan_sig = np.zeros(2048)
    nan_sig[500] = np.nan
    inf_sig = np.zeros(2048)
    inf_sig[500] = np.inf
    short_sig = np.ones(100)
    for name, sig in [("nan", nan_sig), ("inf", inf_sig), ("short_100", short_sig)]:
        res = _send_sensor(engine, sig, mode, f"t_{mode}_{name}", n_ticks=1)
        assert res.severity == "SENSOR_FAULT_INVALID_DATA"
        assert res.predicted_class == "SENSOR_FAULT_INVALID_DATA"
        assert res.is_anomaly is False
        assert res.p_value == 1.0


@pytest.mark.parametrize("mode,expected_ood", [
    ("universal_3class", "OOD_ABSTAIN_INSPECT"),
    ("cwru_10class", "OOD_UNSUPPORTED_MACHINE_OR_SIGNAL"),
])
def test_sensor_pure_awgn_and_pure_sines_abstain(engine, mode, expected_ood):
    rng = np.random.default_rng(7)
    t = np.arange(2048) / 48000.0
    probes = {
        "awgn_0.1": 0.1 * rng.standard_normal(2048),
        "awgn_1.0": 1.0 * rng.standard_normal(2048),
        "sine_50hz": np.sin(2 * np.pi * 50.0 * t),
        "sine_30hz": np.sin(2 * np.pi * 30.0 * t),
        "sine_4000hz": np.sin(2 * np.pi * 4000.0 * t),
    }
    for name, sig in probes.items():
        res = _send_sensor(engine, sig, mode, f"t_{mode}_{name}", n_ticks=12)
        assert res.severity == expected_ood, f"{mode} {name}: got {res.severity}/{res.predicted_class}"
        assert res.is_anomaly is False
        assert res.predicted_class in res.prediction_set


def test_tier2_abstains_on_off_speed_and_gearbox(engine):
    rng = np.random.default_rng(11)
    t = np.arange(2048) / 48000.0
    slow_600 = 0.25 * np.sin(2 * np.pi * 10.0 * t) + 0.08 * np.sin(2 * np.pi * 20.0 * t) + 0.05 * rng.standard_normal(2048)
    fast_3600 = 0.25 * np.sin(2 * np.pi * 60.0 * t) + 0.08 * np.sin(2 * np.pi * 120.0 * t) + 0.05 * rng.standard_normal(2048)
    gearbox_3to1 = (
        0.2 * np.sin(2 * np.pi * 10.0 * t)
        + 0.45 * np.sin(2 * np.pi * 200.0 * t)
        + 0.15 * np.sin(2 * np.pi * 400.0 * t)
        + 0.05 * rng.standard_normal(2048)
    )
    for name, sig, f_sh in [("600rpm", slow_600, 10.0), ("3600rpm", fast_3600, 60.0), ("gearbox_3to1", gearbox_3to1, 10.0)]:
        res = _send_sensor(engine, sig, "cwru_10class", f"t_gru_{name}", fs=48000.0, f_shaft=f_sh, n_ticks=12)
        assert res.severity == "OOD_UNSUPPORTED_MACHINE_OR_SIGNAL"
        assert res.is_anomaly is False


def test_low_res_15roller_outer_fault_detected(engine):
    sig = _make_bearing_fault_signal(
        fs=25600.0, n_samples=4096, f_shaft=10.0, f_fault=63.4, f_res=1500.0, amp_impact=2.2, seed=99
    )
    res = _send_sensor(
        engine, sig, "universal_3class", "t_low_res_outer",
        fs=25600.0, f_shaft=10.0, dataset="CWRU", n_ticks=3,
        extra_meta={"bearing_preset": "SKF_22216_22320_15_roller"},
    )
    assert res.predicted_class == "Outer_Race"
    assert res.is_anomaly is True
    assert res.predicted_class in res.prediction_set


def test_healthy_gearbox_3to1_stage_no_false_alarm(engine):
    sid = "t_gearbox_stage"
    engine.reset_source(sid, delete_persisted=True)
    engine.register_stage(
        source_id=sid, stage_name="Gearbox_Out", f_shaft=10.0, gear_ratio=3.0, gear_mesh_hz=200.0
    )
    rng = np.random.default_rng(123)
    fs = 25600.0
    t = np.arange(4096) / fs
    healthy_preds = []
    for k in range(15):
        sig = (
            0.22 * np.sin(2 * np.pi * 10.0 * t + 0.1 * k)
            + 0.45 * np.sin(2 * np.pi * 200.0 * t)
            + 0.15 * np.sin(2 * np.pi * 400.0 * t)
            + 0.06 * rng.standard_normal(len(t))
        )
        res = engine.process_packet(DataPacket(
            timestamp=float(k), domain=Domain.SENSOR, source_id=sid, values=sig,
            metadata={
                "sensor_mode": "universal_3class",
                "stage_name": "Gearbox_Out",
                "dataset": "UNSEEN_GEARBOX_PLANT",
                "sample_rate": fs,
                "use_online_calibration": True,
                "persist_calibration": False,
            },
        ))
        if k >= 10:
            healthy_preds.append(res.predicted_class)
    assert healthy_preds == ["Normal"] * 5


def test_real_cwru_ir014_critical_and_non_vacuous(engine, project_root):
    mat = sio.loadmat(str(project_root / "CWRU_dataset" / "raw" / "IR014_1_175.mat"))
    de_key = next(k for k in mat.keys() if "DE_time" in k)
    sig = mat[de_key].ravel()[:2048].astype(np.float64)
    res = _send_sensor(engine, sig, "universal_3class", "t_cwru_ir014", fs=48000.0, f_shaft=29.53, dataset="CWRU", n_ticks=3)
    assert res.predicted_class == "Inner_Race"
    assert res.severity == "CRITICAL"
    assert res.is_anomaly is True
    assert res.p_value <= 0.01
    assert "Inner_Race" in res.prediction_set
    assert len(res.prediction_set) < 3


def test_cloud_adversarial_probes(engine):
    cb = engine.router.get_brain(Domain.CLOUD)
    cols = list(cb.feature_cols)
    rng = np.random.default_rng(42)

    r_zero = engine.process_packet(DataPacket(
        timestamp=1.0, domain=Domain.CLOUD, source_id="t_c_zero",
        values=pd.DataFrame([np.zeros(len(cols))], columns=cols),
    ))
    assert r_zero.severity == "COLLECTOR_FAULT_INVALID_DATA"
    assert r_zero.is_anomaly is False
    assert r_zero.predicted_class in r_zero.prediction_set

    r_nan = engine.process_packet(DataPacket(
        timestamp=2.0, domain=Domain.CLOUD, source_id="t_c_nan",
        values=pd.DataFrame([np.full(len(cols), np.nan)], columns=cols),
    ))
    assert r_nan.severity == "COLLECTOR_FAULT_INVALID_DATA"
    assert r_nan.is_anomaly is False
    assert r_nan.predicted_class in r_nan.prediction_set

    r_ood = engine.process_packet(DataPacket(
        timestamp=3.0, domain=Domain.CLOUD, source_id="t_c_ood",
        values=pd.DataFrame([rng.normal(0.0, 10.0, len(cols))], columns=cols),
    ))
    assert r_ood.severity == "OOD_TELEMETRY_ANOMALY"
    assert r_ood.is_anomaly is False
    assert r_ood.predicted_class in r_ood.prediction_set

    r_norm_noise = engine.process_packet(DataPacket(
        timestamp=4.0, domain=Domain.CLOUD, source_id="t_c_n1",
        values=pd.DataFrame([rng.normal(0.0, 1.0, len(cols))], columns=cols),
    ))
    assert r_norm_noise.predicted_class in r_norm_noise.prediction_set
    assert r_norm_noise.is_anomaly is False
