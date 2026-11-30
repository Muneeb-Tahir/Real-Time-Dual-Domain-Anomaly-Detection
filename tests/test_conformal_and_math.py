"""
Automated mathematical, conformal, DSP, ISO 20816-3, VFD, and Grid-parameterization unit tests.
"""
import numpy as np
import torch

from vectoguard.conformal import SplitConformalClassifier, compute_drift_adjusted_alpha
from vectoguard.iso_diagnostics import evaluate_iso_20816_and_harmonics
from vectoguard.kinematics import estimate_shaft_freq_and_idle
from vectoguard.rl_denoiser import DifferentiableDb4DWT1D, StatefulGridDSPRingBuffer
from vectoguard.sensor_pipeline import HealthyBaselineScaler, extract_frequency_features, extract_time_features


def test_conformal_top1_always_in_prediction_set():
    rng = np.random.default_rng(42)
    n_cal, n_test, K = 300, 200, 4
    logits_cal = rng.normal(0, 2.0, (n_cal, K))
    probs_cal = np.exp(logits_cal) / np.exp(logits_cal).sum(axis=1, keepdims=True)
    y_cal = rng.integers(0, K, size=n_cal)

    clf = SplitConformalClassifier(score="lac", mondrian=True).calibrate(probs_cal, y_cal)
    logits_te = rng.normal(0, 2.0, (n_test, K))
    probs_te = np.exp(logits_te) / np.exp(logits_te).sum(axis=1, keepdims=True)
    sets = clf.predict_sets(probs_te, alpha=0.10, include_top1=True)
    top1 = probs_te.argmax(axis=1)
    assert np.all(sets[np.arange(n_test), top1]), "include_top1=True violated!"


def test_conformal_null_normal_p_value_monotonicity():
    cal_probs = np.vstack([
        np.tile([0.05, 0.90, 0.05], (100, 1)),
        np.tile([0.85, 0.05, 0.10], (100, 1)),
        np.tile([0.05, 0.05, 0.90], (100, 1)),
    ])
    y_cal = np.array([1] * 100 + [0] * 100 + [2] * 100)
    clf = SplitConformalClassifier(score="lac", mondrian=True).calibrate(cal_probs, y_cal)
    p_healthy = clf.p_values(np.array([[0.02, 0.95, 0.03]]))[0, 1]
    p_moderate = clf.p_values(np.array([[0.45, 0.50, 0.05]]))[0, 1]
    p_severe = clf.p_values(np.array([[0.95, 0.01, 0.04]]))[0, 1]
    assert p_healthy > p_moderate >= p_severe
    assert p_severe <= 0.02


def test_drift_adjusted_alpha_bounded():
    extreme_z = np.full(71, 50.0)
    alpha_eff, drift = compute_drift_adjusted_alpha(extreme_z, alpha_0=0.10, beta=0.35)
    assert drift > 10.0
    assert 0.05 <= alpha_eff <= 0.10


def test_differentiable_db4_dwt_perfect_reconstruction():
    dwt = DifferentiableDb4DWT1D(levels=3)
    torch.manual_seed(0)
    x = torch.randn(4, 2048, dtype=torch.float32)
    coeffs = dwt.dwt(x)
    x_rec = dwt.idwt(coeffs)
    max_err = float(torch.max(torch.abs(x - x_rec)).item())
    assert max_err < 1e-6, f"DWT reconstruction error {max_err} >= 1e-6"


def test_iso_20816_parseval_accuracy_and_strict_physical_units():
    fs = 25600.0
    t = np.arange(8192) / fs
    a_peak_g = 0.85
    f0 = 100.0
    sig = a_peak_g * np.sin(2.0 * np.pi * f0 * t)
    v_true_mms = (a_peak_g / np.sqrt(2.0)) * 9.80665 / (2.0 * np.pi * f0) * 1000.0

    # Pass extreme z_stem to verify it NEVER overwrites physical ISO v_rms_mms
    rep = evaluate_iso_20816_and_harmonics(
        sig, fs=fs, f_shaft=25.0, z_stem=np.full(26, 5.0),
        accel_unit_is_g=True, is_calibrated_accel=True,
    )
    rel_err = abs(rep.v_rms_mms - v_true_mms) / v_true_mms
    assert rel_err < 0.03, f"ISO Parseval error {rel_err:.4f} (got {rep.v_rms_mms}, expected {v_true_mms})"
    assert abs(rep.v_rms_mms - rep.raw_v_rms_mms) < 1e-6
    assert rep.ai_blended_v_rms_mms is not None


def test_healthy_baseline_scaler_normal_only_fit():
    rng = np.random.default_rng(42)
    X_norm = rng.normal(loc=0.0, scale=1.0, size=(100, 10))
    X_fault = rng.normal(loc=50.0, scale=5.0, size=(200, 10))
    X = np.vstack([X_norm, X_fault])
    y = np.array([1] * 100 + [0] * 200)
    domains = np.array(["D1"] * 300)

    sc = HealthyBaselineScaler().fit(X, y, domains, normal_label=1)
    assert np.all(np.abs(sc.global_median_) < 1.0), f"Global median contaminated by faults: {sc.global_median_}"


def test_vfd_35pct_active_and_grid_50_60hz_notch():
    fs = 25600.0
    t = np.arange(8192) / fs
    sig_vfd = (
        0.35 * np.sin(2 * np.pi * 10.5 * t)
        + 0.12 * np.sin(2 * np.pi * 21.0 * t)
        + 0.03 * np.random.default_rng(1).standard_normal(len(t))
    )
    f_est, is_idle, _ = estimate_shaft_freq_and_idle(
        sig_vfd, fs=fs, f_shaft_nominal=30.0, auto_track_rpm=True, vfd_mode=True
    )
    assert is_idle is False
    assert abs(f_est - 10.5) < 1.0

    for f_grid in (50.0, 60.0):
        buf = StatefulGridDSPRingBuffer(sample_rate=12000.0, buffer_seconds=0.5, f_grid_hz=f_grid)
        t_g = np.arange(6000) / 12000.0
        hum = 1.5 * np.sin(2 * np.pi * f_grid * t_g) + 0.8 * np.sin(2 * np.pi * (2 * f_grid) * t_g)
        buf.push_window(hum)
        out = buf.apply_stateful_notch_50_100(hum)
        atten_db = 20.0 * np.log10((np.std(hum) + 1e-12) / (np.std(out) + 1e-12))
        assert atten_db > 20.0, f"{f_grid} Hz attenuation too low: {atten_db:.1f} dB"


def test_time_and_frequency_feature_edge_cases():
    tf_zero = extract_time_features(np.zeros(2048))
    ff_zero = extract_frequency_features(np.zeros(2048), sample_rate=48000)
    assert all(np.isfinite(list(tf_zero.values())))
    assert all(np.isfinite(list(ff_zero.values())))
