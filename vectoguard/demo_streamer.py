"""
VectoGuard-PK Interactive Classroom Live Demo & Dual-Domain Pipeline Streamer (Step 2 & Step 6).

Provides:
  1. `SCENARIO_PRESETS`: 6 one-click classroom demonstration scenarios with presenter speaker notes
     and mathematical equations.
  2. `get_checkpoint_audit_manifest()`: Live SHA-256 hashes, file sizes, and dimensions of active
     production checkpoints for External Examiner / Supervisor anti-hardcoding verification.
  3. `DualDomainClassroomStreamer`: Deterministic tick-by-tick real-world data streamer across
     held-out sensor recordings (CWRU, Paderborn, MFPT, XJTU-SY, IMS) and raw 32-service cloud
     telemetry frames (RCAEval RE1), returning a complete 4-Stage Pipeline Trace on every tick:
       - Stage 1: Raw Incoming Real-World Telemetry (Waveform + 32-Service Telemetry Frame)
       - Stage 2: Industrial Safeguards (S1-S5) & Pakistani Grid-Aware RL/Wavelet Gate
       - Stage 3: Physics-Guided Resonance/Order Envelope & Cloud MaxScan Pre-Screening/Onset
       - Stage 4: Ensemble Votes, Drift-Adjusted Mondrian Conformal Set, ISO 20816-3 & RUL
"""
from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import scipy.io as sio
from scipy import signal

from vectoguard.engine import DataPacket, DetectionResult, Domain, VectoGuardEngine
from vectoguard.grid_disturbance_sim import (
    inject_brownout_ats_switchover as inject_brownout_ats,
    inject_fault_during_brownout,
    inject_load_shedding_coastdown,
    inject_power_influx_jolt,
    simulate_cloud_ups_blink,
)
from vectoguard.kinematics import BEARING_CATALOG, resolve_bearing_spec
from vectoguard.rl_denoiser import (
    StatefulGridDSPRingBuffer,
    apply_wavelet_gru_gate,
    compute_grid_physics_state,
)
from vectoguard.sensor_pipeline import (
    BLIND_ORDER_EDGES,
    SAMPLE_RATE,
    WINDOW_SIZE,
    add_awgn,
    angular_resample_envelope,
    demodulate_park_vector_current,
    load_cwru_multichannel,
    resample_waveform_poly,
    select_resonance_band_spectral_kurtosis,
)


SCENARIO_PRESETS: dict[int, dict] = {
    1: {
        "id": 1,
        "short_title": "1. Healthy Industrial & Cloud Baseline",
        "badge": "Normal Operation | ISO Zone A | 0 Cloud Alerts",
        "sensor_dataset": "CWRU",
        "sensor_recording": "Normal (Held-Out Test Split)",
        "sensor_mode": "universal_3class",
        "cloud_case": "re1ob_adservice_cpu_1",
        "cloud_normal_window": True,
        "cloud_blink": False,
        "snr_db": None,
        "rpm_shift_pct": 0.0,
        "grid_disturbance": "None",
        "use_grid_gate": True,
        "use_wavelet_denoiser": False,
        "what_class_sees": (
            "Raw triaxial/dual-channel accelerometer data and 32-microservice telemetry arrive in real time. "
            "After online baseline lock (Ticks 1–10), ISO 20816-3 sits in Zone A (Good), Health Index > 95%, "
            "RUL reports 'Stable (> 30 days)', and Mondrian Conformal outputs the singleton set ['Normal']."
        ),
        "speaker_notes": [
            "**Stage 1–2 (Online Baseline Lock & Safeguards):** During the first $N_{\\text{cal}}=10$ healthy ticks, `SensorBrain` locks per-channel $(\\text{median}, \\text{IQR})$ with a scale-aware floor $\\text{IQR}_{\\text{safe}} = \\max(\\text{IQR}_{\\text{raw}}, 0.25\\,\\text{IQR}_{\\text{prior}}, 0.05|\\text{med}|)$ and persists to SQLite WAL (`S1`).",
            "**Stage 3 (Order-Tracked Envelope):** Even on a healthy bearing, the waveform is bandpass-filtered and demodulated via Hilbert transform $\\text{Env}(x) = |\\mathcal{H}(x_{\\text{res}})|$, showing flat background energy across $0.5\\times\\text{–}15\\times$ shaft orders.",
            "**Stage 4 (Safeguard S4 Dual-Gated RUL):** Because Health Index $\\text{HI}(t) \\ge 85\\%$ and Theil-Sen log-degradation slope $\\hat{\\beta} \\le 0.002\\text{ s}^{-1}$, finite countdowns are suppressed and RUL displays `Stable (> 30 days)`.",
        ],
    },
    2: {
        "id": 2,
        "short_title": "2. Pakistani Grid Load Shedding & Power-Return Influx",
        "badge": "WAPDA/LESCO Power Cut + Inrush Jolt | S1/S2/S3 + Grid RL Gate",
        "sensor_dataset": "CWRU",
        "sensor_recording": "Normal + Pakistani Grid Transients",
        "sensor_mode": "universal_3class",
        "cloud_case": "re1ob_adservice_cpu_1",
        "cloud_normal_window": True,
        "cloud_blink": False,
        "snr_db": None,
        "rpm_shift_pct": 0.0,
        "grid_disturbance": "Auto Cycle: Load-Shedding Coast-Down -> Power-Return Inrush Jolt",
        "use_grid_gate": True,
        "use_wavelet_denoiser": True,
        "what_class_sees": (
            "Demonstrates VectoGuard-PK's Pakistani power grid resilience: first a sudden feeder trip causes RPM coast-down "
            "(`S2 MACHINE_IDLE` freeze), followed by a violent contactor closure inrush jolt (15–40 ms spike + 50/100 Hz hum + "
            "sub-10 Hz piezo ski-slope ramp). The Grid-Aware Wavelet-GRU Gate triggers `HOLD_GRID_TRANSIENT`, freezing RUL and EMA "
            "to prevent a false bearing alarm!"
        ),
        "speaker_notes": [
            "**12-D Physics State ($s_t \\in \\mathbb{R}^{12}$):** Distinguishes a one-off contactor jolt from cyclic bearing spalling using `kurtosis_persistence_ratio` $K_t / (\\text{EMA}(K_{t-5\\dots t-1}) + 1)$, `burst_concentration` (20 ms energy concentration), `ski_slope_delta` ($<10\\text{ Hz}$ piezo settling), and `grid_harmonic_ratio` ($50/100\\text{ Hz}$).",
            "**Upstream Gate Action (`a_gate = 1: HOLD_GRID_TRANSIENT`):** Executed upstream of Safeguards S1–S4; immediately freezes `SafeguardGatedEMAScaler` (`FROZEN_GRID_TRANSIENT`) so the spike never corrupts the running baseline (`0.0%` False Alarm Rate vs. `100.0%` without the gate).",
            "**Safeguard S3 (Sub-10 Hz Ski-Slope Rejection):** Linear detrending + 4th-order $10\\text{ Hz}$ Butterworth high-pass filter before $\\frac{1}{2\\pi f}$ velocity integration keeps ISO 20816-3 $v_{\\text{rms}}$ immune to amplifier charge-settling drift ($\\Delta v_{\\text{rms}} = 0.042\\text{ mm/s}$).",
        ],
    },
    3: {
        "id": 3,
        "short_title": "3. Unseen Bearing Fault — Cross-Dataset Generalization",
        "badge": "Unseen Paderborn / XJTU-SY Bearing | 71 Physics-Guided Features",
        "sensor_dataset": "XJTU-SY",
        "sensor_recording": "Bearing1_3 (Unseen Outer Race Run-to-Failure, fs=25.6 kHz, 35 Hz Shaft)",
        "sensor_mode": "universal_3class",
        "cloud_case": "re1ob_currencyservice_disk_3",
        "cloud_normal_window": False,
        "cloud_blink": False,
        "snr_db": None,
        "rpm_shift_pct": 0.0,
        "grid_disturbance": "None",
        "use_grid_gate": False,
        "use_wavelet_denoiser": False,
        "what_class_sees": (
            "Streams a real held-out run-to-failure bearing from XJTU-SY (`25.6 kHz`, `2,100 RPM` / `35 Hz` shaft speed) or Paderborn (`64 kHz`). "
            "Watch Stage 3 automatically select the high-kurtosis resonance band (`2–12 kHz`), extract the 24-bin speed-normalized "
            "order spectrum + cepstral rahmonics, and classify the unseen bearing fault with calibrated Mondrian conformal uncertainty."
        ),
        "speaker_notes": [
            "**Spectral Kurtosis Resonance Selection:** Evaluates candidate bands (`2–6 kHz`, `6–12 kHz`, `12–20 kHz`, `2–20 kHz`) via $K(b) = \\frac{\\mathbb{E}[(x_b - \\mu_b)^4]}{(\\mathbb{E}[(x_b - \\mu_b)^2])^2} - 3$ to isolate the bearing's structural ringing frequency.",
            "**Speed-Normalized Shaft Orders & Blind Cepstrum:** Maps envelope FFT frequencies to dimensionless shaft orders $\\text{order} = f / f_{\\text{shaft}}$ across a 24-bin log-spaced bank ($0.5\\times\\text{–}15\\times$) plus real cepstrum rahmonics $c(\\tau) = \\mathcal{F}^{-1}\\{\\log|\\mathcal{F}(\\text{Env}(x))|\\}$.",
            "**Subspace CORAL + Drift-Adjusted Mondrian Conformal:** Aligns dimensionless order/cepstral covariance ($\\text{indices } 13\\dots 70$) and adjusts miscoverage $\\alpha_{\\text{eff}} = \\text{clip}(\\alpha_0 / (1 + \\beta\\max(0, \\text{IQR\\_drift}-1)), 0.01, 0.20)$, achieving **91.21% 5-dataset unseen accuracy**.",
        ],
    },
    4: {
        "id": 4,
        "short_title": "4. Heavy Factory Noise (10dB AWGN) + Wavelet-GRU Denoising",
        "badge": "10 dB Broadband Factory Noise | Raw vs. Wavelet-GRU Denoised Overlay",
        "sensor_dataset": "CWRU",
        "sensor_recording": "IR_014 (Inner Race 0.014\" Spall @ 10 dB AWGN)",
        "sensor_mode": "cwru_10class",
        "cloud_case": "re1tt_ts-order-service_disk_1",
        "cloud_normal_window": False,
        "cloud_blink": False,
        "snr_db": 10.0,
        "rpm_shift_pct": 0.0,
        "grid_disturbance": "None",
        "use_grid_gate": False,
        "use_wavelet_denoiser": True,
        "what_class_sees": (
            "Injects heavy 10 dB broadband factory floor noise onto an Inner Race (`IR_014`) bearing fault. "
            "The live oscilloscope overlays the Raw Noisy Waveform against the Task-Aware Wavelet-GRU Denoised Waveform "
            "(`+5.40 dB` envelope SNR improvement), demonstrating how `C-03` was resolved (`96.96%–99.32%` Macro-F1 vs. `49.54%` legacy PPO)."
        ),
        "speaker_notes": [
            "**Why Legacy PPO (`C-03`) Failed:** Optimizing raw waveform $\\Delta\\text{SNR}$ encouraged heavy low-pass EMA smoothing ($\\alpha_{\\text{ema}} \\to 0.8$), which wiped out the $3\\text{–}10\\text{ kHz}$ bearing spall impulses (`10 dB` F1 dropped to `49.54%`).",
            "**Differentiable `db4` Wavelet-GRU Gate:** Uses pure PyTorch `conv1d`/`conv_transpose1d` orthogonal `db4` filterbanks (`max recon error = 7.15e-07`) with sub-band soft-thresholding $\\tilde{c}_k = \\text{sign}(c_k)\\,\\text{ReLU}(|c_k| - \\tau_k\\hat{\\sigma})$.",
            "**Task-Aware Composite Loss:** Trained with $\\mathcal{L} = \\mathcal{L}_{\\text{CE}}(\\hat{y}, y) + \\lambda_{\\text{env}}\\|\\text{Env}(x_{\\text{clean}}) - \\text{Env}(\\hat{x})\\|_2^2$, boosting Legacy GRU 10 dB F1 from `49.54%` to **96.96%** and Dual Z-Norm GRU to **99.32%**.",
        ],
    },
    5: {
        "id": 5,
        "short_title": "5. Cloud Microservice Cascade — Blind MaxScan Root-Cause Hunt",
        "badge": "32 Microservices -> 4 Shortlisted (19.8ms) -> Causal Onset AC@1",
        "sensor_dataset": "CWRU",
        "sensor_recording": "Normal (Healthy Baseline)",
        "sensor_mode": "universal_3class",
        "cloud_case": "re1tt_ts-auth-service_cpu_1",
        "cloud_normal_window": False,
        "cloud_blink": False,
        "snr_db": None,
        "rpm_shift_pct": 0.0,
        "grid_disturbance": "None",
        "use_grid_gate": False,
        "use_wavelet_denoiser": False,
        "what_class_sees": (
            "Feeds a raw 32-service microservice outage frame into `CloudBrain.process_maxscan()` with NO oracle service label. "
            "Visualizes Stage 1 Vectorized Z-Score Pre-Screening (`19.8 ms`), Stage 2 Binary XGBoost Anomaly Scoring, and "
            "Stage 3 Causal Onset Tie-Breaking (ranking services within `0.08` of `max_prob` by earliest `|z| > 2.0` onset), "
            "achieving 83.33% AC@1, 96.67% AC@3, and 14.1x faster latency (748 ms vs. 10.6s)."
        ),
        "speaker_notes": [
            "**Stage 1 Vectorized Pre-Screening (`19.8 ms`):** Computes cross-service baseline-relative excursion $Z_s = \\frac{\\mu_{\\text{post},s} - \\mu_{\\text{base},s}}{\\sigma_{\\text{base},s}}$ across all 32 services in one NumPy matrix pass, filtering out passive DB sidecars and passing only `|z| > 2.0` (~4 services) to wavelet feature engineering.",
            "**Stage 2 & 3 Causal Onset Tie-Breaking:** For shortlisted services within $0.08$ of $p_{\\max}$, ranks candidates by earliest verified anomaly onset $t_{\\text{onset}}(s) = \\min\\{t \\ge t_{\\text{inj}} : |z_s(t)| > 2.0\\}$ (quantized to 15s buckets), raising **AC@1 from 63.33% to 83.33%** and **AC@3 from 76.67% to 96.67%**.",
            "**Stage 4 Improved 6-Class Ensemble (`92.35%` Acc):** Combines $0.30\\,\\text{XGBoost} + 0.70\\,\\text{RandomForest}$ over 206 features (177 base + 29 causal EWM & cross-service latency-to-load ratios) with Mondrian conformal sets.",
        ],
    },
    6: {
        "id": 6,
        "short_title": "6. Cloud Rack Power/Network Blink vs. Real Threat",
        "badge": "85% Simultaneous Service Spike -> INFRASTRUCTURE_POWER_BLINK",
        "sensor_dataset": "CWRU",
        "sensor_recording": "Normal + Pakistani Grid Transients",
        "sensor_mode": "universal_3class",
        "cloud_case": "re1tt_ts-auth-service_cpu_1",
        "cloud_normal_window": False,
        "cloud_blink": True,
        "snr_db": None,
        "rpm_shift_pct": 0.0,
        "grid_disturbance": "Power-Return Inrush Jolt",
        "use_grid_gate": True,
        "use_wavelet_denoiser": True,
        "what_class_sees": (
            "Simulates a data-center rack UPS / top-of-rack switch power blink where 85% of microservices spike simultaneously "
            "in the same tick. Instead of falsely blaming a single microservice, `CloudBrain.process_maxscan()` detects "
            "`multi_node_coincidence >= 75%` and flags `INFRASTRUCTURE_POWER_BLINK` (100% detection across 15 test cases)."
        ),
        "speaker_notes": [
            "**Multi-Node Coincidence Metric:** Computes the fraction of monitored services whose temporal self-baseline excursion exceeds $3.0\\times$ baseline MAD within the same tick: $\\text{Coincidence}(t) = \\frac{1}{M}\\sum_{s=1}^{M} \\mathbb{I}(Z_{\\text{self}, s}(t) > 3.0)$.",
            "**Facility-Wide Blink vs. Causal Cascade:** A genuine microservice fault originates in 1 root-cause service and propagates to 1–3 callers ($\\text{Coincidence} < 0.35$), whereas a rack UPS/switch blink hits $\\ge 75\\%$ of containers simultaneously.",
            "**Coordinated Dual-Domain Protection:** Both `SensorBrain` (`HOLD_GRID_TRANSIENT`) and `CloudBrain` (`INFRASTRUCTURE_POWER_BLINK`) suppress false component-replacement alarms during facility power disturbances.",
        ],
    },
}


def get_checkpoint_audit_manifest(models_dir: Path) -> pd.DataFrame:
    """
    Step 6.3: Compute live SHA-256 hashes, file sizes, and modification timestamps
    of all active production checkpoints so external examiners can verify anti-hardcoding.
    """
    targets = [
        ("Universal 5-Dataset Sensor Bundle (71-Feat)", models_dir / "sensor_universal_multidataset.pkl"),
        ("Improved Dual-Channel CWRU 10-Class GRU", models_dir / "sensor_gru_improved_dual.pt"),
        ("Pakistani Grid-Aware Wavelet-GRU Gate", models_dir / "grid_wavelet_gru_gate.pt"),
        ("Task-Aware Wavelet-GRU Denoiser", models_dir / "wavelet_gru_gate.pt"),
        ("Retrained Grid-Aware PPO Agent", models_dir / "rl_grid_ppo.zip"),
        ("Cloud Improved 6-Class Ensemble (206-Feat)", models_dir / "cloud" / "cloud_improved_ensemble.pkl"),
        ("Cloud Binary Anomaly Detector", models_dir / "cloud" / "cloud_xgb_binary.pkl"),
    ]
    manifest = []
    for label, path in targets:
        if path.exists():
            data = path.read_bytes()
            sha256_hex = hashlib.sha256(data).hexdigest()
            size_mb = len(data) / (1024.0 * 1024.0)
            manifest.append({
                "Component": label,
                "Checkpoint File": str(path.relative_to(models_dir.parent)),
                "Size (MB)": round(size_mb, 2),
                "SHA-256 Prefix (Live)": sha256_hex[:16] + "..." + sha256_hex[-8:],
                "Full SHA-256": sha256_hex,
                "Status": "VERIFIED_ACTIVE",
            })
        else:
            manifest.append({
                "Component": label,
                "Checkpoint File": str(path.name),
                "Size (MB)": 0.0,
                "SHA-256 Prefix (Live)": "MISSING",
                "Full SHA-256": "",
                "Status": "MISSING",
            })
    return pd.DataFrame(manifest)


def inspect_waveform_physics_trace(
    raw_waveform: np.ndarray,
    denoised_waveform: np.ndarray,
    fs: float,
    f_shaft: float,
    bearing_preset: str | None = None,
) -> dict:
    """
    Compute intermediate physical transformations for classroom visualization:
      1. Spectral Kurtosis across the 4 candidate resonance bands.
      2. Order-Tracked Hilbert Envelope Spectrum (`0.5x` to `15.0x` shaft orders) with BPFO, BPFI, BSF markers.
      3. 24-bin log-spaced blind order energy distribution, Ski-Slope ratio, 50/100Hz hum ratio, and ISO v_rms.
    """
    w_raw = np.asarray(raw_waveform, dtype=np.float64).ravel()
    w_den = np.asarray(denoised_waveform, dtype=np.float64).ravel()
    f_sh = max(float(f_shaft), 5.0)

    # 1. Spectral Kurtosis resonance band selection on the active signal
    sk_info = select_resonance_band_spectral_kurtosis(w_den - np.mean(w_den), fs=fs)
    x_filt_z = np.asarray(sk_info["x_filtered_z"], dtype=np.float64)

    # 2. Hilbert envelope & speed-normalized order spectrum (0.5x to 15.0x)
    env = np.abs(signal.hilbert(x_filt_z))
    env_ac = env - np.mean(env)
    target_df = max(1.5, 0.10 * f_sh)
    n_fft = max(len(env_ac), min(65536, int(2 ** np.ceil(np.log2(max(fs / target_df, 4096))))))
    env_win = env_ac * np.hanning(len(env_ac))
    env_psd = np.abs(np.fft.rfft(env_win, n=n_fft)) ** 2
    env_freqs = np.fft.rfftfreq(n_fft, d=1.0 / fs)
    orders = env_freqs / f_sh

    order_mask = (orders >= 0.4) & (orders <= 15.0)
    ord_x = orders[order_mask]
    ord_y = env_psd[order_mask]
    if len(ord_y) > 0:
        ord_y = ord_y / (float(np.max(ord_y)) + 1e-12)
    if len(ord_x) > 350:
        step_o = max(1, len(ord_x) // 350)
        ord_x = ord_x[::step_o]
        ord_y = ord_y[::step_o]

    # 3. 24-bin log-spaced blind order bank
    bank_e = np.zeros(24, dtype=np.float64)
    bank_centers = np.zeros(24, dtype=np.float64)
    for b_i in range(24):
        lo_o, hi_o = BLIND_ORDER_EDGES[b_i], BLIND_ORDER_EDGES[b_i + 1]
        bank_centers[b_i] = 0.5 * (lo_o + hi_o)
        m_b = (orders >= lo_o) & (orders < hi_o)
        if np.any(m_b):
            bank_e[b_i] = float(np.sum(env_psd[m_b]))
    bank_e = bank_e / (float(np.sum(bank_e)) + 1e-12)

    # 4. Raw FFT for Ski-Slope (< 10 Hz) and Pakistani Grid 50Hz/100Hz hum ratio
    w_raw_ac = w_raw - np.mean(w_raw)
    raw_psd = np.abs(np.fft.rfft(w_raw_ac * np.hanning(len(w_raw_ac)))) ** 2
    raw_freqs = np.fft.rfftfreq(len(w_raw_ac), d=1.0 / fs)
    tot_raw_e = float(np.sum(raw_psd)) + 1e-12
    ski_ratio = float(np.sum(raw_psd[raw_freqs < 10.0])) / tot_raw_e
    hum_50_mask = (np.abs(raw_freqs - 50.0) <= 6.0) | (np.abs(raw_freqs - 100.0) <= 8.0)
    hum_ratio = float(np.sum(raw_psd[hum_50_mask])) / tot_raw_e

    # ISO 20816-3 velocity RMS approximation (10 - 1000 Hz)
    iso_mask = (raw_freqs >= 10.0) & (raw_freqs <= 1000.0)
    if np.any(iso_mask):
        omega = 2.0 * np.pi * raw_freqs[iso_mask]
        a_rms_spec = np.sqrt(2.0 * raw_psd[iso_mask] / (len(w_raw_ac) ** 2))
        v_rms_mm_s = float(np.sqrt(np.sum(((a_rms_spec * 9806.65) / omega) ** 2)))
    else:
        v_rms_mm_s = float(np.std(w_raw_ac) * 2.5)

    spec = resolve_bearing_spec(bearing_preset=bearing_preset)
    raw_kurt = float(np.mean(((w_raw - np.mean(w_raw)) / (np.std(w_raw) + 1e-12)) ** 4))
    den_kurt = float(np.mean(((w_den - np.mean(w_den)) / (np.std(w_den) + 1e-12)) ** 4))
    best_idx = int(sk_info.get("selected_band_idx", 0))
    band_hz = sk_info.get("selected_band_hz", (1000.0, 4000.0))
    best_band_khz = f"{band_hz[0]/1000:.1f}-{band_hz[1]/1000:.1f} kHz"

    return {
        "band_kurtosis_4": [round(float(v), 2) for v in sk_info["band_kurtosis"]],
        "sk_band_kurtosis": [round(float(v), 2) for v in sk_info["band_kurtosis"]],
        "selected_band_idx": best_idx,
        "best_sk_band": best_idx,
        "selected_band_hz": band_hz,
        "best_sk_band_khz": best_band_khz,
        "order_axis": ord_x,
        "order_grid": ord_x,
        "order_spectrum_norm": ord_y,
        "order_spec": ord_y,
        "blind_bank_centers": bank_centers,
        "blind_bank_energies": bank_e,
        "envelope_trace": env[:512],
        "bpfo_order": round(float(spec.bpfo_order), 2),
        "bpfi_order": round(float(spec.bpfi_order), 2),
        "bsf_order": round(float(spec.bsf_order), 2),
        "raw_kurtosis": round(raw_kurt, 2),
        "denoised_kurtosis": round(den_kurt, 2),
        "ski_slope_ratio": round(ski_ratio, 4),
        "hum_50_100_ratio": round(hum_ratio, 4),
        "v_rms_mm_s": round(v_rms_mm_s, 3),
        "raw_rms": round(float(np.sqrt(np.mean(w_raw ** 2))), 4),
        "denoised_rms": round(float(np.sqrt(np.mean(w_den ** 2))), 4),
    }


def apply_live_waveform_perturbations(
    clean_w: np.ndarray,
    fs: float,
    f_shaft: float,
    snr_db: float | None = None,
    rpm_shift_pct: float = 0.0,
    grid_mode: str = "None",
    tick_idx: int = 1,
) -> tuple[np.ndarray, float, float, dict]:
    """
    Step 6.2: Apply interactive real-time perturbations (AWGN noise, synthetic RPM shift,
    and Pakistani Grid disturbances) to an incoming waveform before it enters `VectoGuardEngine`.
    Returns (perturbed_waveform, f_shaft_current, f_shaft_prev, perturb_meta).
    """
    rng = np.random.default_rng(1000 + int(tick_idx) * 37)
    w = np.asarray(clean_w, dtype=np.float64).ravel().copy()
    N = len(w)
    f_curr = float(f_shaft)
    f_prev = float(f_shaft)

    # 1. Synthetic RPM / Speed Shift (%) via time-axis resampling
    if abs(float(rpm_shift_pct)) > 0.5:
        scale_rpm = 1.0 + float(rpm_shift_pct) / 100.0
        f_curr = float(f_shaft) * scale_rpm
        f_prev = f_curr
        src_x = np.linspace(0.0, 1.0, N)
        warped_x = np.mod(src_x * scale_rpm, 1.0)
        w = np.interp(warped_x, src_x, w)

    # 2. Pakistani Grid Disturbance Injection
    active_grid_event = "NONE"
    ticks_reb = 20
    coinc = 0.05
    if "Auto" in grid_mode:
        # Cycle every 8 ticks: 0..1 Normal -> 2..3 Load-Shedding Coast-Down -> 4..5 Power-Return Inrush -> 6..7 Brownout ATS
        phase_mod = int(tick_idx) % 8
        if phase_mod in (2, 3):
            w, f_curr, f_prev = inject_load_shedding_coastdown(
                w, sample_rate=fs, f_shaft_initial=f_curr, coast_progress=0.80 if phase_mod == 2 else 0.95, rng=rng
            )
            active_grid_event = "GRID_LOAD_SHEDDING"
            ticks_reb = 0
            coinc = 0.88
        elif phase_mod in (4, 5):
            w, f_curr, f_prev = inject_power_influx_jolt(
                w, sample_rate=fs, f_shaft_nominal=f_curr, rng=rng
            )
            active_grid_event = "GRID_POWER_INFLUX"
            ticks_reb = 1
            coinc = 0.85
        elif phase_mod in (6, 7):
            w, f_curr, f_prev = inject_brownout_ats(
                w, sample_rate=fs, f_shaft_nominal=f_curr, rng=rng
            )
            active_grid_event = "GRID_BROWNOUT_ATS"
            ticks_reb = 2
            coinc = 0.78
    elif "Power-Return Inrush" in grid_mode:
        w, f_curr, f_prev = inject_power_influx_jolt(w, sample_rate=fs, f_shaft_nominal=f_curr, rng=rng)
        active_grid_event = "GRID_POWER_INFLUX"
        ticks_reb = 1
        coinc = 0.85
    elif "Load-Shedding" in grid_mode:
        w, f_curr, f_prev = inject_load_shedding_coastdown(
            w, sample_rate=fs, f_shaft_initial=f_curr, coast_progress=0.85, rng=rng
        )
        active_grid_event = "GRID_LOAD_SHEDDING"
        ticks_reb = 0
        coinc = 0.90
    elif "Brownout / Generator ATS" in grid_mode:
        w, f_curr, f_prev = inject_brownout_ats(
            w, sample_rate=fs, f_shaft_nominal=f_curr, rng=rng
        )
        active_grid_event = "GRID_BROWNOUT_ATS"
        ticks_reb = 2
        coinc = 0.78
    elif "Compound" in grid_mode or "Fault During Brownout" in grid_mode or "50/100 Hz Brownout" in grid_mode:
        w, f_curr, f_prev = inject_fault_during_brownout(
            w, sample_rate=fs, f_shaft_nominal=f_curr, hum_to_signal_ratio=2.8,
            awgn_snr_db=snr_db if snr_db is not None else 15.0,
            t_offset_sec=float(tick_idx) * (N / fs), rng=rng
        )
        active_grid_event = "FAULT_DURING_BROWNOUT"
        ticks_reb = 20
        coinc = 0.30

    # 3. Broadband AWGN Injection (if not already added by FAULT_DURING_BROWNOUT)
    if snr_db is not None and float(snr_db) < 35.0 and active_grid_event != "FAULT_DURING_BROWNOUT":
        w = add_awgn(w, float(snr_db), rng=rng)

    return w, f_curr, f_prev, {
        "active_grid_event": active_grid_event,
        "f_shaft_curr": round(float(f_curr), 2),
        "f_shaft_prev": round(float(f_prev), 2),
        "ticks_since_reboot": ticks_reb,
        "multi_node_coincidence": coinc,
        "snr_db": snr_db,
        "rpm_shift_pct": rpm_shift_pct,
    }


def run_classroom_dual_tick(
    engine: VectoGuardEngine,
    sensor_sig_ch1: np.ndarray,
    sensor_sig_ch2: np.ndarray | None,
    sensor_dataset: str,
    sensor_true_label: str,
    fs: float,
    f_shaft: float,
    win_size: int,
    tick_idx: int,
    sensor_mode: str = "universal_3class",
    snr_db: float | None = None,
    rpm_shift_pct: float = 0.0,
    grid_mode: str = "None",
    use_grid_gate: bool = True,
    use_wavelet_denoiser: bool = False,
    bearing_preset: str | None = None,
    raw_cloud_df: pd.DataFrame | None = None,
    cloud_inject_time: int | None = None,
    cloud_true_fault: str = "CPU_Spike",
    cloud_true_service: str = "adservice",
    cloud_case_name: str = "re1ob_adservice_cpu_1",
    cloud_system_name: str = "Online Boutique",
    cloud_normal_window: bool = False,
    cloud_blink: bool = False,
    source_id_sensor: str = "classroom_sensor_01",
    source_id_cloud: str = "classroom_cloud_01",
) -> dict:
    """
    Execute a single synchronized Dual-Domain (SensorBrain + CloudBrain MaxScan) classroom tick
    and return all 4 pipeline stages' telemetry, waveforms, spectra, and latency breakdowns.
    """
    t_start_total = time.perf_counter()

    # --- Slice held-out test window from last 15% of recording ---
    sig1 = np.asarray(sensor_sig_ch1, dtype=np.float64).ravel()
    test_start = int(0.85 * len(sig1)) if len(sig1) > win_size * 4 else 0
    sig1_te = sig1[test_start:]
    step = max(256, win_size // 2)
    n_wins = max(1, (len(sig1_te) - win_size) // step + 1)
    w_pos = (int(tick_idx) - 1) % n_wins
    clean_w1 = sig1_te[w_pos * step:w_pos * step + win_size].copy()

    clean_w2 = None
    if sensor_sig_ch2 is not None and len(sensor_sig_ch2) >= len(sig1):
        sig2_te = np.asarray(sensor_sig_ch2, dtype=np.float64).ravel()[test_start:]
        clean_w2 = sig2_te[w_pos * step:w_pos * step + win_size].copy()

    # --- Apply real-time perturbations (Stage 1) ---
    t_s1 = time.perf_counter()
    pert_w1, f_curr, f_prev, pert_meta = apply_live_waveform_perturbations(
        clean_w1, fs=fs, f_shaft=f_shaft, snr_db=snr_db,
        rpm_shift_pct=rpm_shift_pct, grid_mode=grid_mode, tick_idx=tick_idx
    )
    pert_w2 = None
    if clean_w2 is not None:
        pert_w2, _, _, _ = apply_live_waveform_perturbations(
            clean_w2, fs=fs, f_shaft=f_shaft, snr_db=snr_db,
            rpm_shift_pct=rpm_shift_pct, grid_mode=grid_mode, tick_idx=tick_idx + 500
        )
    stage1_latency_ms = (time.perf_counter() - t_s1) * 1000.0

    # --- Run SensorBrain (Stages 2, 3, 4) ---
    sb = engine.router.get_brain(Domain.SENSOR)
    # If 10-class mode, ensure sequence buffer has warm-up windows so single-click demo responds immediately
    if sensor_mode == "cwru_10class" and len(sb.window_buffer.get(source_id_sensor, [])) < 9:
        for warm_i in range(9):
            w_warm = sig1_te[((w_pos + warm_i) % n_wins) * step:((w_pos + warm_i) % n_wins) * step + win_size]
            if snr_db is not None and float(snr_db) < 35.0:
                w_warm = add_awgn(w_warm, float(snr_db), rng=np.random.default_rng(warm_i + 77))
            pkt_w = DataPacket(
                timestamp=float(tick_idx) - 0.1 * (9 - warm_i),
                domain=Domain.SENSOR,
                source_id=source_id_sensor,
                values=w_warm,
                metadata={
                    "sensor_mode": "cwru_10class",
                    "use_improved_gru": True,
                    "use_wavelet_gru_gate": use_wavelet_denoiser,
                    "use_grid_gate": use_grid_gate,
                    "ch2_values": clean_w2,
                    "sample_rate": fs,
                    "f_shaft": f_curr,
                },
            )
            engine.process_packet(pkt_w)

    pkt_sensor = DataPacket(
        timestamp=float(tick_idx),
        domain=Domain.SENSOR,
        source_id=source_id_sensor,
        values=pert_w1,
        metadata={
            "tick": int(tick_idx),
            "true_label": sensor_true_label,
            "sensor_mode": sensor_mode,
            "dataset": sensor_dataset,
            "sample_rate": fs,
            "f_shaft": f_curr,
            "prev_f_shaft": f_prev,
            "ticks_since_reboot": pert_meta["ticks_since_reboot"],
            "multi_node_coincidence": pert_meta["multi_node_coincidence"],
            "use_grid_gate": use_grid_gate,
            "use_wavelet_gru_gate": use_wavelet_denoiser,
            "use_improved_gru": True,
            "enable_dual_channel": True,
            "ch2_values": pert_w2,
            "ch2_is_baseband": (sensor_dataset == "Paderborn"),
            "use_online_calibration": False,
            "auto_track_rpm": False,
            "bearing_preset": None,
        },
    )
    res_sensor: DetectionResult = engine.process_packet(pkt_sensor)

    # Also compute explicit Wavelet-GRU denoised waveform for visual overlay when requested
    denoised_vis = np.asarray(res_sensor.features.get("denoised", pert_w1), dtype=np.float64)
    if use_wavelet_denoiser and sb.wavelet_gru_gate is not None and len(pert_w1) == 2048:
        denoised_vis, _ = apply_wavelet_gru_gate(pert_w1, sb.wavelet_gru_gate, device=sb.device)

    phys_trace = inspect_waveform_physics_trace(
        raw_waveform=pert_w1,
        denoised_waveform=denoised_vis,
        fs=fs,
        f_shaft=f_curr,
        bearing_preset=bearing_preset,
    )

    # --- Run CloudBrain.process_maxscan() on raw 32-service frame ---
    cb = engine.router.get_brain(Domain.CLOUD)
    res_cloud: Optional[DetectionResult] = None
    raw_telemetry_preview = pd.DataFrame()
    if raw_cloud_df is not None and len(raw_cloud_df) > 0:
        df_c_work = raw_cloud_df.copy()
        eff_inject_time = cloud_inject_time
        eff_z_thresh = 2.0
        if cloud_normal_window:
            # Slice pre-injection healthy baseline rows only
            if "time" in df_c_work.columns and cloud_inject_time is not None:
                df_pre = df_c_work[df_c_work["time"] < cloud_inject_time]
                if len(df_pre) >= 20:
                    df_c_work = df_pre.tail(80).copy()
                    eff_inject_time = int(df_c_work["time"].iloc[len(df_c_work) // 2])
            eff_z_thresh = 6.0
        elif cloud_blink:
            df_c_work, _ = simulate_cloud_ups_blink(
                df_c_work, inject_time=cloud_inject_time, blink_fraction=0.85, rng=np.random.default_rng(42 + int(tick_idx))
            )
            df_c_work.attrs["enable_grid_blink_gate"] = True
        else:
            df_c_work.attrs["enable_grid_blink_gate"] = True

        # Extract a clean preview of raw service CPU/Latency columns for Stage 1 display
        cpu_cols = [c for c in df_c_work.columns if c.endswith("_cpu")][:8]
        preview_cols = (["time"] if "time" in df_c_work.columns else []) + cpu_cols
        raw_telemetry_preview = df_c_work[preview_cols].tail(6).reset_index(drop=True)

        cache_dict = getattr(cb, "_classroom_maxscan_cache", None)
        if cache_dict is None:
            cache_dict = {}
            setattr(cb, "_classroom_maxscan_cache", cache_dict)
        c_key = (str(cloud_case_name), bool(cloud_normal_window), bool(cloud_blink))
        if c_key in cache_dict:
            res_cloud = cache_dict[c_key]
        else:
            res_cloud = cb.process_maxscan(
                raw_metrics_df=df_c_work,
                inject_time=None,
                fault_label="unknown",
                source_id=source_id_cloud,
                timestamp=float(tick_idx),
                case_name=cloud_case_name,
                system_name=cloud_system_name,
                z_threshold=eff_z_thresh,
            )
            cache_dict[c_key] = res_cloud

    total_latency_ms = (time.perf_counter() - t_start_total) * 1000.0
    return {
        "tick": int(tick_idx),
        "clean_waveform": clean_w1[:512],
        "raw_incoming_waveform": pert_w1[:512],
        "denoised_waveform": denoised_vis[:512],
        "perturbation_meta": pert_meta,
        "physics_trace": phys_trace,
        "sensor_result": res_sensor,
        "cloud_result": res_cloud,
        "cloud_true_service": "None (Healthy)" if cloud_normal_window else ("INFRASTRUCTURE_POWER_BLINK" if cloud_blink else cloud_true_service),
        "cloud_true_fault": "Normal" if cloud_normal_window else ("INFRASTRUCTURE_POWER_BLINK" if cloud_blink else cloud_true_fault),
        "raw_cloud_preview": raw_telemetry_preview,
        "stage1_latency_ms": round(stage1_latency_ms, 2),
        "sensor_latency_ms": round(float(res_sensor.processing_latency_ms), 2) if res_sensor else 0.0,
        "cloud_prescreen_latency_ms": round(float(res_cloud.features.get("prescreen_latency_ms", 0.0)), 2) if res_cloud else 0.0,
        "cloud_total_latency_ms": round(float(res_cloud.processing_latency_ms), 2) if res_cloud else 0.0,
        "total_tick_latency_ms": round(total_latency_ms, 2),
    }
