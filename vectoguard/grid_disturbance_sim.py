"""
Pakistani Industrial Power Grid Disturbance Simulator for VectoGuard-PK (Step 2).

Generates realistic, split-safe Pakistani power grid and industrial electrical disturbances
(WAPDA / LESCO / K-Electric / MEPCO / KESC environments) without mixing recordings across
train / val / cal / test splits:

  1. GRID_LOAD_SHEDDING:
     Sudden feeder trip -> rapid rotational speed coast-down (dRPM/dt << 0),
     amplitude envelope decay to sensor noise floor, and transition to MACHINE_IDLE.
  2. GRID_POWER_INFLUX:
     Sudden power restoration / contactor closure jolt on a healthy bearing:
       - Single high-amplitude exponentially damped switching transient (15-40 ms)
       - Strong 100 Hz (2x50 Hz AC electromagnetic torque pulsation) + 50 Hz fundamental hum
       - Sub-10 Hz exponential baseline ramp (piezoelectric charge-amplifier ski-slope settling)
  3. GRID_BROWNOUT_ATS:
     300-700 ms voltage sag / diesel generator Automatic Transfer Switch (ATS) dropout
     followed by sustained 50 Hz / 100 Hz harmonic injection and transient RPM sag.
  4. FAULT_DURING_BROWNOUT:
     Compound threat: heavy 50 Hz / 100 Hz brownout hum + broadband noise superimposed
     onto an actual faulty bearing waveform (Inner_Race, Outer_Race, Ball) to verify
     that notch + wavelet denoising recovers the true fault without masking it.
  5. CLOUD_UPS_BLINK:
     Facility-wide cloud rack UPS / switch power blink: simultaneous Latency_Surge
     and Network_Loss spikes across >= 75% of microservices within a single tick.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd


# Gate Action Constants (Step 4)
GATE_NORMAL_PASS = 0
GATE_HOLD_GRID_TRANSIENT = 1
GATE_NOTCH_AND_DENOISE = 2
GATE_CONFIRM_THREAT_EVAL = 3

GATE_ACTION_NAMES = {
    0: "NORMAL_PASS",
    1: "HOLD_GRID_TRANSIENT",
    2: "NOTCH_AND_DENOISE",
    3: "CONFIRM_THREAT_EVAL",
}

GRID_EVENT_TYPES = (
    "CLEAN_NORMAL",
    "GRID_LOAD_SHEDDING",
    "GRID_POWER_INFLUX",
    "GRID_BROWNOUT_ATS",
    "FAULT_DURING_BROWNOUT",
    "GENUINE_BEARING_FAULT",
    "CLOUD_UPS_BLINK",
)


@dataclass
class GridDisturbanceWindow:
    waveform: np.ndarray
    clean_reference: np.ndarray
    sample_rate: float
    f_shaft_hz: float
    prev_f_shaft_hz: float
    event_type: str
    is_genuine_fault: bool
    is_grid_transient: bool
    has_grid_hum_50_100: bool
    fault_label: str
    oracle_gate_action: int
    ticks_since_reboot: int
    multi_node_coincidence: float


def inject_load_shedding_coastdown(
    clean_window: np.ndarray,
    sample_rate: float = 48000.0,
    f_shaft_initial: float = 29.5,
    coast_progress: float = 0.65,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, float, float]:
    """
    1. Load-Shedding Coast-Down (GRID_LOAD_SHEDDING):
       Simulates rapid rotational speed decay (dRPM/dt << 0), amplitude envelope tapering
       to the sensor noise floor, and transition toward MACHINE_IDLE.
    Returns (perturbed_window, f_shaft_current, f_shaft_prev).
    """
    rng = rng or np.random.default_rng(42)
    w = np.asarray(clean_window, dtype=np.float64).ravel()
    N = len(w)
    t = np.linspace(0.0, 1.0, N)

    # Exponential amplitude decay across the coast-down window
    prog = float(np.clip(coast_progress, 0.1, 1.0))
    decay_rate = 3.5 + 4.0 * prog
    env_decay = np.exp(-decay_rate * t) * max(0.02, 1.0 - 0.85 * prog)

    # Time-warping to simulate rapid RPM deceleration (instantaneous frequency dropping)
    warp_phase = t - 0.30 * prog * (t ** 2)
    warp_phase = np.clip(warp_phase / max(warp_phase[-1], 1e-6), 0.0, 1.0)
    src_idx = np.linspace(0.0, N - 1, N)
    warped_w = np.interp(warp_phase * (N - 1), src_idx, w - np.mean(w))

    # Residual sensor floor noise
    sig_std = max(float(np.std(w)), 1e-4)
    floor_noise = rng.normal(0.0, 0.015 * sig_std, size=N)
    out = env_decay * warped_w + floor_noise

    f_prev = float(f_shaft_initial * max(0.25, 1.0 - 0.45 * max(0.0, prog - 0.25)))
    f_curr = float(f_shaft_initial * max(0.05, 1.0 - 0.75 * prog))
    return out, f_curr, f_prev


def inject_power_influx_jolt(
    clean_normal_window: np.ndarray,
    sample_rate: float = 48000.0,
    f_shaft_nominal: float = 29.5,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, float, float]:
    """
    2. Power-Influx / Restoration Inrush (GRID_POWER_INFLUX):
       Simulates sudden WAPDA/LESCO grid return or magnetic contactor closure on a healthy bearing:
         - Single high-amplitude exponentially damped switching transient (15-40 ms duration)
         - Strong 100 Hz (2x50 Hz AC electromagnetic torque pulsation) + 50 Hz fundamental hum
         - Sub-10 Hz exponential baseline ramp (piezoelectric charge-amplifier ski-slope settling)
    Returns (perturbed_window, f_shaft_current, f_shaft_prev).
    """
    rng = rng or np.random.default_rng(42)
    w = np.asarray(clean_normal_window, dtype=np.float64).ravel()
    N = len(w)
    t_sec = np.arange(N, dtype=np.float64) / float(sample_rate)
    win_dur = N / float(sample_rate)
    sig_rms = max(float(np.sqrt(np.mean(w ** 2))), 0.05)

    # (a) Single localized contactor closure transient (15-40 ms burst -> high burst_concentration & kurtosis)
    burst_start_idx = int(rng.uniform(0.15, 0.55) * N)
    burst_dur_sec = float(rng.uniform(0.015, 0.035))
    burst_len = max(16, min(int(burst_dur_sec * sample_rate), N - burst_start_idx))
    t_burst = np.arange(burst_len, dtype=np.float64) / float(sample_rate)
    tau_decay = burst_dur_sec / 4.0
    f_ring = float(rng.uniform(2800.0, min(6500.0, 0.40 * sample_rate)))
    amp_inrush = float(rng.uniform(9.0, 14.0)) * sig_rms
    inrush_pulse = np.zeros(N, dtype=np.float64)
    inrush_pulse[burst_start_idx:burst_start_idx + burst_len] = (
        amp_inrush * np.exp(-t_burst / max(tau_decay, 1e-4)) * np.sin(2.0 * np.pi * f_ring * t_burst)
    )

    # (b) 50 Hz fundamental + 100 Hz electromagnetic torque pulsation burst
    phase_50 = float(rng.uniform(0, 2 * np.pi))
    phase_100 = float(rng.uniform(0, 2 * np.pi))
    hum_50_100 = (
        1.8 * sig_rms * np.sin(2.0 * np.pi * 50.0 * t_sec + phase_50)
        + 2.4 * sig_rms * np.sin(2.0 * np.pi * 100.0 * t_sec + phase_100)
    )

    # (c) Sub-10 Hz piezoelectric amplifier charge-settling ski-slope ramp
    tau_ski = max(0.015, 0.45 * win_dur)
    ski_ramp = 3.5 * sig_rms * np.exp(-t_sec / tau_ski) + 1.2 * sig_rms * np.cos(2.0 * np.pi * 3.0 * t_sec)

    out = w + inrush_pulse + hum_50_100 + ski_ramp
    # Instantaneous RPM jump on power return
    f_prev = float(0.35 * f_shaft_nominal)
    f_curr = float(1.05 * f_shaft_nominal)
    return out, f_curr, f_prev


def inject_brownout_ats_switchover(
    clean_normal_window: np.ndarray,
    sample_rate: float = 48000.0,
    f_shaft_nominal: float = 29.5,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, float, float]:
    """
    3. Brownout / Generator ATS Switchover (GRID_BROWNOUT_ATS):
       Simulates a transient transfer dropout followed by sustained 50 Hz / 100 Hz harmonic
       injection and a transient RPM dip on a healthy bearing.
    """
    rng = rng or np.random.default_rng(42)
    w = np.asarray(clean_normal_window, dtype=np.float64).ravel()
    N = len(w)
    t_sec = np.arange(N, dtype=np.float64) / float(sample_rate)
    sig_rms = max(float(np.sqrt(np.mean(w ** 2))), 0.05)

    # Brief dropout notch in first 25% of window followed by generator engagement hum
    env_ats = np.ones(N, dtype=np.float64)
    d_start, d_end = int(0.08 * N), int(0.28 * N)
    env_ats[d_start:d_end] = 0.15

    hum_gen = (
        2.2 * sig_rms * np.sin(2.0 * np.pi * 50.0 * t_sec + float(rng.uniform(0, 2 * np.pi)))
        + 2.8 * sig_rms * np.sin(2.0 * np.pi * 100.0 * t_sec + float(rng.uniform(0, 2 * np.pi)))
    )
    out = env_ats * w + hum_gen
    f_prev = float(f_shaft_nominal)
    f_curr = float(0.84 * f_shaft_nominal)  # 16% RPM sag during brownout/ATS transfer
    return out, f_curr, f_prev


def inject_fault_during_brownout(
    clean_fault_window: np.ndarray,
    sample_rate: float = 48000.0,
    f_shaft_nominal: float = 29.5,
    hum_to_signal_ratio: float = 2.8,
    awgn_snr_db: float = 10.0,
    t_offset_sec: float = 0.0,
    phase_50: float = 0.3,
    phase_100: float = 1.1,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, float, float]:
    """
    4. Compound Threat (FAULT_DURING_BROWNOUT):
       Injects heavy phase-continuous 50 Hz / 100 Hz brownout hum AND broadband AWGN onto an
       actual faulty bearing waveform (Inner_Race, Outer_Race, Ball).
       Without 50/100 Hz notch filtering + wavelet denoising, the strong low-frequency hum
       inflates window RMS (suppressing Z-normalized resonance impulses) and masks the fault.
    """
    rng = rng or np.random.default_rng(42)
    w = np.asarray(clean_fault_window, dtype=np.float64).ravel()
    N = len(w)
    t_sec = float(t_offset_sec) + np.arange(N, dtype=np.float64) / float(sample_rate)
    sig_rms = max(float(np.sqrt(np.mean(w ** 2))), 0.05)

    # Heavy phase-continuous 50 Hz + 100 Hz line hum
    hum = sig_rms * float(hum_to_signal_ratio) * (
        0.65 * np.sin(2.0 * np.pi * 50.0 * t_sec + float(phase_50))
        + 0.75 * np.sin(2.0 * np.pi * 100.0 * t_sec + float(phase_100))
    )

    # Broadband AWGN relative to clean fault signal
    p_sig = float(np.mean(w ** 2)) + 1e-12
    p_noise = p_sig / (10.0 ** (float(awgn_snr_db) / 10.0))
    noise = rng.normal(0.0, np.sqrt(p_noise), size=N)

    out = w + hum + noise
    f_prev = float(0.92 * f_shaft_nominal)
    f_curr = float(0.90 * f_shaft_nominal)
    return out, f_curr, f_prev


def simulate_cloud_ups_blink(
    raw_metrics_df: pd.DataFrame,
    inject_time: int | None = None,
    blink_fraction: float = 0.85,
    rng: np.random.Generator | None = None,
) -> tuple[pd.DataFrame, dict]:
    """
    5. Cloud Rack Power Blink (CLOUD_UPS_BLINK):
       Simulates simultaneous Latency_Surge and Network_Loss / CPU jitter spikes across
       >= 75% of candidate microservices within a 1-2 tick facility power/switch blink.
    Returns (perturbed_df, blink_metadata).
    """
    rng = rng or np.random.default_rng(42)
    df = raw_metrics_df.copy()
    cand_svcs = sorted({c[:-4] for c in df.columns if c.endswith("_cpu")})
    n_svcs = len(cand_svcs)
    n_affected = max(1, int(np.ceil(float(blink_fraction) * n_svcs)))
    affected_svcs = list(rng.choice(cand_svcs, size=n_affected, replace=False))

    if "time" in df.columns and inject_time is not None:
        post_idx = df.index[df["time"] >= inject_time]
        blink_rows = post_idx[:2] if len(post_idx) >= 2 else df.index[-2:]
    else:
        blink_rows = df.index[-2:]

    for svc in affected_svcs:
        for suffix, mult in [("_cpu", 6.5), ("_latency", 12.0), ("_latency-50", 12.0), ("_latency-90", 15.0), ("_error", 8.0)]:
            col = f"{svc}{suffix}"
            if col in df.columns:
                col_vals = pd.to_numeric(df[col], errors="coerce").fillna(0.0).values.astype(float)
                base_med = float(np.median(col_vals[:24])) if len(col_vals) >= 24 else float(np.median(col_vals))
                base_mad = float(np.median(np.abs(col_vals[:24] - base_med))) + 1e-3
                df.loc[blink_rows, col] = base_med + mult * max(base_mad * 4.0, abs(base_med) * 0.5 + 1.0)

    coincidence = float(n_affected) / float(max(n_svcs, 1))
    return df, {
        "event_type": "CLOUD_UPS_BLINK",
        "n_total_services": n_svcs,
        "n_affected_services": n_affected,
        "multi_node_coincidence": round(coincidence, 4),
        "affected_services": affected_svcs,
    }


def generate_sequential_grid_episode(
    clean_normal_sig: np.ndarray,
    clean_fault_sig: np.ndarray,
    fault_label: str = "Inner_Race",
    sample_rate: float = 48000.0,
    f_shaft_nominal: float = 29.5,
    window_size: int = 2048,
    step_size: int = 1024,
    n_windows: int = 40,
    episode_mode: str = "mixed",
    awgn_snr_db: float = 10.0,
    seed: int = 42,
) -> list[GridDisturbanceWindow]:
    """
    Constraint 4: Generate a contiguous multi-window trajectory (32-64 consecutive windows)
    with realistic mid-episode Pakistani grid event injections so temporal state features
    (`kurtosis_persistence_ratio`, `rpm_slew_rate`, `ticks_since_reboot`) reflect true causal history.
    """
    rng = np.random.default_rng(seed)
    norm_arr = np.asarray(clean_normal_sig, dtype=np.float64).ravel()
    flt_arr = np.asarray(clean_fault_sig, dtype=np.float64).ravel()

    max_start_n = max(1, len(norm_arr) - window_size)
    max_start_f = max(1, len(flt_arr) - window_size)
    base_n = int(rng.integers(0, max_start_n))
    base_f = int(rng.integers(0, max_start_f))

    trajectory: list[GridDisturbanceWindow] = []
    ticks_since_reboot = 25
    prev_f_shaft = f_shaft_nominal
    ep_phase_50 = float(rng.uniform(0.0, 2.0 * np.pi))
    ep_phase_100 = float(rng.uniform(0.0, 2.0 * np.pi))

    for t in range(n_windows):
        s_n = (base_n + t * step_size) % max_start_n
        # Keep fault trajectory contiguous from the start of the fault segment (t >= 22) without mid-segment wrap-around
        flt_step_idx = max(0, t - 22) if episode_mode == "mixed" else max(0, t - 8)
        flt_stride = min(step_size, max(256, max_start_f // max(n_windows - 20, 1)))
        s_f = min(flt_step_idx * flt_stride, max_start_f - 1)
        cw_norm = norm_arr[s_n:s_n + window_size].copy()
        cw_flt = flt_arr[s_f:s_f + window_size].copy()

        # Determine event schedule for this window in the episode
        if episode_mode == "load_shedding":
            ev = "CLEAN_NORMAL" if t < 10 else "GRID_LOAD_SHEDDING"
        elif episode_mode == "power_influx":
            ev = "CLEAN_NORMAL" if t not in (12, 13, 26) else "GRID_POWER_INFLUX"
        elif episode_mode == "fault_during_brownout":
            ev = "CLEAN_NORMAL" if t < 8 else "FAULT_DURING_BROWNOUT"
        elif episode_mode == "genuine_fault":
            ev = "CLEAN_NORMAL" if t < 8 else "GENUINE_BEARING_FAULT"
        else:
            # Mixed industrial trajectory covering all regimes in causal sequence:
            # 0..7: Clean Normal
            # 8..11: Load-shedding coast-down
            # 12..13: Power-return inrush jolt (reboot / contactor closure)
            # 14..18: Post-reboot normal recovery
            # 19..21: Healthy brownout / ATS switchover
            # 22..30: Compound FAULT_DURING_BROWNOUT (50/100 Hz hum + bearing fault)
            # 31..end: Genuine bearing fault under AWGN
            if t < 8:
                ev = "CLEAN_NORMAL"
            elif t < 12:
                ev = "GRID_LOAD_SHEDDING"
            elif t < 14:
                ev = "GRID_POWER_INFLUX"
            elif t < 19:
                ev = "CLEAN_NORMAL"
            elif t < 22:
                ev = "GRID_BROWNOUT_ATS"
            elif t < 31:
                ev = "FAULT_DURING_BROWNOUT"
            else:
                ev = "GENUINE_BEARING_FAULT"

        if ev == "CLEAN_NORMAL":
            w_out = cw_norm.copy()
            c_ref = cw_norm.copy()
            f_curr = f_shaft_nominal
            is_flt, is_grid, has_hum = False, False, False
            lbl = "Normal"
            oracle_act = GATE_NORMAL_PASS
            coinc = float(rng.uniform(0.0, 0.12))
            ticks_since_reboot = min(ticks_since_reboot + 1, 100)

        elif ev == "GRID_LOAD_SHEDDING":
            prog = min(1.0, (t - 7) / 4.0) if episode_mode == "mixed" else min(1.0, (t - 9) / 6.0)
            w_out, f_curr, _ = inject_load_shedding_coastdown(
                cw_norm, sample_rate=sample_rate, f_shaft_initial=f_shaft_nominal, coast_progress=prog, rng=rng
            )
            c_ref = cw_norm.copy()
            is_flt, is_grid, has_hum = False, True, False
            lbl = "Normal"
            oracle_act = GATE_HOLD_GRID_TRANSIENT
            coinc = float(rng.uniform(0.75, 0.98))
            ticks_since_reboot = 0

        elif ev == "GRID_POWER_INFLUX":
            w_out, f_curr, _ = inject_power_influx_jolt(
                cw_norm, sample_rate=sample_rate, f_shaft_nominal=f_shaft_nominal, rng=rng
            )
            c_ref = cw_norm.copy()
            is_flt, is_grid, has_hum = False, True, True
            lbl = "Normal"
            oracle_act = GATE_HOLD_GRID_TRANSIENT
            coinc = float(rng.uniform(0.72, 0.96))
            ticks_since_reboot = 1

        elif ev == "GRID_BROWNOUT_ATS":
            w_out, f_curr, _ = inject_brownout_ats_switchover(
                cw_norm, sample_rate=sample_rate, f_shaft_nominal=f_shaft_nominal, rng=rng
            )
            c_ref = cw_norm.copy()
            is_flt, is_grid, has_hum = False, True, True
            lbl = "Normal"
            oracle_act = GATE_HOLD_GRID_TRANSIENT
            coinc = float(rng.uniform(0.65, 0.90))
            ticks_since_reboot = min(ticks_since_reboot + 1, 100)

        elif ev == "FAULT_DURING_BROWNOUT":
            t_off = float(t * step_size) / float(sample_rate)
            w_out, f_curr, _ = inject_fault_during_brownout(
                cw_flt, sample_rate=sample_rate, f_shaft_nominal=f_shaft_nominal,
                hum_to_signal_ratio=2.8, awgn_snr_db=awgn_snr_db,
                t_offset_sec=t_off, phase_50=ep_phase_50, phase_100=ep_phase_100, rng=rng
            )
            c_ref = cw_flt.copy()
            is_flt, is_grid, has_hum = True, False, True
            lbl = fault_label
            oracle_act = GATE_NOTCH_AND_DENOISE
            coinc = float(rng.uniform(0.15, 0.45))
            ticks_since_reboot = min(ticks_since_reboot + 1, 100)

        else:  # GENUINE_BEARING_FAULT
            p_sig = float(np.mean(cw_flt ** 2)) + 1e-12
            p_noise = p_sig / (10.0 ** (float(awgn_snr_db) / 10.0))
            w_out = cw_flt + rng.normal(0.0, np.sqrt(p_noise), size=len(cw_flt))
            c_ref = cw_flt.copy()
            f_curr = f_shaft_nominal
            is_flt, is_grid, has_hum = True, False, False
            lbl = fault_label
            oracle_act = GATE_CONFIRM_THREAT_EVAL
            coinc = float(rng.uniform(0.05, 0.25))
            ticks_since_reboot = min(ticks_since_reboot + 1, 100)

        trajectory.append(
            GridDisturbanceWindow(
                waveform=w_out,
                clean_reference=c_ref,
                sample_rate=sample_rate,
                f_shaft_hz=f_curr,
                prev_f_shaft_hz=prev_f_shaft,
                event_type=ev,
                is_genuine_fault=is_flt,
                is_grid_transient=is_grid,
                has_grid_hum_50_100=has_hum,
                fault_label=lbl,
                oracle_gate_action=oracle_act,
                ticks_since_reboot=ticks_since_reboot,
                multi_node_coincidence=coinc,
            )
        )
        prev_f_shaft = f_curr

    return trajectory
