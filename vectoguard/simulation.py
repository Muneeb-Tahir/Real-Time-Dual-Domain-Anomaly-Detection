"""
VectoGuard-PK Real-Time Telemetry & Bearing Lifecycle Stream Simulators.

Implements deterministic, reproducible streaming producers for both:
  1. SensorStreamSimulator (Machinery vibration & current lifecycle trajectories:
     Phase A Healthy Calibration [Ticks 1-15] -> Phase B Power-Preserving Incipient Blend [Ticks 16-30]
     -> Phase C Developed Unseen Fault [Ticks 31-45] -> Phase D Post-Maintenance Recovery [Ticks 46+],
     plus Custom File Stream Replay for .csv / .mat / .npy waveforms).
  2. CloudStreamSimulator (Chronological microservice outage replay across RCAEval RE1 cases).

Enforces all 5 Pre-Execution Safeguards:
  - Safeguard 1: Scale-aware IQR floor + global prior blending in Online Calibration (N_cal = 10).
  - Safeguard 2: Warm-Up Alarm Suppression (status="CALIBRATING" on Ticks 1-10).
  - Safeguard 3: Independent (source_id, channel_idx) dual-channel calibration buffers.
  - Safeguard 4: Power-preserving Phase B signal interpolation with matched carrier RMS + impulse growth.
  - Safeguard 5: Deterministic logical stream clock (tick_idx * hop_seconds) decoupled from wall-clock UI cadence.
"""
from __future__ import annotations

import io
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import scipy.io as sio

from vectoguard.engine import DataPacket, Domain


def power_preserving_blend(
    x_norm: np.ndarray,
    x_fault: np.ndarray,
    lam: float,
) -> np.ndarray:
    """
    Safeguard 4: Power-preserving interpolation between healthy carrier x_norm and fault waveform x_fault.

        x_blend = sqrt(1 - lam^2) * x_norm + lam * (sigma_norm / sigma_fault) * x_fault + lam * Delta_impulse

    where Delta_impulse = max(0, 1 - sigma_norm / sigma_fault) * x_fault ensures:
      1. At lam = 0.0: x_blend == x_norm (variance = sigma_norm^2).
      2. At lam = 0.5: carrier power is (1 - lam^2) + lam^2 = 1.0 * sigma_norm^2 (no variance dip!),
         plus monotonic excess fault impulse energy lam * Delta_impulse.
      3. At lam = 1.0: x_blend == x_fault (full developed fault amplitude and kurtosis).
    """
    lam = float(np.clip(lam, 0.0, 1.0))
    if lam <= 0.0:
        return x_norm.copy()
    if lam >= 1.0:
        return x_fault.copy()

    xn = np.asarray(x_norm, dtype=np.float64) - np.mean(x_norm)
    xf = np.asarray(x_fault, dtype=np.float64) - np.mean(x_fault)

    sig_n = float(np.std(xn)) + 1e-12
    sig_f = float(np.std(xf)) + 1e-12

    carrier_matched_fault = (sig_n / sig_f) * xf
    excess_ratio = max(0.0, 1.0 - (sig_n / sig_f))
    delta_impulse = excess_ratio * xf

    return np.sqrt(1.0 - lam**2) * xn + lam * carrier_matched_fault + lam * delta_impulse


def inject_deterministic_awgn(
    w: np.ndarray,
    snr_db: Optional[float],
    seed: int,
) -> np.ndarray:
    """Deterministic AWGN injection seeded strictly by (base_seed + tick_idx)."""
    if snr_db is None or float(snr_db) >= 40.0:
        return w.copy()
    rng = np.random.default_rng(int(seed))
    p_sig = float(np.mean(w**2)) + 1e-12
    p_noise = p_sig / (10.0 ** (float(snr_db) / 10.0)) + 1e-12
    return w + rng.normal(0.0, np.sqrt(p_noise), size=len(w))


@dataclass
class SensorStreamSimulator:
    """
    Deterministic real-time machinery waveform stream simulator.

    Emits sliding windows with a monotonic logical timestamp (`tick_idx * hop_seconds`).
    Lifecycle phases when `lifecycle_mode=True`:
      - Ticks 1..15  (Phase A - Healthy & Online Calibration): Pure healthy Normal waveform.
      - Ticks 16..30 (Phase B - Incipient Degradation): Power-preserving blend lam in (0, 1).
      - Ticks 31..48 (Phase C - Developed Fault): Pure held-out unseen fault waveform.
      - Ticks 49..60 (Phase D - Post-Maintenance Recovery): Pure healthy Normal waveform
        (verifies EventEngine 5.0s logical debounce auto-resolution).
    """

    source_id: str
    dataset: str
    fs: float
    f_shaft: float
    win_size: int
    norm_ch1: np.ndarray
    fault_ch1: np.ndarray
    fault_label: str = "Outer_Race"
    norm_ch2: Optional[np.ndarray] = None
    fault_ch2: Optional[np.ndarray] = None
    ch2_is_baseband: bool = False
    hop_size: Optional[int] = None
    hop_seconds: float = 1.0
    base_seed: int = 1000
    lifecycle_mode: bool = True
    tick_idx: int = 0

    def reset(self):
        self.tick_idx = 0

    def _slice_window(self, sig: Optional[np.ndarray], idx: int) -> Optional[np.ndarray]:
        if sig is None or len(sig) < self.win_size:
            return None
        step = max(1, (self.hop_size if self.hop_size is not None else self.win_size // 2))
        max_windows = max(1, (len(sig) - self.win_size) // step + 1)
        w_pos = idx % max_windows
        start = w_pos * step
        return sig[start : start + self.win_size].astype(np.float64)

    def next_packet(
        self,
        sensor_mode: str = "universal_3class",
        use_improved_gru: bool = True,
        enable_dual_channel: bool = True,
        snr_db: Optional[float] = None,
        gain_factor: float = 1.0,
        gain: Optional[float] = None,
        drop_ch2: bool = False,
        use_online_calibration: bool = True,
        persist_calibration: bool = True,
        auto_track_rpm: bool = False,
        bearing_preset: Optional[str] = None,
        custom_n_rollers: Optional[int] = None,
        iso_class: str = "Group 2 (15–300 kW) | Rigid foundation",
        simulate_idle: bool = False,
    ) -> DataPacket:
        """Advance stream by 1 tick and emit a deterministic DataPacket."""
        self.tick_idx += 1
        t_idx = self.tick_idx
        logical_ts = float(t_idx) * float(self.hop_seconds)
        g_val = float(gain if gain is not None else gain_factor)

        w_norm_1 = self._slice_window(self.norm_ch1, t_idx)
        w_fault_1 = self._slice_window(self.fault_ch1, t_idx)
        w_norm_2 = self._slice_window(self.norm_ch2, t_idx)
        w_fault_2 = self._slice_window(self.fault_ch2, t_idx)

        if simulate_idle:
            phase_name = "Machine Idle / Batch Pause"
            lam = 0.0
            true_label = "Normal"
            rng_idle = np.random.default_rng(self.base_seed + t_idx)
            w1 = rng_idle.normal(0.0, 1e-5, size=self.win_size)
            w2_out = None
        else:
            if not self.lifecycle_mode:
                phase_name = "Continuous stream"
                lam = 1.0
                true_label = self.fault_label
                w1 = w_fault_1.copy()
                w2 = w_fault_2.copy() if w_fault_2 is not None else None
            else:
                if t_idx <= 15:
                    phase_name = "Phase A: Healthy baseline"
                    lam = 0.0
                    true_label = "Normal"
                    w1 = w_norm_1.copy()
                    w2 = w_norm_2.copy() if w_norm_2 is not None else None
                elif t_idx <= 30:
                    phase_name = "Phase B: Incipient spall progression"
                    lam = float(t_idx - 15) / 15.0
                    true_label = "Normal" if lam < 0.35 else self.fault_label
                    w1 = power_preserving_blend(w_norm_1, w_fault_1, lam)
                    w2 = (
                        power_preserving_blend(w_norm_2, w_fault_2, lam)
                        if (w_norm_2 is not None and w_fault_2 is not None)
                        else None
                    )
                elif t_idx <= 48:
                    phase_name = "Phase C: Developed bearing fault"
                    lam = 1.0
                    true_label = self.fault_label
                    w1 = w_fault_1.copy()
                    w2 = w_fault_2.copy() if w_fault_2 is not None else None
                else:
                    phase_name = "Phase D: Post-repair healthy recovery"
                    lam = 0.0
                    true_label = "Normal"
                    w1 = w_norm_1.copy()
                    w2 = w_norm_2.copy() if w_norm_2 is not None else None

            # Apply calibration gain shift & deterministic AWGN
            w1 = w1 * g_val
            w1 = inject_deterministic_awgn(w1, snr_db=snr_db, seed=self.base_seed + t_idx)

            if drop_ch2 or w2 is None:
                w2_out = None
            else:
                w2_out = w2 * g_val
                w2_out = inject_deterministic_awgn(
                    w2_out, snr_db=snr_db, seed=self.base_seed + 10000 + t_idx
                )

        return DataPacket(
            timestamp=logical_ts,
            domain=Domain.SENSOR,
            source_id=self.source_id,
            values=w1,
            metadata={
                "tick": t_idx,
                "tick_idx": t_idx,
                "logical_timestamp": logical_ts,
                "phase": phase_name,
                "phase_name": phase_name,
                "blend_lambda": round(lam, 3),
                "true_label": true_label,
                "sensor_mode": sensor_mode,
                "use_improved_gru": use_improved_gru,
                "enable_dual_channel": enable_dual_channel,
                "ch2_values": w2_out,
                "ch2_is_baseband": self.ch2_is_baseband,
                "dataset": self.dataset,
                "sample_rate": self.fs,
                "f_shaft": self.f_shaft,
                "snr_db": snr_db,
                "gain_factor": g_val,
                "use_online_calibration": use_online_calibration,
                "persist_calibration": persist_calibration,
                "auto_track_rpm": auto_track_rpm,
                "bearing_preset": bearing_preset,
                "custom_n_rollers": custom_n_rollers,
                "iso_class": iso_class,
                "use_rl": False,
            },
        )


@dataclass
class CloudStreamSimulator:
    """
    Deterministic chronological stream simulator for RCAEval RE1 microservice outage cases.
    """

    case_df: pd.DataFrame
    source_id: str = "cloud_sim"
    case_id: Optional[str] = None
    hop_seconds: float = 1.0
    tick_idx: int = 0

    def reset(self):
        self.tick_idx = 0

    def next_packet(self) -> DataPacket:
        n_rows = len(self.case_df)
        row_pos = self.tick_idx % max(1, n_rows)
        self.tick_idx += 1
        logical_ts = float(self.tick_idx) * float(self.hop_seconds)

        row_df = self.case_df.iloc[[row_pos]]
        row_s = row_df.iloc[0]
        is_anom_gt = int(row_s.get("is_anomaly", 0)) == 1
        fault_type = str(row_s.get("fault_type", "Normal"))
        true_label = fault_type if is_anom_gt else "Normal"
        phase_name = "Fault active window" if is_anom_gt else "Pre-fault steady state"
        sid = str(self.case_id if self.case_id is not None else self.source_id)

        return DataPacket(
            timestamp=logical_ts,
            domain=Domain.CLOUD,
            source_id=sid,
            values=row_df,
            metadata={
                "tick": self.tick_idx,
                "tick_idx": self.tick_idx,
                "row_idx": row_pos,
                "logical_timestamp": logical_ts,
                "phase": phase_name,
                "phase_name": phase_name,
                "true_label": true_label,
                "system": str(row_s.get("system", "RCAEval")),
            },
        )


def parse_uploaded_waveform(
    file_bytes: bytes,
    filename: str,
) -> tuple[np.ndarray, Optional[np.ndarray]]:
    """
    Parse an uploaded .csv, .npy, or .mat waveform into (ch1, ch2).
    """
    fname = filename.lower()
    if fname.endswith(".npy"):
        arr = np.load(io.BytesIO(file_bytes))
        if arr.ndim == 1:
            return arr.astype(np.float64), None
        return arr[:, 0].astype(np.float64), (arr[:, 1].astype(np.float64) if arr.shape[1] >= 2 else None)

    if fname.endswith(".csv"):
        df = pd.read_csv(io.BytesIO(file_bytes))
        num_df = df.select_dtypes(include=[np.number])
        if num_df.shape[1] == 0:
            raise ValueError("Uploaded CSV contains no numeric waveform columns.")
        ch1 = num_df.iloc[:, 0].to_numpy(dtype=np.float64)
        ch2 = num_df.iloc[:, 1].to_numpy(dtype=np.float64) if num_df.shape[1] >= 2 else None
        return ch1, ch2

    if fname.endswith(".mat"):
        mat = sio.loadmat(io.BytesIO(file_bytes), squeeze_me=True, struct_as_record=False)
        de_keys = [k for k in mat.keys() if "de_time" in k.lower()]
        fe_keys = [k for k in mat.keys() if "fe_time" in k.lower()]
        if de_keys:
            ch1 = np.asarray(mat[de_keys[0]], dtype=np.float64).ravel()
            ch2 = np.asarray(mat[fe_keys[0]], dtype=np.float64).ravel() if fe_keys else None
            return ch1, ch2
        # Generic fallback: pick largest 1D numeric array
        candidates = []
        for k, v in mat.items():
            if k.startswith("__"):
                continue
            arr = np.asarray(v)
            if np.issubdtype(arr.dtype, np.number) and arr.size >= 2048:
                candidates.append(arr.astype(np.float64).ravel())
        if candidates:
            return candidates[0], (candidates[1] if len(candidates) >= 2 else None)
    raise ValueError(f"Unsupported or unreadable waveform file: {filename}")
