"""
VectoGuard-PK Module 3: ISO 20816-3 Velocity RMS & Upstream Mechanical Fault Diagnostics.

Includes Field-Hardening Safeguard 3:
  - Zero-pads the Hann-windowed acceleration signal so spectral resolution is delta_f <= 2.0 Hz
    even at fs = 25.6 kHz - 97.6 kHz on 2,048-sample windows.
  - Strictly zeroes out all FFT bins below 10 Hz prior to 1/(2*pi*f) integration to eliminate
    low-frequency 1/f piezoelectric "ski-slope" drift.
  - Defaults to ISO 20816-3 Group 2 (15-300 kW) Rigid Foundation (A/B=1.4, B/C=2.8, C/D=4.5 mm/s),
    with configurable presets for Group 1 (>300 kW) and Flexible foundations.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Optional
import logging
import numpy as np

log = logging.getLogger("vectoguard.iso_diagnostics")


@lru_cache(maxsize=64)
def _cached_hp10_sos(fs_rounded: float):
    from scipy import signal as _sig
    return _sig.butter(4, 10.0, btype="highpass", fs=fs_rounded, output="sos")


# ISO 20816-3 Velocity RMS (mm/s, 10-1000 Hz) zone boundaries: (AB_limit, BC_limit, CD_limit)
ISO_20816_THRESHOLDS: dict[str, tuple[float, float, float]] = {
    "Group 2 (15–300 kW) | Rigid foundation": (1.4, 2.8, 4.5),
    "Group 2 (15–300 kW) | Flexible foundation": (2.3, 4.5, 7.1),
    "Group 1 (>300 kW) | Rigid foundation": (2.3, 4.5, 7.1),
    "Group 1 (>300 kW) | Flexible foundation": (3.5, 7.1, 11.0),
}
DEFAULT_ISO_CLASS = "Group 2 (15–300 kW) | Rigid foundation"


@dataclass
class ISODiagnosticReport:
    v_rms_mms: float
    iso_zone: str
    iso_zone_label: str
    iso_class_name: str
    e_1x_ratio: float
    e_2x_ratio: float
    e_3x_5x_ratio: float
    mechanical_cause: str
    maintenance_action: str
    raw_v_rms_mms: float = 0.0
    ai_blended_v_rms_mms: Optional[float] = None


def evaluate_iso_20816_and_harmonics(
    w: np.ndarray,
    fs: float,
    f_shaft: float = 25.0,
    iso_class: str = DEFAULT_ISO_CLASS,
    predicted_bearing_class: str = "Normal",
    fault_prob: float = 0.0,
    z_stem: Optional[np.ndarray] = None,
    accel_unit_is_g: bool = True,
    is_calibrated_accel: bool = True,
) -> ISODiagnosticReport:
    """
    Compute ISO 20816-3 Velocity RMS (mm/s, 10-1000 Hz), 1x/2x/3x-5x harmonic ratios,
    upstream mechanical root cause, and actionable maintenance prescription.
    """
    w_arr = np.asarray(w, dtype=np.float64).ravel()
    w_arr = np.nan_to_num(w_arr, nan=0.0, posinf=0.0, neginf=0.0)
    # Bug fix (audit 2026-11-04): Hann-window spectral leakage from strong sub-10 Hz drift
    # (piezo "ski-slope" / thermal transients) leaked into the 10-1000 Hz band and inflated
    # v_rms 6x in a controlled test. Remove polynomial trend and apply a zero-phase 10 Hz
    # Butterworth high-pass in the time domain BEFORE windowing / FFT integration.
    from scipy import signal as _sig
    if len(w_arr) >= 64:
        w_arr = _sig.detrend(w_arr, type="linear")
        if fs > 40.0:
            sos_hp = _cached_hp10_sos(round(float(fs), 2))
            try:
                w_arr = _sig.sosfiltfilt(sos_hp, w_arr, padtype="odd", padlen=min(len(w_arr) - 1, int(3 * fs / 10.0)))
            except ValueError as exc:
                log.debug("ISO 10Hz highpass sosfiltfilt skipped (short window N=%d): %s", len(w_arr), exc)
    w_ac = w_arr - np.mean(w_arr)
    N = len(w_ac)
    if N < 128:
        return ISODiagnosticReport(
            v_rms_mms=0.0,
            iso_zone="A",
            iso_zone_label="Zone A (Good)",
            iso_class_name=iso_class,
            e_1x_ratio=0.0,
            e_2x_ratio=0.0,
            e_3x_5x_ratio=0.0,
            mechanical_cause="Idle / Insufficient samples",
            maintenance_action="No action required.",
        )

    # Safeguard 3: Zero-pad Hann-windowed signal so spectral bin width delta_f <= 1.5 Hz
    target_df = 1.5
    n_fft = max(N, int(2 ** np.ceil(np.log2(max(fs / target_df, 4096)))))
    n_fft = min(n_fft, 262144)

    # Convert acceleration to mm/s^2 (1 g = 9806.65 mm/s^2)
    scale_to_mms2 = 9806.65 if accel_unit_is_g else 1000.0
    a_mms2 = w_ac * scale_to_mms2

    win = np.hanning(N)
    # Energy correction factor for Hann window (coherent power factor = 1 / mean(win^2))
    win_rms_norm = float(np.sqrt(np.mean(win**2))) + 1e-12
    fft_vals = np.fft.rfft(a_mms2 * win, n=n_fft) / (N * win_rms_norm)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / fs)

    # One-sided RMS spectrum of acceleration: |A_rms(f)|^2
    # Multiply by (2.0 * N / n_fft) to account for one-sided spectrum & zero-padding parseval conservation
    a_psd_bins = 2.0 * (float(N) / float(n_fft)) * (np.abs(fft_vals) ** 2)

    # Safeguard 3: Strictly zero out all bins < 10.0 Hz (and > 1000.0 Hz) prior to 1/(2*pi*f) integration
    iso_mask = (freqs >= 10.0) & (freqs <= 1000.0)
    v_psd_bins = np.zeros_like(a_psd_bins)
    if np.any(iso_mask):
        omega = 2.0 * np.pi * freqs[iso_mask]
        v_psd_bins[iso_mask] = a_psd_bins[iso_mask] / (omega**2)

    raw_v_rms = float(np.sqrt(np.sum(v_psd_bins[iso_mask])))

    # Phase 3.2.4 Strict ISO 20816-3 Metrological Compliance:
    # Always preserve exact physical Parseval `raw_v_rms` as `v_rms_mms` when calibrated accelerometer
    # units are supplied. Any `z_stem`-blended heuristic is kept strictly in `ai_blended_v_rms_mms`
    # so uncalibrated AI heuristics never overwrite metrological ISO 20816-3 mm/s velocity readings.
    ai_blended_v: Optional[float] = None
    if z_stem is not None and len(z_stem) >= 16:
        z_log_rms = float(z_stem[0])
        z_env_kurt = float(z_stem[15])
        baseline_anchored_v = 0.95 * float(np.exp(0.42 * np.clip(z_log_rms, -2.0, 5.0)))
        if raw_v_rms > 25.0 or raw_v_rms < 0.05:
            ai_blended_v = round(baseline_anchored_v, 3)
        else:
            ai_blended_v = round(0.55 * raw_v_rms + 0.45 * baseline_anchored_v, 3)
    else:
        z_log_rms = 0.0
        z_env_kurt = 0.0

    if is_calibrated_accel:
        v_rms = raw_v_rms
    else:
        v_rms = ai_blended_v if ai_blended_v is not None else raw_v_rms

    # Harmonic velocity energy analysis at 1x, 2x, and 3x-5x f_shaft
    f_sh = max(float(f_shaft), 5.0)
    bw = max(2.5, 0.10 * f_sh)

    def _band_vel_e(f_center: float) -> float:
        f_c = max(10.0, f_center)
        m = (freqs >= max(10.0, f_c - bw)) & (freqs <= min(1000.0, f_c + bw))
        return float(np.sum(v_psd_bins[m])) if np.any(m) else 0.0

    e_1x = _band_vel_e(1.0 * f_sh)
    e_2x = _band_vel_e(2.0 * f_sh)
    e_3_5x = _band_vel_e(3.0 * f_sh) + _band_vel_e(4.0 * f_sh) + _band_vel_e(5.0 * f_sh)
    tot_low_v = float(np.sum(v_psd_bins[(freqs >= 10.0) & (freqs <= max(300.0, 6.0 * f_sh))])) + 1e-12

    e_1x_ratio = float(np.clip(e_1x / tot_low_v, 0.0, 1.0))
    e_2x_ratio = float(np.clip(e_2x / tot_low_v, 0.0, 1.0))
    e_3x_5x_ratio = float(np.clip(e_3_5x / tot_low_v, 0.0, 1.0))

    ab_lim, bc_lim, cd_lim = ISO_20816_THRESHOLDS.get(
        iso_class, ISO_20816_THRESHOLDS[DEFAULT_ISO_CLASS]
    )
    if v_rms < ab_lim:
        iso_zone = "A"
        iso_zone_label = f"Zone A: Good (< {ab_lim:.1f} mm/s)"
    elif v_rms < bc_lim:
        iso_zone = "B"
        iso_zone_label = f"Zone B: Acceptable (< {bc_lim:.1f} mm/s)"
    elif v_rms < cd_lim:
        iso_zone = "C"
        iso_zone_label = f"Zone C: Unsatisfactory (< {cd_lim:.1f} mm/s)"
    else:
        iso_zone = "D"
        iso_zone_label = f"Zone D: Damage Risk (>= {cd_lim:.1f} mm/s)"

    # Upstream mechanical vs bearing race root-cause logic
    z_res_high = float(z_stem[14]) if (z_stem is not None and len(z_stem) >= 16) else 0.0
    if predicted_bearing_class != "Normal" and fault_prob >= 0.45:
        if "Inner" in predicted_bearing_class or predicted_bearing_class.startswith("IR"):
            mechanical_cause = f"Bearing Inner-Race Spall ({predicted_bearing_class})"
            maintenance_action = (
                "Inspect shaft fit & inner ring load zone; schedule bearing replacement during next planned stop."
                if iso_zone in ("A", "B", "C")
                else "CRITICAL inner-race spall + Zone D vibration: reduce load and replace bearing immediately."
            )
        elif "Outer" in predicted_bearing_class or predicted_bearing_class.startswith("OR"):
            mechanical_cause = f"Bearing Outer-Race Spall ({predicted_bearing_class})"
            maintenance_action = (
                "Relubricate bearing housing & monitor BPFO progression; prepare replacement bearing."
                if iso_zone in ("A", "B", "C")
                else "CRITICAL outer-race spall + Zone D vibration: halt machine to prevent housing seizure."
            )
        else:
            mechanical_cause = f"Bearing Rolling Element Fault ({predicted_bearing_class})"
            maintenance_action = "Schedule bearing replacement and inspect cage & lubricant for metal debris."
    elif iso_zone in ("C", "D") or z_log_rms > 1.8:
        if e_2x > 0.50 * (e_1x + 1e-9) and e_2x_ratio > 0.20:
            mechanical_cause = "Shaft / Coupling Misalignment (2x RPM Dominant)"
            maintenance_action = (
                "Laser/dial-align motor-to-driven-shaft coupling and check thermal pipe/housing strain before bearing fails."
            )
        elif e_3x_5x_ratio > 0.32:
            mechanical_cause = "Mechanical / Foundation Looseness (3x–5x Harmonics)"
            maintenance_action = (
                "Torque-check motor baseplate bolts, pillow-block housing bolts, and inspect frame for soft-foot."
            )
        elif e_1x_ratio > 0.55:
            mechanical_cause = "Rotor / Impeller Unbalance (1x RPM Dominant)"
            maintenance_action = (
                "Clean impeller/fan blades for buildup (lint/dust/sludge) and perform single/two-plane dynamic balancing."
            )
        else:
            mechanical_cause = "Elevated Broadband Vibration (ISO Zone C/D)"
            maintenance_action = "Check operating load, belt tension, and bearing housing temperature."
    elif z_res_high > 2.2 or z_env_kurt > 2.5:
        mechanical_cause = "Early Lubrication Starvation / Micro-Spall Friction"
        maintenance_action = (
            "Apply measured grease shot immediately (avoid over-greasing) and re-check ultrasonic resonance in 2 hours."
        )
    else:
        mechanical_cause = "Healthy Mechanical & Bearing State"
        maintenance_action = "Continue normal operation; routine preventive inspection on standard schedule."

    return ISODiagnosticReport(
        v_rms_mms=round(v_rms, 3),
        iso_zone=iso_zone,
        iso_zone_label=iso_zone_label,
        iso_class_name=iso_class,
        e_1x_ratio=round(e_1x_ratio, 3),
        e_2x_ratio=round(e_2x_ratio, 3),
        e_3x_5x_ratio=round(e_3x_5x_ratio, 3),
        mechanical_cause=mechanical_cause,
        maintenance_action=maintenance_action,
        raw_v_rms_mms=round(raw_v_rms, 3),
        ai_blended_v_rms_mms=ai_blended_v,
    )

