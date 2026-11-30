"""
VectoGuard-PK Module 2: Bearing Kinematics Catalog & Tacholess Shaft Speed Estimator.

Includes Field-Hardening Safeguard 2:
  - Minimum Running Energy Gate (MACHINE_IDLE): detects stopped/coasting motors when
    raw AC RMS falls below the noise floor or estimated shaft speed drops below 50% of f_nom.
  - Dynamic Order Centering: maps any industrial bearing geometry (e.g., SKF 22216 15-roller
    spherical bearing or NU210 12-roller cylindrical bearing) into the 26-feature stem's
    BPFO and BPFI envelope order slots without retraining.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional
import numpy as np


@dataclass(frozen=True)
class BearingSpec:
    """Kinematic specification for rolling-element bearings."""
    name: str
    n_rollers: int
    ball_diam_mm: float
    pitch_diam_mm: float
    contact_angle_deg: float = 0.0
    is_default_stem: bool = False

    @property
    def cos_theta(self) -> float:
        return float(np.cos(np.deg2rad(self.contact_angle_deg)))

    @property
    def bd_pd_ratio(self) -> float:
        return float(self.ball_diam_mm / max(self.pitch_diam_mm, 1e-6))

    @property
    def bpfo_order(self) -> float:
        return 0.5 * self.n_rollers * (1.0 - self.bd_pd_ratio * self.cos_theta)

    @property
    def bpfi_order(self) -> float:
        return 0.5 * self.n_rollers * (1.0 + self.bd_pd_ratio * self.cos_theta)

    @property
    def bsf_order(self) -> float:
        r = self.bd_pd_ratio * self.cos_theta
        return (0.5 / max(self.bd_pd_ratio, 1e-6)) * (1.0 - r * r)

    @property
    def ftf_order(self) -> float:
        return 0.5 * (1.0 - self.bd_pd_ratio * self.cos_theta)

    def get_order_windows(self) -> dict[str, tuple[float, float]]:
        """
        Return envelope order integration windows for 1x, 2x, BPFO, BPFI, and BPFI sidebands.
        Preserves exact NB11 default bounds when `is_default_stem=True`.
        """
        if self.is_default_stem:
            return {
                "bpfo_1x": (2.95, 3.65),
                "bpfo_2x": (6.00, 7.25),
                "bpfi_1x": (4.65, 5.65),
                "bpfi_2x": (9.40, 11.20),
                "sb_1_lo": (3.72, 4.18),
                "sb_1_hi": (5.72, 6.18),
                "sb_2_lo": (4.20, 4.62),
                "sb_2_hi": (6.20, 6.62),
                "max_order": 12.0,
            }

        bpfo = self.bpfo_order
        bpfi = self.bpfi_order
        tol = 0.08  # +/- 8% slip/tolerance band
        bpfo_lo, bpfo_hi = bpfo * (1.0 - tol), bpfo * (1.0 + tol)
        bpfi_lo, bpfi_hi = bpfi * (1.0 - tol), bpfi * (1.0 + tol)
        return {
            "bpfo_1x": (bpfo_lo, bpfo_hi),
            "bpfo_2x": (2.0 * bpfo_lo, 2.0 * bpfo_hi),
            "bpfi_1x": (bpfi_lo, bpfi_hi),
            "bpfi_2x": (2.0 * bpfi_lo, 2.0 * bpfi_hi),
            "sb_1_lo": (max(1.2, bpfi - 1.25), max(1.5, bpfi - 0.75)),
            "sb_1_hi": (bpfi + 0.75, bpfi + 1.25),
            "sb_2_lo": (max(1.2, bpfi - 0.74), max(1.5, bpfi - 0.35)),
            "sb_2_hi": (bpfi + 0.35, bpfi + 0.74),
            "max_order": max(12.0, 2.2 * bpfi),
        }


BEARING_CATALOG: dict[str, BearingSpec] = {
    "6205_6206_8_9_ball": BearingSpec(
        name="Standard 8–9 Ball Deep Groove (SKF 6205 / 6206 / CWRU / Paderborn)",
        n_rollers=9,
        ball_diam_mm=7.94,
        pitch_diam_mm=39.04,
        contact_angle_deg=0.0,
        is_default_stem=True,
    ),
    "6308_6310_10_ball": BearingSpec(
        name="Medium 10-Ball Industrial Motor Bearing (SKF 6308 / 6310)",
        n_rollers=10,
        ball_diam_mm=15.08,
        pitch_diam_mm=65.0,
        contact_angle_deg=0.0,
    ),
    "NU208_NU210_12_roller": BearingSpec(
        name="Cylindrical Roller Pump/Compressor Bearing (SKF NU208 / NU210, 12 Rollers)",
        n_rollers=12,
        ball_diam_mm=11.0,
        pitch_diam_mm=60.0,
        contact_angle_deg=0.0,
    ),
    "22216_22320_15_roller": BearingSpec(
        name="Heavy Spherical Roller Fan/Crusher/Textile Bearing (SKF 22216 / 22320, 15 Rollers)",
        n_rollers=15,
        ball_diam_mm=18.0,
        pitch_diam_mm=115.0,
        contact_angle_deg=10.0,
    ),
    "MFPT_NICE_8_ball": BearingSpec(
        name="MFPT NICE Test Rig Bearing (8 Balls, BD=0.235 in, PD=1.245 in)",
        n_rollers=8,
        ball_diam_mm=5.969,
        pitch_diam_mm=31.623,
        contact_angle_deg=0.0,
        is_default_stem=False,
    ),
    "XJTU_LDK_UER204_8_ball": BearingSpec(
        name="XJTU-SY LDK UER204 Bearing (8 Balls, BD=7.92 mm, PD=34.55 mm)",
        n_rollers=8,
        ball_diam_mm=7.92,
        pitch_diam_mm=34.55,
        contact_angle_deg=0.0,
        is_default_stem=False,
    ),
    "IMS_Rexnord_ZA2115_16_roller": BearingSpec(
        name="NASA IMS Rexnord ZA-2115 Double-Row Bearing (16 Rollers per Row)",
        n_rollers=16,
        ball_diam_mm=8.407,
        pitch_diam_mm=71.501,
        contact_angle_deg=15.17,
        is_default_stem=False,
    ),
}


def resolve_bearing_spec(
    bearing_preset: Optional[str] = None,
    custom_n_rollers: Optional[int] = None,
    custom_bd_mm: float = 10.0,
    custom_pd_mm: float = 55.0,
    custom_angle_deg: float = 0.0,
) -> BearingSpec:
    """Resolve a BearingSpec from preset key or custom roller parameters."""
    if custom_n_rollers is not None and int(custom_n_rollers) >= 6:
        return BearingSpec(
            name=f"Custom ({int(custom_n_rollers)} rollers)",
            n_rollers=int(custom_n_rollers),
            ball_diam_mm=float(custom_bd_mm),
            pitch_diam_mm=float(custom_pd_mm),
            contact_angle_deg=float(custom_angle_deg),
            is_default_stem=False,
        )
    if bearing_preset and bearing_preset in BEARING_CATALOG:
        return BEARING_CATALOG[bearing_preset]
    return BEARING_CATALOG["6205_6206_8_9_ball"]


def compute_rpm_bin(f_shaft_hz: float, bin_width_hz: float = 3.0) -> int:
    """
    Phase 3.1.2: Quantize shaft frequency (Hz) into operating-regime bins so VFD speed
    changes on the same machine isolate independent online healthy baselines.
    Default bin_width_hz=3.0 Hz (180 RPM): e.g. 15 Hz -> bin 15, 25 Hz -> bin 24, 30 Hz -> bin 30.
    """
    bw = max(float(bin_width_hz), 0.5)
    return int(round(max(0.0, float(f_shaft_hz)) / bw) * bw)


def estimate_intra_window_rpm_slew(
    w: np.ndarray,
    fs: float,
    f_shaft_nominal: float,
    min_speed_frac: float = 0.25,
    max_speed_frac: float = 1.50,
) -> float:
    """
    Phase 3.2.2: Estimate relative intra-window shaft speed slew (f_max - f_min) / f_mean
    across 3 overlapping sub-windows when window spans >= 4 shaft revolutions.
    Returns 0.0 when window is too short to resolve intra-window speed ramps.
    """
    w_arr = np.asarray(w, dtype=np.float64).ravel()
    n = len(w_arr)
    f_nom = max(float(f_shaft_nominal), 5.0)
    n_revs = (n / max(float(fs), 1.0)) * f_nom
    if n < 1024 or n_revs < 4.0:
        return 0.0
    half = n // 2
    qtr = n // 4
    f1, idle1, _ = estimate_shaft_freq_and_idle(
        w_arr[:half], fs, f_nom, auto_track_rpm=True,
        vfd_mode=True, min_speed_frac=min_speed_frac, max_speed_frac=max_speed_frac,
    )
    f2, idle2, _ = estimate_shaft_freq_and_idle(
        w_arr[qtr:qtr + half], fs, f_nom, auto_track_rpm=True,
        vfd_mode=True, min_speed_frac=min_speed_frac, max_speed_frac=max_speed_frac,
    )
    f3, idle3, _ = estimate_shaft_freq_and_idle(
        w_arr[half:], fs, f_nom, auto_track_rpm=True,
        vfd_mode=True, min_speed_frac=min_speed_frac, max_speed_frac=max_speed_frac,
    )
    if idle1 or idle2 or idle3:
        return 0.0
    knots = np.array([f1, f2, f3], dtype=np.float64)
    return float((np.max(knots) - np.min(knots)) / max(float(np.mean(knots)), 5.0))


def estimate_shaft_freq_and_idle(
    w: np.ndarray,
    fs: float,
    f_shaft_nominal: float = 25.0,
    auto_track_rpm: bool = False,
    min_running_rms: float = 1e-3,
    search_tol: float = 0.15,
    vfd_mode: bool = False,
    min_speed_frac: float = 0.20,
    max_speed_frac: float = 1.50,
) -> tuple[float, bool, str]:
    """
    Field-Hardening Safeguard 2 + Phase 3.2 VFD Variable-Speed Tracking:
      1. Checks Minimum Running Energy Gate (raw AC RMS >= min_running_rms).
         Idle detection is decoupled from any 50% speed cutoff so VFDs operating at
         30-40% speed are NOT falsely frozen as MACHINE_IDLE.
      2. If `auto_track_rpm=True`, estimates instantaneous shaft frequency via
         zero-padded low-frequency Hann PSD + 2-harmonic product spectrum.
      3. Supports configurable VFD search bounds (`min_speed_frac`..`max_speed_frac`,
         or `±search_tol` around `f_nom` for fixed-speed AC induction motors).

    Returns:
      (estimated_f_shaft_hz, is_machine_idle, status_reason)
    """
    w_arr = np.asarray(w, dtype=np.float64).ravel()
    if len(w_arr) < 256:
        return float(f_shaft_nominal), True, "Window too short (< 256 samples)"

    w_ac = w_arr - np.mean(w_arr)
    raw_rms = float(np.std(w_ac))
    if raw_rms < float(min_running_rms):
        return 0.0, True, f"Machine idle: RMS ({raw_rms:.5f}) < running floor ({min_running_rms:.5f})"

    f_nom = max(float(f_shaft_nominal), 5.0)
    if not auto_track_rpm:
        return f_nom, False, "Nominal shaft speed locked"

    # Rayleigh resolution guard: need >= 3 shaft revolutions in the window to resolve 1x cleanly
    min_f_for_rayleigh = f_nom * float(min_speed_frac) if vfd_mode else f_nom
    n_revs_in_win = (len(w_ac) / max(float(fs), 1.0)) * f_nom
    if n_revs_in_win < 3.0:
        return f_nom, False, f"Nominal shaft speed (window spans {n_revs_in_win:.2f} revs < 3.0 Rayleigh limit)"

    # Zero-pad so frequency bin width <= 0.5 Hz for accurate 1x/2x harmonic tracking
    target_df = 0.5
    n_fft = max(len(w_ac), int(2 ** np.ceil(np.log2(max(fs / target_df, 4096)))))
    n_fft = min(n_fft, 262144)

    win = np.hanning(len(w_ac))
    spec = np.abs(np.fft.rfft(w_ac * win, n=n_fft)) ** 2
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / fs)

    # Search range: wide [min_speed_frac, max_speed_frac]*f_nom under VFD mode or wide search_tol
    wide_vfd = bool(vfd_mode) or (float(search_tol) > 0.25)
    if wide_vfd:
        f_lo = max(3.0, min(float(min_speed_frac) * f_nom, f_nom * (1.0 - float(search_tol))))
        f_hi = max(float(max_speed_frac) * f_nom, f_nom * (1.0 + float(search_tol)))
        prior_sigma = 0.65 * f_nom
    else:
        f_lo = max(3.0, f_nom * max(float(min_speed_frac), 1.0 - float(search_tol)))
        f_hi = f_nom * (1.0 + max(0.05, float(search_tol)))
        prior_sigma = max(0.12, float(search_tol)) * f_nom

    low_band = (freqs >= max(3.0, 0.85 * f_lo)) & (freqs <= min(0.45 * fs, 2.5 * f_hi))
    if not np.any(low_band):
        return f_nom, False, "Nominal fallback"

    cand_mask = (freqs >= f_lo) & (freqs <= f_hi)
    cand_idx = np.where(cand_mask)[0]
    if len(cand_idx) == 0:
        return f_nom, False, "Nominal fallback"

    # Harmonic product score: P(f) * sqrt(P(2f))
    df_bin = float(freqs[1] - freqs[0]) if len(freqs) > 1 else 1.0
    med_low = float(np.median(spec[low_band])) + 1e-12
    scores = np.empty(len(cand_idx), dtype=np.float64)
    for k, idx1 in enumerate(cand_idx):
        f1 = freqs[idx1]
        idx2 = int(round(2.0 * f1 / df_bin))
        p1 = spec[idx1]
        p2 = spec[idx2] if idx2 < len(spec) else 0.0
        if wide_vfd:
            # Flat prior across VFD band so 30-40% low-speed operation is never pulled back to 100% f_nom
            prior_w = 1.0
        else:
            prior_w = float(np.exp(-0.5 * ((f1 - f_nom) / max(prior_sigma, 1.0)) ** 2))
        scores[k] = p1 * np.sqrt(p2 + med_low) * (0.5 + 0.5 * prior_w)

    best_f = float(freqs[cand_idx[int(np.argmax(scores))]])
    # Decoupled from 50% speed cutoff: machine is running (raw_rms >= min_running_rms),
    # report tracked speed honestly even at 30-40% VFD speed!
    clamped_f = float(np.clip(best_f, f_lo, f_hi))
    tag = "VFD tracked" if wide_vfd else "Tacholess tracked"
    return clamped_f, False, f"{tag} ({clamped_f * 60.0:.0f} RPM, {clamped_f:.1f} Hz)"

