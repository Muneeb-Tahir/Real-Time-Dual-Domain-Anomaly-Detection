"""
VectoGuard-PK Module 4: Composite Health Index (HI) & Theil-Sen RUL Degradation Tracker.

Includes Field-Hardening Safeguard 4:
  - Dual Gate on finite Time-to-Critical (TTC) countdowns:
      1. Asset must have exited the healthy band (HI(t) < 85.0% or D(t) > 0.75), AND
      2. Robust Theil-Sen log-degradation slope must exceed beta_min > 0.002 s^-1.
    Otherwise, reports `Stable (> 30 days)` so minor thermal or load drift on a healthy
    machine never displays a false finite countdown.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import logging
from typing import Optional
import numpy as np
from scipy.stats import theilslopes
from vectoguard.security import BoundedLRUTTLCache

log = logging.getLogger("vectoguard.rul_tracker")


@dataclass
class RULStatus:
    health_index_pct: float
    degradation_index: float
    theil_sen_slope: float
    ttc_seconds: Optional[float]
    rul_display: str
    trend_regime: str


class RULDegradationTracker:
    """
    Per-source Health Index & Remaining Useful Life (Time-to-Critical) estimator.
    """

    D_CRIT = 4.5                   # Train-calibrated critical failure threshold (HI_crit ≈ 37.2%)
    HI_GATE_PCT = 85.0             # Safeguard 4 condition 1: HI(t) < 85%
    D_GATE_MIN = 0.75              # Safeguard 4 condition 1: D(t) > 0.75
    MIN_WINDOW_LOG_GROWTH = 0.10   # Phase 4.2: Dimensionless log-growth across rolling window (cadence-invariant)
    MAX_DISPLAY_TTC_SEC = 30.0 * 86400.0  # Cap finite display at 30 days; beyond reports Stable (> 30 days)
    BETA_MIN = 0.002               # Legacy 1-Hz reference constant (superseded by MIN_WINDOW_LOG_GROWTH / dt_span)

    def __init__(self, window_len: int = 24, max_sources: int = 500, cache_ttl_seconds: float = 86400.0):
        self.window_len = int(window_len)
        self._history: BoundedLRUTTLCache = BoundedLRUTTLCache(max_size=max_sources, ttl_seconds=cache_ttl_seconds)
        self._last_status: BoundedLRUTTLCache = BoundedLRUTTLCache(max_size=max_sources, ttl_seconds=cache_ttl_seconds)

    def reset_source(self, source_id: str) -> None:
        self._history.pop(source_id, None)
        self._last_status.pop(source_id, None)

    def update(
        self,
        source_id: str,
        logical_ts: float,
        z_stem: Optional[np.ndarray],
        fault_prob: float,
        is_calibrating: bool = False,
        is_machine_idle: bool = False,
    ) -> RULStatus:
        """
        Update degradation trajectory and estimate Time-to-Critical (TTC).
        Safeguard 2: If `is_machine_idle=True` or `is_calibrating=True`, freezes regression updates.
        """
        if is_machine_idle:
            prev = self._last_status.get(source_id)
            if prev is not None:
                return RULStatus(
                    health_index_pct=prev.health_index_pct,
                    degradation_index=prev.degradation_index,
                    theil_sen_slope=0.0,
                    ttc_seconds=prev.ttc_seconds,
                    rul_display="Paused (Machine Idle)",
                    trend_regime="MACHINE_IDLE",
                )
            return RULStatus(100.0, 0.0, 0.0, None, "Paused (Machine Idle)", "MACHINE_IDLE")

        if is_calibrating:
            return RULStatus(100.0, 0.0, 0.0, None, "Calibrating baseline...", "CALIBRATING")

        if z_stem is not None and len(z_stem) >= 22:
            dz_rms = max(0.0, float(z_stem[0]))
            dz_env_kurt = max(0.0, float(z_stem[15]))
            dz_order = max(0.0, max(float(z_stem[20]), float(z_stem[21])))
        else:
            dz_rms = 0.0
            dz_env_kurt = 0.0
            dz_order = 0.0

        d_raw = (
            0.35 * min(dz_rms, 8.0)
            + 0.25 * min(dz_env_kurt, 8.0)
            + 0.25 * min(dz_order, 8.0)
            + 1.50 * float(np.clip(fault_prob, 0.0, 1.0))
        )

        hist = self._history.setdefault(source_id, deque(maxlen=self.window_len))
        # Smooth D(t) lightly with previous sample to avoid single-window jitter
        if len(hist) > 0:
            d_val = 0.45 * hist[-1][1] + 0.55 * d_raw
        else:
            d_val = d_raw

        hist.append((float(logical_ts), float(d_val)))
        hi_pct = float(np.clip(100.0 * np.exp(-0.22 * d_val), 0.0, 100.0))

        # Fit robust Theil-Sen slope on log(D(t) + 0.1) vs t
        slope = 0.0
        dt_span = 0.0
        if len(hist) >= 5:
            t_arr = np.array([pt[0] for pt in hist], dtype=np.float64)
            y_arr = np.log(np.array([pt[1] for pt in hist], dtype=np.float64) + 0.1)
            dt_span = float(np.ptp(t_arr))
            if dt_span > 1e-3:
                try:
                    res_ts = theilslopes(y_arr, t_arr)
                    slope = float(res_ts[0])
                except Exception as exc:
                    log.debug("Theil-Sen slope fallback to polyfit for %s: %s", source_id, exc)
                    slope = float(np.polyfit(t_arr, y_arr, 1)[0])

        # Safeguard 4 (Phase 4.2 cadence-invariant dual gate for finite TTC countdown):
        # Condition 1: asset exited healthy band; Condition 2: positive monotonic log-growth across window
        exited_healthy_band = (hi_pct < self.HI_GATE_PCT) or (d_val > self.D_GATE_MIN)
        eff_beta_min = self.MIN_WINDOW_LOG_GROWTH / max(dt_span, 1.0) if dt_span > 1e-3 else self.BETA_MIN
        has_significant_drift = (slope > eff_beta_min) and (slope > 0.0)

        ttc_sec: Optional[float] = None
        if d_val >= self.D_CRIT:
            ttc_sec = 0.0
            rul_display = "CRITICAL THRESHOLD REACHED (0s)"
            trend_regime = "IMMINENT_FAILURE"
        elif exited_healthy_band and has_significant_drift:
            y_crit = np.log(self.D_CRIT + 0.1)
            y_curr = np.log(d_val + 0.1)
            est_ttc = float(max(1.0, (y_crit - y_curr) / slope))
            if est_ttc > self.MAX_DISPLAY_TTC_SEC:
                ttc_sec = None
                rul_display = "Stable (> 30 days)"
                trend_regime = "DEGRADED_STEADY"
            else:
                ttc_sec = est_ttc
                if ttc_sec < 120.0:
                    rul_display = f"~{ttc_sec:.0f}s to Critical (Rapid spall)"
                    trend_regime = "ACCELERATING_DEGRADATION"
                elif ttc_sec < 7200.0:
                    rul_display = f"~{ttc_sec / 60.0:.1f} min to Critical"
                    trend_regime = "GRADUAL_WEAR"
                elif ttc_sec < 86400.0 * 2.0:
                    rul_display = f"~{ttc_sec / 3600.0:.1f} hrs to Critical"
                    trend_regime = "GRADUAL_WEAR"
                else:
                    rul_display = f"~{ttc_sec / 86400.0:.1f} days to Critical"
                    trend_regime = "GRADUAL_WEAR"
        elif exited_healthy_band:
            rul_display = "Degraded steady state (Monitor closely)"
            trend_regime = "DEGRADED_STEADY"
        else:
            rul_display = "Stable (> 30 days)"
            trend_regime = "STABLE"

        status = RULStatus(
            health_index_pct=round(hi_pct, 1),
            degradation_index=round(d_val, 3),
            theil_sen_slope=round(slope, 8),
            ttc_seconds=round(ttc_sec, 1) if ttc_sec is not None else None,
            rul_display=rul_display,
            trend_regime=trend_regime,
        )
        self._last_status[source_id] = status
        return status

