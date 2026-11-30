"""
Phase 4.2: Ground-Truth Run-to-Failure RUL Benchmark for `RULDegradationTracker`
(`Log-Linear Theil-Sen RUL Trend`) across:
  - XJTU-SY: Bearing1_3, Bearing2_4, Bearing3_4 (1-minute snapshot intervals)
  - NASA IMS: 1st_test (Bearing 3 & 4), 2nd_test (Bearing 1), 3rd_test (Bearing 3) (10-minute intervals)

Reports honest MAE, RMSE, Asymmetric PHM08 Score (late predictions penalized steeper than early),
Spearman rank correlation between Health Index and true remaining life, and degradation lead time.
Saves structured results to `models/rul_benchmark.json` and merges summary into `models/evaluation_report.json`.
"""
import json
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from vectoguard.engine import DataPacket, Domain, VectoGuardEngine


def phm08_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Standard PHM 2008 asymmetric RUL scoring function:
      d = y_pred - y_true
      if d < 0 (early/conservative): exp(-d / 13) - 1
      if d >= 0 (late/dangerous):    exp(d / 10) - 1
    Evaluated on normalized remaining-life percentage [0, 100] (clipped to avoid overflow)
    so trajectories of different durations (2 hours vs 35 days) are comparable.
    """
    d = np.clip(np.asarray(y_pred, dtype=np.float64) - np.asarray(y_true, dtype=np.float64), -100.0, 100.0)
    s = np.where(d < 0.0, np.exp(-d / 13.0) - 1.0, np.exp(d / 10.0) - 1.0)
    return float(np.mean(s))


def run_trajectory(
    eng: VectoGuardEngine,
    name: str,
    dataset: str,
    snapshots: list[tuple[np.ndarray, np.ndarray | None]],
    fs: float,
    f_shaft: float,
    dt_seconds: float,
    bearing_preset: str,
) -> dict:
    """Stream full run-to-failure snapshots sequentially through SensorBrain + RULDegradationTracker."""
    sid = f"rul_bench_{name}"
    eng.reset_source(sid, delete_persisted=True)

    n_total = len(snapshots)
    total_life_sec = float((n_total - 1) * dt_seconds)
    hi_trace, d_trace, true_rul_pct, pred_rul_pct = [], [], [], []
    true_rul_min, pred_rul_min = [], []
    first_ttc_idx = None

    for idx, (w1, w2) in enumerate(snapshots):
        ts = float(idx) * dt_seconds
        rem_sec = max(0.0, total_life_sec - ts)
        rem_pct = 100.0 * rem_sec / max(total_life_sec, 1.0)

        res = eng.process_packet(DataPacket(
            timestamp=ts,
            domain=Domain.SENSOR,
            source_id=sid,
            values=w1,
            metadata={
                "sensor_mode": "universal_3class",
                "dataset": f"RUL_UNSEEN_{dataset}",
                "sample_rate": fs,
                "f_shaft": f_shaft,
                "bearing_preset": bearing_preset,
                "ch2_values": w2,
                "enable_dual_channel": (w2 is not None),
                "use_online_calibration": True,
                "persist_calibration": False,
            },
        ))
        hi = float(res.features.get("health_index_pct", 100.0))
        d_idx = float(res.features.get("degradation_index", 0.0))
        ttc = res.features.get("ttc_seconds", None)
        hi_trace.append(hi)
        d_trace.append(d_idx)

        # Skip initial 10-tick calibration warmup when scoring RUL accuracy
        if idx >= 10:
            if ttc is not None and first_ttc_idx is None:
                first_ttc_idx = idx
            # Convert finite TTC or healthy-state proxy (capped at total_life_sec) into comparable remaining life
            if ttc is not None and np.isfinite(float(ttc)):
                est_sec = float(np.clip(float(ttc), 0.0, total_life_sec * 1.5))
                true_rul_min.append(rem_sec / 60.0)
                pred_rul_min.append(est_sec / 60.0)
                true_rul_pct.append(rem_pct)
                pred_rul_pct.append(100.0 * est_sec / max(total_life_sec, 1.0))

    # Spearman monotonicity correlation between Health Index HI(t) and true remaining life across post-warmup life
    post_hi = np.asarray(hi_trace[10:], dtype=np.float64)
    post_true_pct = np.linspace(100.0 * (n_total - 11) / max(n_total - 1, 1), 0.0, len(post_hi))
    rho, p_rho = spearmanr(post_hi, post_true_pct) if len(post_hi) >= 5 and np.std(post_hi) > 1e-6 else (0.0, 1.0)

    if len(true_rul_min) > 0:
        yt_m, yp_m = np.asarray(true_rul_min), np.asarray(pred_rul_min)
        yt_p, yp_p = np.asarray(true_rul_pct), np.asarray(pred_rul_pct)
        mae_min = float(np.mean(np.abs(yp_m - yt_m)))
        rmse_min = float(np.sqrt(np.mean((yp_m - yt_m) ** 2)))
        mae_pct = float(np.mean(np.abs(yp_p - yt_p)))
        rmse_pct = float(np.sqrt(np.mean((yp_p - yt_p) ** 2)))
        phm_pct = phm08_score(yt_p, yp_p)
    else:
        mae_min = rmse_min = mae_pct = rmse_pct = phm_pct = None

    lead_time_min = float((n_total - 1 - first_ttc_idx) * dt_seconds / 60.0) if first_ttc_idx is not None else 0.0
    return {
        "trajectory": name,
        "dataset": dataset,
        "n_snapshots_evaluated": n_total,
        "dt_seconds": dt_seconds,
        "total_life_minutes": round(total_life_sec / 60.0, 1),
        "n_finite_ttc_predictions": len(true_rul_min),
        "first_ttc_warning_snapshot": first_ttc_idx,
        "warning_lead_time_minutes": round(lead_time_min, 1),
        "hi_start_pct": round(float(np.mean(hi_trace[10:min(15, n_total)])), 1) if n_total > 10 else 100.0,
        "hi_end_pct": round(float(np.mean(hi_trace[-5:])), 1),
        "hi_spearman_rho": round(float(rho), 4) if np.isfinite(rho) else 0.0,
        "mae_minutes": round(mae_min, 2) if mae_min is not None else None,
        "rmse_minutes": round(rmse_min, 2) if rmse_min is not None else None,
        "mae_life_pct": round(mae_pct, 2) if mae_pct is not None else None,
        "rmse_life_pct": round(rmse_pct, 2) if rmse_pct is not None else None,
        "phm08_mean_score_pct": round(phm_pct, 4) if phm_pct is not None else None,
    }


def load_xjtu_trajectory(b_name: str, max_snaps: int = 120):
    xjtu_root = ROOT / "data" / "sensor" / "xjtu_sy" / "Data"
    if (xjtu_root / "XJTU-SY_Bearing_Datasets").exists():
        xjtu_root = xjtu_root / "XJTU-SY_Bearing_Datasets"
    b_dirs = list(xjtu_root.rglob(b_name))
    b_dir = next((p for p in b_dirs if p.is_dir()), None)
    if b_dir is None:
        return None, 60.0
    files = sorted(b_dir.glob("*.csv"), key=lambda p: int(p.stem) if p.stem.isdigit() else 0)
    n_orig = len(files)
    if n_orig == 0:
        return None, 60.0
    # Subsample evenly across full run-to-failure preserving true physical time spacing dt
    stride = max(1, n_orig // max_snaps)
    sel_files = files[::stride]
    if sel_files[-1] != files[-1]:
        sel_files.append(files[-1])
    dt_sec = 60.0 * stride
    snaps = []
    for cp in sel_files:
        arr = pd.read_csv(cp, nrows=4096).values
        snaps.append((arr[:, 0].astype(np.float64), arr[:, 1].astype(np.float64)))
    return snaps, dt_sec


def load_ims_trajectory(test_name: str, ch_idx: int, max_snaps: int = 120):
    ims_root = ROOT / "data" / "sensor" / "ims"
    # Locate directory containing raw snapshot files (including nested 3rd_test/4th_test/txt)
    cand_roots = [p for p in ims_root.rglob(test_name) if p.is_dir()]
    t_dir = None
    for root_d in cand_roots:
        for d in [root_d] + [sub for sub in root_d.rglob("*") if sub.is_dir()]:
            files = [f for f in d.iterdir() if f.is_file() and not f.name.startswith(".")]
            if len(files) > 50:
                t_dir = d
                break
        if t_dir is not None:
            break
    if t_dir is None:
        return None, 600.0
    files = sorted([f for f in t_dir.iterdir() if f.is_file() and not f.name.startswith(".")], key=lambda p: p.name)
    n_orig = len(files)
    stride = max(1, n_orig // max_snaps)
    sel_files = files[::stride]
    if sel_files[-1] != files[-1]:
        sel_files.append(files[-1])
    dt_sec = 600.0 * stride  # 10-minute IMS acquisition cadence
    snaps = []
    for fp in sel_files:
        arr = pd.read_csv(fp, sep=r"\s+", header=None, nrows=2048).values
        if arr.ndim == 2 and ch_idx < arr.shape[1]:
            w1 = arr[:, ch_idx].astype(np.float64)
            w2 = arr[:, ch_idx + 1].astype(np.float64) if (test_name == "1st_test" and ch_idx + 1 < arr.shape[1]) else None
            snaps.append((w1, w2))
    return snaps, dt_sec


def main():
    t0 = time.perf_counter()
    print("=" * 80)
    print("PHASE 4.2: GROUND-TRUTH RUN-TO-FAILURE RUL BENCHMARK (XJTU-SY & NASA IMS)")
    print("=" * 80)

    eng = VectoGuardEngine(str(ROOT / "models"))
    eng.initialize()
    eng.start()

    results = []

    # XJTU-SY held-out run-to-failure trajectories
    xjtu_targets = [
        ("Bearing1_3", 35.0),
        ("Bearing2_4", 37.5),
        ("Bearing3_4", 40.0),
    ]
    for bn, f_sh in xjtu_targets:
        snaps, dt_s = load_xjtu_trajectory(bn, max_snaps=110)
        if snaps:
            r = run_trajectory(eng, f"XJTU_{bn}", "XJTU-SY", snaps, fs=25600.0, f_shaft=f_sh,
                               dt_seconds=dt_s, bearing_preset="XJTU_LDK_UER204_8_ball")
            results.append(r)
            print(f"  [{r['trajectory']:16s}] life={r['total_life_minutes']:6.0f}m | HI: {r['hi_start_pct']:4.1f}%->{r['hi_end_pct']:4.1f}% | "
                  f"rho={r['hi_spearman_rho']:+.3f} | TTC_preds={r['n_finite_ttc_predictions']:3d} | "
                  f"MAE={r['mae_life_pct']}% life ({r['mae_minutes']}m) | RMSE={r['rmse_life_pct']}% | PHM08={r['phm08_mean_score_pct']}")

    # NASA IMS run-to-failure trajectories (failed bearings: 1st_test B3 ch4 / B4 ch6, 2nd_test B1 ch0, 3rd_test B3 ch2)
    ims_targets = [
        ("1st_test", 4, "IMS_1st_Bearing3_IR"),
        ("2nd_test", 0, "IMS_2nd_Bearing1_OR"),
        ("3rd_test", 2, "IMS_3rd_Bearing3_OR"),
    ]
    for t_name, ch_i, label in ims_targets:
        snaps, dt_s = load_ims_trajectory(t_name, ch_i, max_snaps=110)
        if snaps:
            r = run_trajectory(eng, label, "IMS", snaps, fs=20000.0, f_shaft=33.333,
                               dt_seconds=dt_s, bearing_preset="IMS_Rexnord_ZA2115_16_roller")
            results.append(r)
            print(f"  [{r['trajectory']:16s}] life={r['total_life_minutes']:6.0f}m | HI: {r['hi_start_pct']:4.1f}%->{r['hi_end_pct']:4.1f}% | "
                  f"rho={r['hi_spearman_rho']:+.3f} | TTC_preds={r['n_finite_ttc_predictions']:3d} | "
                  f"MAE={r['mae_life_pct']}% life ({r['mae_minutes']}m) | RMSE={r['rmse_life_pct']}% | PHM08={r['phm08_mean_score_pct']}")

    valid_mae_pct = [r["mae_life_pct"] for r in results if r["mae_life_pct"] is not None]
    valid_rmse_pct = [r["rmse_life_pct"] for r in results if r["rmse_life_pct"] is not None]
    valid_phm = [r["phm08_mean_score_pct"] for r in results if r["phm08_mean_score_pct"] is not None]
    valid_rho = [r["hi_spearman_rho"] for r in results]

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_label": "Log-Linear Theil-Sen RUL Trend (Safeguard S4 Dual-Gated)",
        "n_trajectories": len(results),
        "mean_hi_spearman_rho": round(float(np.mean(valid_rho)), 4) if valid_rho else None,
        "mean_mae_life_pct": round(float(np.mean(valid_mae_pct)), 2) if valid_mae_pct else None,
        "mean_rmse_life_pct": round(float(np.mean(valid_rmse_pct)), 2) if valid_rmse_pct else None,
        "mean_phm08_score_pct": round(float(np.mean(valid_phm)), 4) if valid_phm else None,
        "note": (
            "Evaluated strictly causally using Log-Linear Theil-Sen extrapolation from Safeguard-4 gated "
            "degradation trajectories on unseen bearings. Asymmetric PHM08 score penalizes late (unsafe) "
            "RUL over-estimates exponentially more than early (conservative) estimates."
        ),
        "trajectories": results,
        "wall_time_sec": round(time.perf_counter() - t0, 2),
    }

    out_p = ROOT / "models" / "rul_benchmark.json"
    out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved ground-truth RUL benchmark to {out_p} in {summary['wall_time_sec']}s")
    print(f"Summary: mean Spearman rho={summary['mean_hi_spearman_rho']}, mean MAE={summary['mean_mae_life_pct']}% life, "
          f"mean RMSE={summary['mean_rmse_life_pct']}% life, mean PHM08={summary['mean_phm08_score_pct']}")

    eval_p = ROOT / "models" / "evaluation_report.json"
    ev = json.loads(eval_p.read_text(encoding="utf-8")) if eval_p.exists() else {}
    ev["rul_ground_truth_benchmark"] = summary
    eval_p.write_text(json.dumps(ev, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
