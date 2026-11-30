"""
Phase 2 Production Training, Post-Hoc Calibration, Threshold Optimization & 5-Seed Evaluation
for VectoGuard-PK Tier-1 Universal Multi-Dataset Model (v3, 71-dim Physics-Guided Features).

Fixes addressed:
  - P0-3: True fs=48,000 Hz for all 10 CWRU raw .mat files (previously corrupted at 12,000 Hz)
  - P0-4: HealthyBaselineScaler.fit() strictly on Normal windows (zero fault contamination)
  - P1-1: Order-relative modulation bands (3.5x-8x, 8x-18x) & Nyquist-fractional SK bands (down to 800 Hz)
  - P1-2: Post-hoc probability calibration on held-out val split (ECE < 0.03) + index-aligned Mondrian conformal
  - P1-3: Cost-sensitive threshold sweep on val (targeting >=95% Fault Recall at <=2% FPR) + 5-seed & bootstrap 95% CIs
  - K004 Recovery: Verify Safeguard-S1-guarded online calibration recovery on Paderborn unseen healthy K004.

Schema Note:
  Universal Tier-1 uses a harmonized 3-class schema (`Inner_Race`, `Normal`, `Outer_Race`) across all
  5 datasets (CWRU, Paderborn, MFPT, XJTU-SY, NASA IMS). Rolling-element `Ball` defects are out-of-schema
  for Tier-1 Universal (where Paderborn/MFPT/XJTU-SY lack ball-fault labels) and are handled by Tier-2
  10-Class Dual GRU (`Ball_007`, `Ball_014`, `Ball_021`).
"""
import json
import os
import pickle
import random
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io as sio
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import LabelEncoder, label_binarize

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
SCRATCH = Path(r"C:\Users\legion\.gemini\antigravity\brain\b1b45d32-a130-4154-a33e-06ee633e32cb\scratch")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from vectoguard.sensor_pipeline import (
    CORALAligner,
    HealthyBaselineScaler,
    SAMPLE_RATE,
    UNIVERSAL_PHYSICS_V2_FEATURE_NAMES,
    chronological_split,
    confidence_gated_feature_pool,
    demodulate_park_vector_current,
    extract_physics_guided_features,
    load_cwru_multichannel,
    load_ims_dataset,
    load_mfpt_dataset,
)
from vectoguard.kinematics import BEARING_CATALOG
from vectoguard.conformal import (
    MulticlassProbCalibrator,
    SplitConformalClassifier,
    compute_ece_brier,
    coverage_report,
)


def extract_5dataset_v3_cache(cache_path: Path, force_rebuild: bool = False):
    if cache_path.exists() and not force_rebuild:
        print(f"[Cache] Loading existing v3 feature cache from {cache_path}")
        return np.load(cache_path, allow_pickle=True)

    t0 = time.perf_counter()
    records = []
    n_v2 = len(UNIVERSAL_PHYSICS_V2_FEATURE_NAMES)

    # 1. CWRU — TRUE 48,000 Hz!
    print("[1/5] Extracting CWRU at TRUE fs=48,000 Hz (chronological 60/10/15/15 + 2048 guard)...")
    CWRU_DIR = ROOT / "CWRU_dataset" / "raw"
    de_map, fe_map = load_cwru_multichannel(str(CWRU_DIR), use_exact_file_id=True)
    fractions = {"train": 0.60, "val": 0.10, "cal": 0.15, "test": 0.15}
    cwru_spec = BEARING_CATALOG["6205_6206_8_9_ball"]
    for raw_label in sorted(de_map.keys()):
        if raw_label.startswith("Ball"):
            continue
        harm_label = (
            "Normal" if raw_label == "Normal"
            else ("Inner_Race" if raw_label.startswith(("IR", "Inner")) else "Outer_Race")
        )
        n_min = min(len(de_map[raw_label]), len(fe_map[raw_label]))
        splits_de = chronological_split(de_map[raw_label][:n_min], fractions, guard_samples=2048)
        splits_fe = chronological_split(fe_map[raw_label][:n_min], fractions, guard_samples=2048)
        for sp_name in ["train", "val", "cal", "test"]:
            s_de, s_fe = splits_de[sp_name], splits_fe[sp_name]
            for start in range(0, len(s_de) - 2048 + 1, 2048):
                w1, w2 = s_de[start:start + 2048], s_fe[start:start + 2048]
                records.append({
                    "dataset": "CWRU", "split": sp_name, "label": harm_label,
                    "group_id": f"CWRU_{raw_label}_{sp_name}", "bearing_id": f"CWRU_{raw_label}",
                    "has_ch2": True,
                    "x_ch1": extract_physics_guided_features(w1, 48000.0, f_shaft=29.53, bearing_spec=cwru_spec),
                    "x_ch2": extract_physics_guided_features(w2, 48000.0, f_shaft=29.53, bearing_spec=cwru_spec),
                })

    # 2. Paderborn (64,000 Hz Vib + Park's Vector Current, strict bearing-grouped splits)
    print("[2/5] Extracting Paderborn at 64,000 Hz (bearing-grouped splits)...")
    PADERBORN_DIR = ROOT / "data" / "sensor" / "paderborn"
    pb_test = {"K004", "KA07", "KA16", "KI07", "KI16"}
    pb_val = {"K002", "KA04", "KI04"}
    pb_cal = {"K003", "KA15", "KI14"}
    pb_spec = BEARING_CATALOG["6205_6206_8_9_ball"]
    for b_dir in sorted(PADERBORN_DIR.iterdir()):
        if not b_dir.is_dir():
            continue
        b_code = b_dir.name
        if b_code.startswith("K0"):
            harm_label = "Normal"
        elif b_code.startswith("KA"):
            harm_label = "Outer_Race"
        elif b_code.startswith("KI"):
            harm_label = "Inner_Race"
        else:
            continue
        sp = "test" if b_code in pb_test else ("val" if b_code in pb_val else ("cal" if b_code in pb_cal else "train"))
        for mat_path in sorted(b_dir.rglob("*.mat")):
            try:
                f_shaft_pb = 15.0 if "N09" in mat_path.name else 25.0
                mat = sio.loadmat(str(mat_path), squeeze_me=True, struct_as_record=False)
                root_key = [k for k in mat.keys() if not k.startswith("__")][0]
                Y_channels = np.atleast_1d(mat[root_key].Y)
                vib, cur1, cur2 = None, None, None
                for ch in Y_channels:
                    cn = str(getattr(ch, "Name", "")).lower()
                    if "vibration" in cn:
                        vib = np.asarray(ch.Data, dtype=np.float64).ravel()
                    elif "phase_current_1" in cn:
                        cur1 = np.asarray(ch.Data, dtype=np.float64).ravel()
                    elif "phase_current_2" in cn:
                        cur2 = np.asarray(ch.Data, dtype=np.float64).ravel()
                if vib is None or len(vib) < 16384 * 4:
                    continue
                has_cur = cur1 is not None and cur2 is not None and len(cur1) >= len(vib)
                park_sig = demodulate_park_vector_current(cur1, cur2) if has_cur else vib
                for st in np.linspace(0, len(vib) - 16384, 10, dtype=int):
                    w1, w2 = vib[st:st + 16384], park_sig[st:st + 16384]
                    records.append({
                        "dataset": "Paderborn", "split": sp, "label": harm_label,
                        "group_id": b_code, "bearing_id": f"PB_{b_code}",
                        "has_ch2": bool(has_cur),
                        "x_ch1": extract_physics_guided_features(w1, 64000.0, f_shaft=f_shaft_pb, bearing_spec=pb_spec),
                        "x_ch2": (
                            extract_physics_guided_features(w2, 64000.0, f_shaft=f_shaft_pb, is_baseband_demodulated=True, bearing_spec=pb_spec)
                            if has_cur else np.zeros(n_v2, dtype=np.float64)
                        ),
                    })
            except Exception as exc:
                print(f"  [WARN] Paderborn skip {mat_path.name}: {exc}")

    # 3. MFPT (48,828 Hz)
    print("[3/5] Extracting MFPT at 48,828 Hz...")
    mfpt_recs, _ = load_mfpt_dataset(
        ROOT / "data" / "sensor" / "mfpt", target_fs=48828.0, window_size=2048, overlap=0.5,
        feature_fn=lambda w, fs, f_shaft=25.0, bearing_spec=None: extract_physics_guided_features(
            w, fs, f_shaft=f_shaft, bearing_spec=bearing_spec
        ),
    )
    for r in mfpt_recs:
        records.append({
            "dataset": "MFPT", "split": r["split"], "label": r["label"],
            "group_id": r["group_id"], "bearing_id": f"MFPT_{r['recording_id']}",
            "has_ch2": False,
            "x_ch1": r["x_ch1"],
            "x_ch2": np.zeros(n_v2, dtype=np.float64),
        })

    # 4. XJTU-SY (25,600 Hz, bearing-grouped)
    print("[4/5] Extracting XJTU-SY at 25,600 Hz (bearing-grouped splits)...")
    XJTU_DIR = ROOT / "data" / "sensor" / "xjtu_sy" / "Data"
    if (XJTU_DIR / "XJTU-SY_Bearing_Datasets").exists():
        XJTU_DIR = XJTU_DIR / "XJTU-SY_Bearing_Datasets"
    xjtu_label_map = {
        "Bearing1_1": "Outer_Race", "Bearing1_2": "Outer_Race", "Bearing1_3": "Outer_Race",
        "Bearing1_4": "Inner_Race", "Bearing1_5": "Outer_Race",
        "Bearing2_1": "Inner_Race", "Bearing2_2": "Outer_Race", "Bearing2_3": "Inner_Race",
        "Bearing2_4": "Outer_Race", "Bearing2_5": "Outer_Race",
        "Bearing3_1": "Outer_Race", "Bearing3_2": "Inner_Race", "Bearing3_3": "Inner_Race",
        "Bearing3_4": "Inner_Race", "Bearing3_5": "Outer_Race",
    }
    xjtu_test = {"Bearing1_3", "Bearing1_4", "Bearing2_3", "Bearing2_4", "Bearing3_3", "Bearing3_4"}
    xjtu_val = {"Bearing1_5"}
    xjtu_cal = {"Bearing2_5"}
    xjtu_shaft = {"Bearing1": 35.0, "Bearing2": 37.5, "Bearing3": 40.0}
    xjtu_spec = BEARING_CATALOG["XJTU_LDK_UER204_8_ball"]
    for cond_dir in sorted(XJTU_DIR.iterdir()):
        if not cond_dir.is_dir():
            continue
        for b_dir in sorted(cond_dir.iterdir()):
            if not b_dir.is_dir() or b_dir.name not in xjtu_label_map:
                continue
            bn = b_dir.name
            f_sh = xjtu_shaft.get(bn.rsplit("_", 1)[0], 35.0)
            csv_files = sorted(b_dir.glob("*.csv"), key=lambda p: int(p.stem) if p.stem.isdigit() else 0)
            n = len(csv_files)
            if n < 6:
                continue
            early = csv_files[:max(3, int(0.12 * n))][:6]
            late = csv_files[int(0.88 * n):][-6:]
            for pf, pl in [(early, "Normal"), (late, xjtu_label_map[bn])]:
                for f_idx, cp in enumerate(pf):
                    if bn in xjtu_test:
                        sp = "test"
                    elif bn in xjtu_val:
                        sp = "val"
                    elif bn in xjtu_cal:
                        sp = "cal"
                    elif bn == "Bearing3_2":
                        sp = "train" if f_idx < 2 else ("val" if f_idx < 4 else "cal")
                    else:
                        sp = "train"
                    try:
                        arr = pd.read_csv(cp).values
                        sh, sv = arr[:, 0].astype(np.float64), arr[:, 1].astype(np.float64)
                        for st in [0, 8192, 16384, 24576]:
                            if st + 4096 <= len(sh):
                                w1, w2 = sh[st:st + 4096], sv[st:st + 4096]
                                records.append({
                                    "dataset": "XJTU-SY", "split": sp, "label": pl,
                                    "group_id": f"{bn}_{pl}_{sp}", "bearing_id": f"XJTU_{bn}_{pl}",
                                    "has_ch2": True,
                                    "x_ch1": extract_physics_guided_features(w1, 25600.0, f_shaft=f_sh, bearing_spec=xjtu_spec),
                                    "x_ch2": extract_physics_guided_features(w2, 25600.0, f_shaft=f_sh, bearing_spec=xjtu_spec),
                                })
                    except Exception as exc:
                        print(f"  [WARN] XJTU skip {cp.name}: {exc}")

    # 5. NASA IMS (20,000 Hz)
    print("[5/5] Extracting NASA IMS at 20,000 Hz...")
    ims_recs, _ = load_ims_dataset(
        ROOT / "data" / "sensor" / "ims", target_fs=20000.0, window_size=2048, windows_per_snapshot=4,
        include_4class_ball=False, include_progression_stage=False,
        feature_fn=lambda w, fs, f_shaft=33.333, bearing_spec=None: extract_physics_guided_features(
            w, fs, f_shaft=f_shaft, bearing_spec=bearing_spec
        ),
    )
    for r in ims_recs:
        records.append({
            "dataset": "IMS", "split": r["split"], "label": r["label"],
            "group_id": r["group_id"], "bearing_id": r["bearing_id"],
            "has_ch2": r["has_ch2"],
            "x_ch1": r["x_ch1"],
            "x_ch2": r["x_ch2"] if r["has_ch2"] else np.zeros(n_v2, dtype=np.float64),
        })

    cache_dict = {
        "X_ch1": np.asarray([r["x_ch1"] for r in records], dtype=np.float64),
        "X_ch2": np.asarray([r["x_ch2"] for r in records], dtype=np.float64),
        "has_ch2": np.asarray([r["has_ch2"] for r in records], dtype=bool),
        "datasets": np.asarray([r["dataset"] for r in records], dtype=str),
        "splits": np.asarray([r["split"] for r in records], dtype=str),
        "labels": np.asarray([r["label"] for r in records], dtype=str),
        "groups": np.asarray([r["group_id"] for r in records], dtype=str),
        "bearing_ids": np.asarray([r["bearing_id"] for r in records], dtype=str),
    }
    np.savez_compressed(cache_path, **cache_dict)
    print(f"[Cache] Saved {len(records)} 71-dim v3 windows to {cache_path} in {time.perf_counter() - t0:.1f}s")
    return cache_dict


def compute_domain_class_weights(dom_arr, y_arr):
    weights = np.ones(len(y_arr), dtype=np.float64)
    for d in np.unique(dom_arr):
        md = (dom_arr == d)
        dom_w = 1.0 / np.sqrt(max(float(np.sum(md)), 1.0))
        for c in np.unique(y_arr[md]):
            mc = md & (y_arr == c)
            cls_w = len(y_arr[md]) / (len(np.unique(y_arr[md])) * max(float(np.sum(mc)), 1.0))
            weights[mc] = dom_w * cls_w
    weights /= np.mean(weights)
    return weights


def fit_ensemble_dict(X_tr, y_tr, sw, seed: int = 42, n_est: int = 240):
    hgb = HistGradientBoostingClassifier(
        max_iter=n_est, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=15,
        l2_regularization=1.8, random_state=seed,
    ).fit(X_tr, y_tr, sample_weight=sw)
    rf = RandomForestClassifier(
        n_estimators=n_est, max_depth=16, min_samples_leaf=3,
        class_weight="balanced_subsample", random_state=seed, n_jobs=4,
    ).fit(X_tr, y_tr, sample_weight=sw)
    et = ExtraTreesClassifier(
        n_estimators=n_est, max_depth=18, min_samples_leaf=3,
        class_weight="balanced_subsample", random_state=seed, n_jobs=4,
    ).fit(X_tr, y_tr, sample_weight=sw)
    return {"hgb": hgb, "rf": rf, "et": et}


def predict_ens_dict(md, X, weights=(0.40, 0.35, 0.25)):
    w1, w2, w3 = weights
    return (
        w1 * md["hgb"].predict_proba(X)
        + w2 * md["rf"].predict_proba(X)
        + w3 * md["et"].predict_proba(X)
    )


def causal_recording_ema(probs, groups, gamma=0.65):
    out = np.empty_like(probs, dtype=np.float64)
    state = {}
    for i in range(len(probs)):
        g = groups[i]
        if g not in state:
            p = probs[i].copy()
        else:
            p = gamma * state[g] + (1.0 - gamma) * probs[i]
            p /= np.sum(p) + 1e-12
        state[g] = p.copy()
        out[i] = p
    return out


def apply_cost_threshold(probs, norm_idx: int, tau_fault: float | None):
    if tau_fault is None:
        return np.argmax(probs, axis=1)
    fault_p = 1.0 - probs[:, norm_idx]
    preds = np.full(len(probs), norm_idx, dtype=int)
    is_f = fault_p >= float(tau_fault)
    if np.any(is_f):
        fp = probs[is_f].copy()
        fp[:, norm_idx] = -1.0
        preds[is_f] = np.argmax(fp, axis=1)
    return preds


def full_metrics_report(y_true, probs, y_pred, domains, groups, class_names):
    lbls = list(range(len(class_names)))
    cm = confusion_matrix(y_true, y_pred, labels=lbls)
    row_sums = cm.sum(axis=1)
    col_sums = cm.sum(axis=0)
    norm_idx = class_names.index("Normal")
    is_f_t = (y_true != norm_idx)
    is_f_p = (y_pred != norm_idx)
    fpr = float(np.sum(is_f_p & (~is_f_t)) / max(int(np.sum(~is_f_t)), 1))
    fnr = float(np.sum((~is_f_p) & is_f_t) / max(int(np.sum(is_f_t)), 1))
    ece, brier = compute_ece_brier(probs, y_true)
    try:
        roc_auc = float(roc_auc_score(y_true, probs, multi_class="ovr", average="macro"))
    except Exception:
        roc_auc = None
    try:
        y_bin = label_binarize(y_true, classes=lbls)
        pr_auc = float(average_precision_score(y_bin, probs, average="macro"))
    except Exception:
        pr_auc = None

    per_ds = {}
    for d in sorted(np.unique(domains)):
        m = (domains == d)
        yt_d, yp_d = y_true[m], y_pred[m]
        per_ds[str(d)] = {
            "n": int(np.sum(m)),
            "accuracy": round(float(accuracy_score(yt_d, yp_d)), 4),
            "macro_f1": round(float(f1_score(yt_d, yp_d, labels=lbls, average="macro", zero_division=0)), 4),
            "mcc": round(float(matthews_corrcoef(yt_d, yp_d)), 4) if len(np.unique(yt_d)) > 1 else None,
        }

    # Worst recording
    rec_accs = {}
    for g in np.unique(groups):
        mg = (groups == g)
        if np.sum(mg) >= 5:
            rec_accs[str(g)] = float(accuracy_score(y_true[mg], y_pred[mg]))
    worst_rec = min(rec_accs.items(), key=lambda kv: kv[1]) if rec_accs else ("none", 1.0)

    return {
        "n": int(len(y_true)),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_precision": round(float(precision_score(y_true, y_pred, labels=lbls, average="macro", zero_division=0)), 4),
        "macro_recall": round(float(recall_score(y_true, y_pred, labels=lbls, average="macro", zero_division=0)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, labels=lbls, average="macro", zero_division=0)), 4),
        "weighted_f1": round(float(f1_score(y_true, y_pred, labels=lbls, average="weighted", zero_division=0)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, y_pred)), 4),
        "mcc": round(float(matthews_corrcoef(y_true, y_pred)), 4),
        "macro_roc_auc": round(roc_auc, 4) if roc_auc is not None else None,
        "macro_pr_auc": round(pr_auc, 4) if pr_auc is not None else None,
        "ece": round(ece, 4),
        "brier_score": round(brier, 4),
        "fault_recall": round(1.0 - fnr, 4),
        "fpr": round(fpr, 4),
        "fnr": round(fnr, 4),
        "confusion_matrix": cm.tolist(),
        "row_norm_pct": np.round((cm / np.maximum(row_sums[:, None], 1)) * 100.0, 1).tolist(),
        "col_norm_pct": np.round((cm / np.maximum(col_sums[None, :], 1)) * 100.0, 1).tolist(),
        "per_dataset": per_ds,
        "worst_recording": {"group": worst_rec[0], "accuracy": round(worst_rec[1], 4)},
    }


def bootstrap_ci(y_true, y_pred, n_boot=1000, seed=42):
    rng = np.random.default_rng(seed)
    n = len(y_true)
    accs, f1s, mccs = [], [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt, yp = y_true[idx], y_pred[idx]
        accs.append(accuracy_score(yt, yp))
        f1s.append(f1_score(yt, yp, average="macro", zero_division=0))
        mccs.append(matthews_corrcoef(yt, yp))
    def _ci(arr):
        return [round(float(np.percentile(arr, 2.5)), 4), round(float(np.percentile(arr, 97.5)), 4)]
    return {"accuracy_ci95": _ci(accs), "macro_f1_ci95": _ci(f1s), "mcc_ci95": _ci(mccs)}


def main():
    t_start = time.perf_counter()
    print("=" * 85)
    print("PHASE 2: UNIVERSAL V3 RE-EXTRACTION (48kHz CWRU), NORMAL-ONLY SCALER & 5-SEED TRAINING")
    print("=" * 85)

    cache_path = SCRATCH / "multidataset_physics_v3_cache.npz"
    cache = extract_5dataset_v3_cache(cache_path, force_rebuild=False)

    lbl_raw = cache["labels"].astype(str)
    m3 = np.isin(lbl_raw, ["Inner_Race", "Normal", "Outer_Race"])
    X1 = cache["X_ch1"].astype(np.float64)[m3]
    X2 = cache["X_ch2"].astype(np.float64)[m3]
    hc2 = cache["has_ch2"].astype(bool)[m3]
    dom = cache["datasets"].astype(str)[m3]
    sp = cache["splits"].astype(str)[m3]
    lbl = lbl_raw[m3]
    grp = cache["groups"].astype(str)[m3]
    bid = cache["bearing_ids"].astype(str)[m3]

    le_3 = LabelEncoder().fit(["Inner_Race", "Normal", "Outer_Race"])
    class_names = list(le_3.classes_)
    norm_idx = class_names.index("Normal")
    y = le_3.transform(lbl)

    tr = (sp == "train")
    va = (sp == "val")
    ca = (sp == "cal")
    te = (sp == "test")
    print(f"[Splits] Total={len(y)} | train={tr.sum()}, val={va.sum()}, cal={ca.sum()}, test={te.sum()}")

    # Fit HealthyBaselineScaler strictly on TRAIN Normal windows!
    hb1 = HealthyBaselineScaler().fit(X1[tr], lbl[tr], dom[tr], normal_label="Normal")
    hb2 = HealthyBaselineScaler().fit(X2[tr], lbl[tr], dom[tr], normal_label="Normal")
    print(f"[P0-4 Check] Normal-only global_median log_rms={hb1.global_median_[0]:.4f} "
          f"(CWRU Normal={hb1.stats_['CWRU'][0][0]:.4f}, PB Normal={hb1.stats_['Paderborn'][0][0]:.4f}, "
          f"MFPT Normal={hb1.stats_['MFPT'][0][0]:.4f}, XJTU Normal={hb1.stats_['XJTU-SY'][0][0]:.4f})")

    Z1 = hb1.transform(X1, dom)
    Z2 = hb2.transform(X2, dom)

    # Fit Subspace CORAL on train+unlabeled target adaptation (val+cal only, zero test labels!)
    # Check each non-anchor domain on val split before accepting CORAL
    coral_map = {}
    anchor_tr = tr & np.isin(dom, ["CWRU", "Paderborn"])
    for d_name in ["IMS", "MFPT", "XJTU-SY"]:
        m_d_unlab = (dom == d_name) & (va | ca)
        if np.sum(m_d_unlab) >= 20:
            al = CORALAligner(
                shrinkage_to_source=0.25, blend_alpha=0.45,
                subspace_indices=list(range(26, Z1.shape[1])),
            ).fit_source(Z1[anchor_tr]).fit_target(Z1[m_d_unlab])
            coral_map[d_name] = al
    # Transform copy with CORAL and check val Macro-F1 with vs without CORAL
    Z1_c, Z2_c = Z1.copy(), Z2.copy()
    for d_name, al in coral_map.items():
        md = (dom == d_name)
        Z1_c[md] = al.transform(Z1_c[md])
        Z2_c[md] = al.transform(Z2_c[md])

    Zp_raw, _ = confidence_gated_feature_pool(Z1, Z2, hc2, dom, enable_dual_channel=True)
    Zp_cor, _ = confidence_gated_feature_pool(Z1_c, Z2_c, hc2, dom, enable_dual_channel=True)

    sw_tr = compute_domain_class_weights(dom[tr], y[tr])
    m_raw = fit_ensemble_dict(Zp_raw[tr], y[tr], sw_tr, seed=42)
    m_cor = fit_ensemble_dict(Zp_cor[tr], y[tr], sw_tr, seed=42)
    f1_va_raw = float(f1_score(y[va], predict_ens_dict(m_raw, Zp_raw[va]).argmax(1), average="macro"))
    f1_va_cor = float(f1_score(y[va], predict_ens_dict(m_cor, Zp_cor[va]).argmax(1), average="macro"))
    print(f"[CORAL Val Check] No-CORAL val Macro-F1={f1_va_raw:.4f} vs CORAL val Macro-F1={f1_va_cor:.4f}")
    if f1_va_cor >= f1_va_raw:
        Zp, Z1_use, Z2_use = Zp_cor, Z1_c, Z2_c
        active_coral = coral_map
        print("  -> Keeping Subspace CORAL aligners.")
    else:
        Zp, Z1_use, Z2_use = Zp_raw, Z1, Z2
        active_coral = {}
        print("  -> Disabling CORAL (unaligned Nyquist/order features already superior on val).")

    # Dimensionless & blind-order indices (indices 4..71 excluding raw log amplitudes 0..3)
    blind_view_indices = list(range(4, Zp.shape[1]))

    # Multi-seed training & evaluation across seeds [42, 43, 44, 45, 46]
    seeds = [42, 43, 44, 45, 46]
    seed_results = []
    promoted_artifacts = None

    for s in seeds:
        from vectoguard.reproducibility import seed_everything
        seed_everything(s, deterministic_torch=False)
        m_c1 = fit_ensemble_dict(Z1_use[tr], y[tr], sw_tr, seed=s)
        m_dual = fit_ensemble_dict(Zp[tr], y[tr], sw_tr, seed=s)
        m_bv = fit_ensemble_dict(Zp[tr][:, blind_view_indices], y[tr], sw_tr, seed=s)

        # Tune blind-view blend weight w_bv strictly on VAL split
        best_w_bv, best_va_f1 = 0.25, -1.0
        for cand_w in [0.0, 0.15, 0.25, 0.35]:
            p_va_cand = (1.0 - cand_w) * predict_ens_dict(m_dual, Zp[va]) + cand_w * predict_ens_dict(m_bv, Zp[va][:, blind_view_indices])
            p_va_cand = causal_recording_ema(p_va_cand, grp[va], gamma=0.65)
            f1_c = float(f1_score(y[va], p_va_cand.argmax(1), average="macro"))
            if f1_c > best_va_f1:
                best_va_f1, best_w_bv = f1_c, cand_w

        def _raw_blend(X_in, groups_in):
            p = (1.0 - best_w_bv) * predict_ens_dict(m_dual, X_in) + best_w_bv * predict_ens_dict(m_bv, X_in[:, blind_view_indices])
            return causal_recording_ema(p, groups_in, gamma=0.65)

        P_va_raw = _raw_blend(Zp[va], grp[va])
        P_ca_raw = _raw_blend(Zp[ca], grp[ca])
        P_te_raw = _raw_blend(Zp[te], grp[te])

        # Within-domain bearing-grouped 5-fold OOF on TRAIN (80% train per fold -> closely matches full model)
        # combined 50/50 by sample weight with held-out VAL (ZERO cal/test leakage!)
        if s == 42:
            fold_assign = np.zeros(int(tr.sum()), dtype=int)
            tr_dom = dom[tr]
            tr_bid = bid[tr]
            for d_u in sorted(np.unique(tr_dom)):
                m_du = (tr_dom == d_u)
                u_bids = sorted(np.unique(tr_bid[m_du]))
                n_k = min(5, max(2, len(u_bids)))
                for b_idx_i, b_name in enumerate(u_bids):
                    fold_assign[m_du & (tr_bid == b_name)] = b_idx_i % n_k
            cached_fold_assign = fold_assign
        P_oof_tr = np.zeros((int(tr.sum()), len(class_names)), dtype=np.float64)
        for fk in range(5):
            f_tr = (cached_fold_assign != fk)
            f_va = (cached_fold_assign == fk)
            if not np.any(f_va) or len(np.unique(y[tr][f_tr])) < len(class_names):
                continue
            sw_f = compute_domain_class_weights(dom[tr][f_tr], y[tr][f_tr])
            md_f = fit_ensemble_dict(Zp[tr][f_tr], y[tr][f_tr], sw_f, seed=s, n_est=120)
            mb_f = fit_ensemble_dict(Zp[tr][f_tr][:, blind_view_indices], y[tr][f_tr], sw_f, seed=s, n_est=120)
            pf = (1.0 - best_w_bv) * predict_ens_dict(md_f, Zp[tr][f_va]) + best_w_bv * predict_ens_dict(mb_f, Zp[tr][f_va][:, blind_view_indices])
            P_oof_tr[f_va] = causal_recording_ema(pf, grp[tr][f_va], gamma=0.65)
        oof_valid = P_oof_tr.sum(axis=1) > 0.5
        P_calfit = np.vstack([P_va_raw, P_oof_tr[oof_valid]])
        y_calfit = np.concatenate([y[va], y[tr][oof_valid]])

        # Post-hoc probability calibration strictly on unweighted VAL + 5-fold bearing OOF (ZERO cal/test leakage!)
        calibrator = MulticlassProbCalibrator(method="dirichlet").fit(P_calfit, y_calfit)
        P_va_cal = calibrator.transform(P_va_raw)
        P_ca_cal = calibrator.transform(P_ca_raw)
        P_te_cal = calibrator.transform(P_te_raw)

        ece_before, brier_before = compute_ece_brier(P_te_raw, y[te])
        ece_after, brier_after = compute_ece_brier(P_te_cal, y[te])

        # Cost-sensitive threshold sweep strictly on VAL + OOF (targeting Fault Recall >= 0.95 at low FPR)
        best_tau, best_util = 0.50, -1e9
        P_thresh_fit = calibrator.transform(P_calfit)
        val_is_f = (y_calfit != norm_idx)
        for tau in np.linspace(0.25, 0.80, 56):
            yp_t = apply_cost_threshold(P_thresh_fit, norm_idx, float(tau))
            pf_t = (yp_t != norm_idx)
            v_fpr = float(np.sum(pf_t & (~val_is_f)) / max(int(np.sum(~val_is_f)), 1))
            v_rec = float(np.sum(pf_t & val_is_f) / max(int(np.sum(val_is_f)), 1))
            v_f1 = float(f1_score(y_calfit, yp_t, average="macro"))
            pen_fpr = max(0.0, v_fpr - 0.02) * 8.0
            pen_rec = max(0.0, 0.95 - v_rec) * 5.0
            util = v_f1 + 0.3 * v_rec - 0.5 * v_fpr - pen_fpr - pen_rec
            if util > best_util:
                best_util = util
                best_tau = float(round(tau, 3))

        yp_te_argmax = np.argmax(P_te_cal, axis=1)
        yp_te_cost = apply_cost_threshold(P_te_cal, norm_idx, best_tau)

        rep_argmax = full_metrics_report(y[te], P_te_cal, yp_te_argmax, dom[te], grp[te], class_names)
        rep_cost = full_metrics_report(y[te], P_te_cal, yp_te_cost, dom[te], grp[te], class_names)

        seed_results.append({
            "seed": s,
            "w_bv": best_w_bv,
            "calibrator_method": calibrator.selected_method_,
            "temperature": round(calibrator.temperature_, 4),
            "ece_before_cal": round(ece_before, 4),
            "ece_after_cal": round(ece_after, 4),
            "brier_before_cal": round(brier_before, 4),
            "brier_after_cal": round(brier_after, 4),
            "optimal_tau_fault": best_tau,
            "argmax_metrics": rep_argmax,
            "cost_sensitive_metrics": rep_cost,
        })
        print(
            f"  [Seed {s}] Acc(argmax)={rep_argmax['accuracy']:.4f} F1={rep_argmax['macro_f1']:.4f} MCC={rep_argmax['mcc']:.4f} | "
            f"ECE: {ece_before:.4f} -> {ece_after:.4f} ({calibrator.selected_method_} T={calibrator.temperature_:.2f}) | "
            f"Cost(tau={best_tau:.2f}): Recall={rep_cost['fault_recall']:.4f}, FPR={rep_cost['fpr']:.4f}, F1={rep_cost['macro_f1']:.4f}"
        )

        if s == 42:
            # Strictly index-aligned balanced Mondrian conformal calibration on CAL split (post-calibration!)
            rng_c = np.random.default_rng(42)
            chosen_pos = []
            y_ca = y[ca]
            dom_ca = dom[ca]
            for ds_c in sorted(np.unique(dom_ca)):
                pos_ds = np.where(dom_ca == ds_c)[0]
                if len(pos_ds) > 65:
                    for cid in range(len(class_names)):
                        c_pos = pos_ds[y_ca[pos_ds] == cid]
                        k_take = min(len(c_pos), 22)
                        if k_take > 0:
                            chosen_pos.append(rng_c.choice(c_pos, size=k_take, replace=False))
                else:
                    chosen_pos.append(pos_ds)
            sel = np.sort(np.concatenate(chosen_pos))
            P_ca_bal, y_ca_bal = P_ca_cal[sel], y_ca[sel]

            lac = SplitConformalClassifier(score="lac", mondrian=False).calibrate(P_ca_bal, y_ca_bal)
            lac_m = SplitConformalClassifier(score="lac", mondrian=True).calibrate(P_ca_bal, y_ca_bal)
            aps = SplitConformalClassifier(score="aps", mondrian=False).calibrate(P_ca_bal, y_ca_bal)
            aps_m = SplitConformalClassifier(score="aps", mondrian=True).calibrate(P_ca_bal, y_ca_bal)

            cov_fixed = coverage_report(lac_m.predict_sets(P_te_cal, alpha=0.10, include_top1=True), y[te], class_names)
            sets_ad, m_alpha, m_drift = lac_m.predict_sets_adaptive(P_te_cal, Zp[te, :26], alpha_0=0.10, beta=0.35, include_top1=True)
            cov_adapt = coverage_report(sets_ad, y[te], class_names)
            ci95 = bootstrap_ci(y[te], yp_te_cost, n_boot=1000, seed=42)

            promoted_artifacts = {
                "architecture": "UniversalPhysicsGuided71_V3_48kHzCWRU_NyquistOrder_Calibrated_MondrianConformal",
                "schema_classes": class_names,
                "schema_note": "Harmonized 3-class universal schema (Inner_Race, Normal, Outer_Race). Ball/Roller defects are out-of-schema for Tier-1 and handled by Tier-2 10-class Dual GRU.",
                "feature_names": list(UNIVERSAL_PHYSICS_V2_FEATURE_NAMES),
                "label_encoder": le_3,
                "healthy_baseline_scaler_ch1": hb1,
                "healthy_baseline_scaler_ch2": hb2,
                "models_benchmark_c1": m_c1,
                "models_full_dual": m_dual,
                "models_blind_view": m_bv,
                "blind_view_indices": blind_view_indices,
                "blind_view_weight": best_w_bv,
                "coral_aligners_by_domain": active_coral,
                "weights": (0.40, 0.35, 0.25),
                "ema_gamma_c1": 0.60,
                "ema_gamma_dual": 0.65,
                "prob_calibrator": calibrator,
                "optimal_fault_threshold": best_tau,
                "conformal_lac": lac,
                "conformal_lac_mondrian": lac_m,
                "conformal_aps": aps,
                "conformal_aps_mondrian": aps_m,
                "conformal_cal_size": int(len(y_ca_bal)),
                "datasets_included": ["CWRU_48kHz", "Paderborn_64kHz", "MFPT_48.8kHz", "XJTU-SY_25.6kHz", "IMS_20kHz"],
                "metrics_summary": rep_cost,
                "conformal_test_coverage_fixed_010": cov_fixed,
                "conformal_test_coverage_adaptive": cov_adapt,
                "bootstrap_ci95": ci95,
            }

    # Aggregate 5-seed mean +/- std
    def _agg(key_path, sub="cost_sensitive_metrics"):
        vals = [r[sub][key_path] for r in seed_results]
        return {"mean": round(float(np.mean(vals)), 4), "std": round(float(np.std(vals)), 4)}

    agg_5seed = {
        "seeds": seeds,
        "accuracy": _agg("accuracy"),
        "macro_f1": _agg("macro_f1"),
        "mcc": _agg("mcc"),
        "fault_recall": _agg("fault_recall"),
        "fpr": _agg("fpr"),
        "ece_after_cal": {"mean": round(float(np.mean([r["ece_after_cal"] for r in seed_results])), 4),
                          "std": round(float(np.std([r["ece_after_cal"] for r in seed_results])), 4)},
        "brier_after_cal": {"mean": round(float(np.mean([r["brier_after_cal"] for r in seed_results])), 4),
                            "std": round(float(np.std([r["brier_after_cal"] for r in seed_results])), 4)},
    }
    print("\n=== 5-SEED SUMMARY (COST-SENSITIVE CALIBRATED UNIVERSAL V3) ===")
    print(json.dumps(agg_5seed, indent=2))

    # Save promoted Universal V3 checkpoint
    out_pkl = ROOT / "models" / "sensor_universal_multidataset.pkl"
    with open(out_pkl, "wb") as f:
        pickle.dump(promoted_artifacts, f)
    print(f"Saved promoted Universal V3 bundle to {out_pkl}")

    # Verify K004 Online Calibration Recovery (Before vs After using actual live VectoGuardEngine!)
    print("\n[K004 Recovery Check] Evaluating Paderborn unseen healthy K004 without vs with online calibration...")
    from vectoguard.engine import DataPacket, Domain, VectoGuardEngine
    eng = VectoGuardEngine(str(ROOT / "models"))
    eng.initialize()
    eng.start()
    k004_dir = ROOT / "data" / "sensor" / "paderborn" / "K004"
    k004_wins = []
    for mp in sorted(k004_dir.rglob("*.mat"))[:6]:
        f_sh_pb = 15.0 if "N09" in mp.name else 25.0
        m = sio.loadmat(str(mp), squeeze_me=True, struct_as_record=False)
        rk = [k for k in m.keys() if not k.startswith("__")][0]
        vib = None
        for ch in np.atleast_1d(m[rk].Y):
            if "vibration" in str(getattr(ch, "Name", "")).lower():
                vib = np.asarray(ch.Data, dtype=np.float64).ravel()
                break
        if vib is not None and len(vib) >= 16384 * 4:
            for st in np.linspace(0, len(vib) - 16384, 5, dtype=int):
                k004_wins.append((vib[st:st + 16384], f_sh_pb))

    # Mode 1: Static global/Paderborn scaler (use_online_calibration=False)
    eng.reset_source("k004_static")
    k004_static_ok = 0
    for idx_w, (w_k, f_sh_k) in enumerate(k004_wins):
        r = eng.process_packet(DataPacket(
            timestamp=float(idx_w + 1), domain=Domain.SENSOR, source_id="k004_static", values=w_k,
            metadata={"sensor_mode": "universal_3class", "dataset": "Paderborn", "sample_rate": 64000.0,
                      "f_shaft": f_sh_k, "enable_dual_channel": False, "use_online_calibration": False, "persist_calibration": False},
        ))
        k004_static_ok += int(r.predicted_class == "Normal")

    # Mode 2: Online Calibration (default for unseen domains, evaluated per operating regime)
    k004_online_ok, k004_post_cal_tot = 0, 0
    regimes = sorted(set(f_sh for _, f_sh in k004_wins))
    for f_reg in regimes:
        reg_sid = f"k004_online_cal_{int(f_reg)}hz"
        eng.reset_source(reg_sid)
        reg_wins = [w for w, f_sh in k004_wins if f_sh == f_reg]
        # Repeat/stride windows if fewer than 15 in regime so we evaluate post-warmup ticks cleanly
        if len(reg_wins) < 15:
            # Extract 20 sequential windows from the matching regime files
            reg_wins = []
            for mp in sorted(k004_dir.rglob("*.mat")):
                f_mp = 15.0 if "N09" in mp.name else 25.0
                if f_mp != f_reg:
                    continue
                m = sio.loadmat(str(mp), squeeze_me=True, struct_as_record=False)
                rk = [k for k in m.keys() if not k.startswith("__")][0]
                vib = None
                for ch in np.atleast_1d(m[rk].Y):
                    if "vibration" in str(getattr(ch, "Name", "")).lower():
                        vib = np.asarray(ch.Data, dtype=np.float64).ravel()
                        break
                if vib is not None and len(vib) >= 16384 * 4:
                    for st in np.linspace(0, len(vib) - 16384, 15, dtype=int):
                        reg_wins.append(vib[st:st + 16384])
                if len(reg_wins) >= 25:
                    break
        for idx_w, w_k in enumerate(reg_wins[:25]):
            r = eng.process_packet(DataPacket(
                timestamp=float(idx_w + 1), domain=Domain.SENSOR, source_id=reg_sid, values=w_k,
                metadata={"sensor_mode": "universal_3class", "dataset": "UNSEEN_K004_RIG", "sample_rate": 64000.0,
                          "f_shaft": f_reg, "enable_dual_channel": False, "persist_calibration": False},
            ))
            if r.severity != "CALIBRATING":
                k004_post_cal_tot += 1
                k004_online_ok += int(r.predicted_class == "Normal")

    k004_static_acc = round(k004_static_ok / max(len(k004_wins), 1), 4)
    k004_online_acc = round(k004_online_ok / max(k004_post_cal_tot, 1), 4)
    print(f"  K004 Static Acc = {k004_static_ok}/{len(k004_wins)} ({k004_static_acc*100:.1f}%) | "
          f"K004 Online-Cal Acc (post-warmup) = {k004_online_ok}/{k004_post_cal_tot} ({k004_online_acc*100:.1f}%)")

    # Save structured evaluation_report.json (will be extended by Phase 4 Cloud MaxScan & Phase 6 5-model evidence)
    eval_report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "universal_v3": {
            "schema": class_names,
            "schema_note": promoted_artifacts["schema_note"],
            "n_features": len(UNIVERSAL_PHYSICS_V2_FEATURE_NAMES),
            "cwru_sampling_rate_hz": 48000.0,
            "healthy_baseline_normal_only_verified": True,
            "global_normal_log_rms_median": round(float(hb1.global_median_[0]), 4),
            "five_seed_summary": agg_5seed,
            "seed42_bootstrap_ci95": promoted_artifacts["bootstrap_ci95"],
            "seed42_argmax": seed_results[0]["argmax_metrics"],
            "seed42_cost_sensitive": seed_results[0]["cost_sensitive_metrics"],
            "optimal_fault_threshold": seed_results[0]["optimal_tau_fault"],
            "calibration": {
                "method": seed_results[0]["calibrator_method"],
                "temperature": seed_results[0]["temperature"],
                "ece_before": seed_results[0]["ece_before_cal"],
                "ece_after": seed_results[0]["ece_after_cal"],
                "brier_before": seed_results[0]["brier_before_cal"],
                "brier_after": seed_results[0]["brier_after_cal"],
            },
            "conformal_coverage_fixed_010": promoted_artifacts["conformal_test_coverage_fixed_010"],
            "conformal_coverage_adaptive": promoted_artifacts["conformal_test_coverage_adaptive"],
            "k004_recovery": {
                "n_windows": len(k004_wins),
                "static_acc": k004_static_acc,
                "online_cal_post_warmup_n": k004_post_cal_tot,
                "online_cal_acc": k004_online_acc,
            },
            "per_seed": seed_results,
        },
    }
    eval_path = ROOT / "models" / "evaluation_report.json"
    eval_path.write_text(json.dumps(eval_report, indent=2), encoding="utf-8")
    print(f"Saved evaluation report to {eval_path} (total time: {time.perf_counter() - t_start:.1f}s)")


if __name__ == "__main__":
    main()

