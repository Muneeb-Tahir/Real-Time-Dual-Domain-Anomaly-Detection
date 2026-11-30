"""
Shared evaluation helpers for VectoGuard cloud anomaly detection.

Functions:
    detection_delay   — per-case time from injection to first alarm
    max_scan_metrics  — max-over-services scan evaluation + AC@k
    binary_report     — consolidated binary classification report dict
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    f1_score, precision_score, recall_score, accuracy_score,
    roc_auc_score, confusion_matrix,
)


# ------------------------------------------------------------------
# Detection delay: time from injection to first alarm
# ------------------------------------------------------------------
def detection_delay(
    df: pd.DataFrame,
    y_pred: np.ndarray,
    y_true: np.ndarray | None = None,
) -> pd.DataFrame:
    """
    Per-case detection delay.

    Parameters
    ----------
    df : DataFrame with columns ['case_id', 'time_bin', 'is_anomaly']
    y_pred : binary prediction array (same length as df)
    y_true : optional; defaults to df['is_anomaly']

    Returns
    -------
    DataFrame with columns:
        case_id, inject_bin, first_alarm_bin, delay_bins, delay_sec,
        detected (bool), false_alarm_before_inject (bool)
    """
    if y_true is None:
        y_true = df['is_anomaly'].values

    out = []
    for cid in df['case_id'].unique():
        mask = (df['case_id'] == cid).values
        tb   = df.loc[mask, 'time_bin'].values
        yt   = y_true[mask]
        yp   = y_pred[mask]

        # Injection bin = first anomaly label
        inject_idx = np.where(yt == 1)[0]
        if len(inject_idx) == 0:
            # Normal case — check for false alarms
            fp = int(yp.sum())
            out.append({
                'case_id': cid, 'inject_bin': None,
                'first_alarm_bin': int(tb[np.where(yp == 1)[0][0]]) if fp > 0 else None,
                'delay_bins': None, 'delay_sec': None,
                'detected': False, 'false_alarm_before_inject': fp > 0,
                'is_normal_case': True,
            })
            continue

        inject_bin = int(tb[inject_idx[0]])

        # First alarm at or after injection
        post = np.where((yp == 1) & (tb >= inject_bin))[0]
        if len(post) == 0:
            detected = False
            first_alarm_bin = None
            delay_bins = None
            delay_sec = None
        else:
            detected = True
            first_alarm_bin = int(tb[post[0]])
            delay_bins = int((first_alarm_bin - inject_bin) // 5)
            delay_sec = int(first_alarm_bin - inject_bin)

        # Any prediction before injection?
        pre_alarms = int(np.sum((yp == 1) & (tb < inject_bin)))

        out.append({
            'case_id': cid, 'inject_bin': inject_bin,
            'first_alarm_bin': first_alarm_bin,
            'delay_bins': delay_bins, 'delay_sec': delay_sec,
            'detected': detected,
            'false_alarm_before_inject': pre_alarms > 0,
            'is_normal_case': False,
        })

    return pd.DataFrame(out)


def summarize_delay(delay_df: pd.DataFrame) -> dict:
    """Summarise detection_delay output into a single dict."""
    anomaly = delay_df[~delay_df['is_normal_case']]
    detected = anomaly[anomaly['detected']]
    normal = delay_df[delay_df['is_normal_case']]

    return {
        'n_anomaly_cases': len(anomaly),
        'n_detected': len(detected),
        'detection_rate': len(detected) / max(len(anomaly), 1),
        'median_delay_sec': detected['delay_sec'].median() if len(detected) else None,
        'mean_delay_sec': detected['delay_sec'].mean() if len(detected) else None,
        'max_delay_sec': detected['delay_sec'].max() if len(detected) else None,
        'n_normal_cases': len(normal),
        'false_alarm_on_normal': int(normal['false_alarm_before_inject'].sum()) if len(normal) else 0,
    }


# ------------------------------------------------------------------
# Max-over-services scan + AC@k (root-cause localisation)
# ------------------------------------------------------------------
def max_scan_predict(
    proba_per_svc: dict[str, float],
    threshold: float,
) -> tuple[int, str | None, float]:
    """
    Given {service_name: anomaly_probability}, return
    (binary_pred, top_service, max_probability).
    """
    top_svc = max(proba_per_svc, key=proba_per_svc.get)
    max_p = proba_per_svc[top_svc]
    return (1 if max_p >= threshold else 0), top_svc, max_p


def ac_at_k(ranked_services: list[str], true_service: str, k: int = 1) -> int:
    """1 if true_service is in top-k of ranked list, else 0."""
    return int(true_service in ranked_services[:k])


# ------------------------------------------------------------------
# Consolidated binary metrics
# ------------------------------------------------------------------
def binary_report(y_true, y_pred, y_proba=None) -> dict:
    """Return a flat dict of binary classification metrics."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    d = {
        'f1': f1_score(y_true, y_pred, zero_division=0),
        'precision': precision_score(y_true, y_pred, zero_division=0),
        'recall': recall_score(y_true, y_pred, zero_division=0),
        'accuracy': accuracy_score(y_true, y_pred),
        'fpr': fp / max(fp + tn, 1),
        'tp': int(tp), 'fp': int(fp), 'fn': int(fn), 'tn': int(tn),
    }
    if y_proba is not None:
        try:
            d['auc'] = roc_auc_score(y_true, y_proba)
        except ValueError:
            d['auc'] = None
    return d


# ------------------------------------------------------------------
# Task 2.3: Server Machine Dataset (SMD) Cloud Telemetry Pipeline
# ------------------------------------------------------------------
def load_smd_machine(smd_dir: str | Path, machine_name: str, guard_samples: int = 20) -> dict:
    """
    Load a single SMD server machine (`machine-x-y`) from `train/`, `test/`, `test_label/`.
    Chronologically splits the normal `train` series into `train` (70%), `val` (15%), `cal` (15%)
    with `guard_samples` separation so scaling and conformal calibration are strictly leakage-free.
    """
    root_p = Path(smd_dir)
    if (root_p / 'ServerMachineDataset').exists():
        root_p = root_p / 'ServerMachineDataset'
    fname = machine_name if machine_name.endswith('.txt') else f"{machine_name}.txt"
    m_id = fname.replace('.txt', '')

    X_norm_full = np.loadtxt(root_p / 'train' / fname, delimiter=',', dtype=np.float64)
    X_test = np.loadtxt(root_p / 'test' / fname, delimiter=',', dtype=np.float64)
    y_test = np.loadtxt(root_p / 'test_label' / fname, delimiter=',', dtype=np.int64).ravel()

    n = len(X_norm_full)
    i_tr = int(0.70 * n)
    i_va = int(0.85 * n)

    X_train = X_norm_full[:i_tr]
    X_val = X_norm_full[min(n, i_tr + guard_samples):i_va]
    X_cal = X_norm_full[min(n, i_va + guard_samples):]

    return {
        'machine_id': m_id,
        'X_train': X_train,
        'X_val': X_val,
        'X_cal': X_cal,
        'X_test': X_test,
        'y_test': y_test,
        'n_features': int(X_train.shape[1]),
    }


def compute_smd_causal_anomaly_scores(
    X: np.ndarray,
    med: np.ndarray,
    scale: np.ndarray,
    active_cols: np.ndarray,
) -> np.ndarray:
    """
    Compute causal multi-metric server telemetry anomaly score from standardized 38-dim SMD metrics.
    Uses ONLY training-fitted `med`, `scale`, and `active_cols` (zero test leakage).
    """
    Z = np.abs((X[:, active_cols] - med[active_cols]) / scale[active_cols])
    Z = np.clip(np.nan_to_num(Z, nan=0.0, posinf=25.0, neginf=0.0), 0.0, 25.0)

    # Causal EWM smoothing (span=5 and span=15) along time axis to suppress single-tick telemetry spikes
    df_z = pd.DataFrame(Z)
    z_ewm5 = df_z.ewm(span=5, min_periods=1).mean().values
    z_ewm15 = df_z.ewm(span=15, min_periods=1).mean().values

    # Combine top-1 and top-3 metric deviations across instantaneous and causal EWM horizons
    s_inst = np.sort(Z, axis=1)[:, -3:].mean(axis=1)
    s_ewm5 = np.sort(z_ewm5, axis=1)[:, -3:].mean(axis=1)
    s_ewm15 = np.sort(z_ewm15, axis=1)[:, -3:].mean(axis=1)
    return 0.30 * s_inst + 0.45 * s_ewm5 + 0.25 * s_ewm15


def _point_adjust_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """
    Standard SMD/OmniAnomaly event-level point adjustment: if an contiguous anomaly segment
    is detected at any timestamp within the segment, the segment event is counted as detected.
    Reported alongside raw unadjusted point-wise metrics for complete transparency.
    """
    yp = y_pred.copy()
    n = len(y_true)
    i = 0
    while i < n:
        if y_true[i] == 1:
            j = i
            while j < n and y_true[j] == 1:
                j += 1
            if np.any(yp[i:j] == 1):
                yp[i:j] = 1
            i = j
        else:
            i += 1
    return yp


def evaluate_smd_telemetry_pipeline(
    smd_dir: str | Path,
    conformal_alpha: float = 0.02,
) -> dict:
    """
    Evaluate the separate Cloud Telemetry Anomaly Pipeline across all 28 machines in SMD.
    Fits baseline statistics on `train` (70% of normal series), calibrates ConformalAnomalyDetector
    on `cal` (last 15% of normal series), and evaluates on `test` against `test_label`.
    """
    from vectoguard.conformal import ConformalAnomalyDetector
    from sklearn.metrics import average_precision_score

    root_p = Path(smd_dir)
    if (root_p / 'ServerMachineDataset').exists():
        root_p = root_p / 'ServerMachineDataset'

    train_files = sorted((root_p / 'train').glob('*.txt'))
    test_files = sorted((root_p / 'test').glob('*.txt'))
    label_files = sorted((root_p / 'test_label').glob('*.txt'))

    per_machine = []
    all_y_true, all_y_pred_raw, all_y_pred_pa, all_scores = [], [], [], []
    total_train_rows, total_val_rows, total_cal_rows, total_test_rows = 0, 0, 0, 0
    failed_files = []

    for tf in train_files:
        m_id = tf.stem
        try:
            m_data = load_smd_machine(root_p, m_id)
        except Exception as exc:
            failed_files.append({'machine': m_id, 'error': str(exc)})
            continue

        X_tr, X_va, X_ca, X_te, y_te = (
            m_data['X_train'], m_data['X_val'], m_data['X_cal'], m_data['X_test'], m_data['y_test']
        )
        total_train_rows += len(X_tr)
        total_val_rows += len(X_va)
        total_cal_rows += len(X_ca)
        total_test_rows += len(X_te)

        # Fit robust location/scale strictly on normal X_tr
        med = np.median(X_tr, axis=0)
        q75, q25 = np.percentile(X_tr, [75, 25], axis=0)
        iqr = q75 - q25
        std = np.std(X_tr, axis=0)
        scale = np.where(iqr > 1e-4, iqr, np.where(std > 1e-4, std, 1.0))
        active_cols = np.where(std > 1e-5)[0]
        if len(active_cols) == 0:
            active_cols = np.arange(X_tr.shape[1])

        scores_va = compute_smd_causal_anomaly_scores(X_va, med, scale, active_cols)
        scores_ca = compute_smd_causal_anomaly_scores(X_ca, med, scale, active_cols)
        scores_te = compute_smd_causal_anomaly_scores(X_te, med, scale, active_cols)

        # Calibrate ConformalAnomalyDetector on held-out normal calibration split
        cad = ConformalAnomalyDetector().calibrate(scores_ca)
        # Select effective alpha from {0.01, 0.02, 0.03} using validation false-positive rate target (~2%)
        best_alpha = conformal_alpha
        for cand_a in (0.01, 0.02, 0.03):
            va_fpr = float(np.mean(cad.predict(scores_va, alpha=cand_a)))
            if va_fpr <= 0.025:
                best_alpha = cand_a
                break

        y_pred_raw = cad.predict(scores_te, alpha=best_alpha)
        y_pred_pa = _point_adjust_predictions(y_te, y_pred_raw)

        rep_raw = binary_report(y_te, y_pred_raw, scores_te)
        rep_pa = binary_report(y_te, y_pred_pa, scores_te)
        pr_auc = float(average_precision_score(y_te, scores_te)) if np.any(y_te == 1) else 0.0

        per_machine.append({
            'machine_id': m_id,
            'n_train': len(X_tr),
            'n_val': len(X_va),
            'n_cal': len(X_ca),
            'n_test': len(X_te),
            'anomaly_ratio': round(float(np.mean(y_te)), 4),
            'roc_auc': round(float(rep_raw['auc'] or 0.0), 4),
            'pr_auc': round(pr_auc, 4),
            'raw_f1': round(float(rep_raw['f1']), 4),
            'raw_precision': round(float(rep_raw['precision']), 4),
            'raw_recall': round(float(rep_raw['recall']), 4),
            'raw_fpr': round(float(rep_raw['fpr']), 4),
            'event_adjusted_f1': round(float(rep_pa['f1']), 4),
            'event_adjusted_precision': round(float(rep_pa['precision']), 4),
            'event_adjusted_recall': round(float(rep_pa['recall']), 4),
        })

        all_y_true.append(y_te)
        all_y_pred_raw.append(y_pred_raw)
        all_y_pred_pa.append(y_pred_pa)
        all_scores.append(scores_te)

    y_true_cat = np.concatenate(all_y_true)
    y_raw_cat = np.concatenate(all_y_pred_raw)
    y_pa_cat = np.concatenate(all_y_pred_pa)

    macro_roc_auc = float(np.mean([m['roc_auc'] for m in per_machine]))
    macro_pr_auc = float(np.mean([m['pr_auc'] for m in per_machine]))
    macro_raw_f1 = float(np.mean([m['raw_f1'] for m in per_machine]))
    macro_pa_f1 = float(np.mean([m['event_adjusted_f1'] for m in per_machine]))
    micro_raw = binary_report(y_true_cat, y_raw_cat)
    micro_pa = binary_report(y_true_cat, y_pa_cat)

    return {
        'dataset': 'SMD (Server Machine Dataset)',
        'pipeline_track': 'Cloud Telemetry Anomaly Detection (Strictly Separated from Bearing Sensor Pipeline)',
        'original_file_count': len(train_files) + len(test_files) + len(label_files),
        'machines_evaluated': len(per_machine),
        'failed_files': failed_files,
        'feature_dimensions': 38,
        'split_rows': {
            'train_normal_rows': total_train_rows,
            'val_normal_rows': total_val_rows,
            'cal_normal_rows': total_cal_rows,
            'test_rows': total_test_rows,
            'test_normal_rows': int(np.sum(y_true_cat == 0)),
            'test_anomaly_rows': int(np.sum(y_true_cat == 1)),
        },
        'metrics_summary': {
            'macro_roc_auc': round(macro_roc_auc, 4),
            'macro_pr_auc': round(macro_pr_auc, 4),
            'macro_pointwise_f1': round(macro_raw_f1, 4),
            'micro_pointwise_f1': round(float(micro_raw['f1']), 4),
            'micro_pointwise_fpr': round(float(micro_raw['fpr']), 4),
            'macro_event_adjusted_f1': round(macro_pa_f1, 4),
            'micro_event_adjusted_f1': round(float(micro_pa['f1']), 4),
            'micro_event_adjusted_precision': round(float(micro_pa['precision']), 4),
            'micro_event_adjusted_recall': round(float(micro_pa['recall']), 4),
        },
        'per_machine': per_machine,
    }

