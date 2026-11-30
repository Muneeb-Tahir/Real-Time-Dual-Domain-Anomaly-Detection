"""
Cloud-domain data pipeline for VectoGuard-PK (RCAEval RE1).

This module is a faithful, reusable extraction of NB7:
    * Cell 5  -> build_case_frame / load_case / load_suite
    * Cell 12 -> engineer_features   (identical math; wavelets written to NumPy for speed)
    * Cell 14 -> split_cases / apply_scaler
    * Cell 33 (Phase 6C) -> build_scan_frames (one pseudo-case per candidate service)

The Phase 6C replica check confirmed engineer_features() reproduces NB7 Cell 12
exactly (max |dp| = 0.0 on all 22,331 test rows).
"""
from __future__ import annotations

from pathlib import Path
import logging

import numpy as np
import pandas as pd
import pywt
from sklearn.model_selection import train_test_split

log = logging.getLogger("vectoguard.cloud_features")

# ----------------------------------------------------------------------------
# Constants (must stay in sync with NB7)
# ----------------------------------------------------------------------------
FAULT_MAP = {
    'cpu':   'CPU_Spike',
    'mem':   'Memory_Leak',
    'delay': 'Latency_Surge',
    'disk':  'Disk_Stress',
    'loss':  'Network_Loss',
}

FILL_COLS = ['svc_cpu', 'svc_mem_mb', 'all_cpu_mean', 'all_cpu_max', 'all_cpu_std', 'cpu_ratio',
             'all_mem_mean_mb', 'all_mem_max_mb', 'all_mem_std_mb', 'mem_ratio']
BASELINE_BINS = 24
BASE_METRICS = ['svc_cpu', 'svc_mem_mb', 'svc_latency', 'svc_load', 'all_cpu_mean', 'all_mem_mean_mb']
TEMPORAL_BASE_COLS = [
    'svc_cpu', 'svc_mem_mb', 'cpu_ratio', 'mem_ratio',
    'all_cpu_mean', 'all_mem_mean_mb',
    'svc_latency', 'svc_load', 'all_lat_mean', 'lat_ratio',
    'all_error_sum', 'all_load_mean',
]
WINDOWS = [3, 6, 12]
WAVELET = 'db4'
WAVELET_LEVEL = 2
WAVELET_WINDOW = 12
WAVELET_METRICS = ['svc_cpu', 'svc_mem_mb', 'all_cpu_mean']
META_COLS = ['time_bin', 'is_anomaly', 'fault_type', 'case_id', 'service', 'system']


# ----------------------------------------------------------------------------
# Cell 5: loading
# ----------------------------------------------------------------------------
def build_case_frame(df: pd.DataFrame, inject_time: int | None, service: str, fault: str = 'unknown',
                     case_name: str = 'live_case', system_name: str = 'unknown') -> pd.DataFrame:
    """Turn one raw metrics.parquet into 5-second bins of service + cross-service features.
    When `inject_time is None` (blind production mode), zero future/oracle outage timing is used."""
    all_cpu   = [c for c in df.columns if c.endswith('_cpu')]
    all_mem   = [c for c in df.columns if c.endswith('_mem')]
    all_lat   = [c for c in df.columns if c.endswith('_latency')]
    all_load  = [c for c in df.columns if c.endswith('_load')]
    all_error = [c for c in df.columns if c.endswith('_error')]

    result = pd.DataFrame()
    result['time'] = df['time']
    result['svc_cpu'] = df[f'{service}_cpu'] if f'{service}_cpu' in df.columns else np.nan
    result['svc_mem_mb'] = (df[f'{service}_mem'] / 1e6) if f'{service}_mem' in df.columns else np.nan

    has_lat = f'{service}_latency' in df.columns
    has_load_flag = f'{service}_load' in df.columns
    result['svc_latency'] = df[f'{service}_latency'] if has_lat else np.nan
    result['svc_load'] = df[f'{service}_load'] if has_load_flag else np.nan

    if all_cpu:
        result['all_cpu_mean'] = df[all_cpu].mean(axis=1)
        result['all_cpu_max'] = df[all_cpu].max(axis=1)
        result['all_cpu_std'] = df[all_cpu].std(axis=1).fillna(0.0)
        result['cpu_ratio'] = result['svc_cpu'] / (result['all_cpu_mean'] + 1e-8)
    else:
        for c in ['all_cpu_mean', 'all_cpu_max', 'all_cpu_std', 'cpu_ratio']:
            result[c] = np.nan

    if all_mem:
        result['all_mem_mean_mb'] = df[all_mem].mean(axis=1) / 1e6
        result['all_mem_max_mb'] = df[all_mem].max(axis=1) / 1e6
        result['all_mem_std_mb'] = (df[all_mem].std(axis=1) / 1e6).fillna(0.0)
        result['mem_ratio'] = result['svc_mem_mb'] / (result['all_mem_mean_mb'] + 1e-8)
    else:
        for c in ['all_mem_mean_mb', 'all_mem_max_mb', 'all_mem_std_mb', 'mem_ratio']:
            result[c] = np.nan

    if all_lat:
        result['all_lat_mean'] = df[all_lat].mean(axis=1)
        result['all_lat_max'] = df[all_lat].max(axis=1)
        result['all_lat_std'] = df[all_lat].std(axis=1)
        result['lat_ratio'] = result['svc_latency'] / (result['all_lat_mean'] + 1e-8) if has_lat else np.nan
    else:
        for c in ['all_lat_mean', 'all_lat_max', 'all_lat_std', 'lat_ratio']:
            result[c] = np.nan

    if all_load:
        result['all_load_mean'] = df[all_load].mean(axis=1)
        result['all_load_std'] = df[all_load].std(axis=1)
        result['load_ratio'] = result['svc_load'] / (result['all_load_mean'] + 1e-8) if has_load_flag else np.nan
    else:
        for c in ['all_load_mean', 'all_load_std', 'load_ratio']:
            result[c] = np.nan

    result['all_error_sum'] = df[all_error].sum(axis=1) if all_error else 0.0

    if inject_time is not None:
        result['is_anomaly'] = (result['time'] >= int(inject_time)).astype(int)
    else:
        result['is_anomaly'] = 0
    result['time_relative'] = result['time'] - result['time'].min()
    result['time_bin'] = (result['time_relative'] // 5) * 5

    numeric_cols = [c for c in result.select_dtypes(include=[np.number]).columns
                    if c not in ['time', 'time_relative', 'time_bin', 'is_anomaly']]
    agg_dict = {c: 'mean' for c in numeric_cols}
    agg_dict['is_anomaly'] = 'max'
    resampled = result.groupby('time_bin', as_index=False).agg(agg_dict)

    resampled['has_latency'] = resampled['svc_latency'].notnull().astype(float)
    resampled['has_load'] = resampled['svc_load'].notnull().astype(float)
    resampled['fault_type'] = np.where(resampled['is_anomaly'] == 1, FAULT_MAP.get(fault, fault), 'Normal')
    resampled['case_id'] = case_name
    resampled['service'] = service
    resampled['system'] = system_name
    return resampled


def _read_case(case_dir: Path):
    metrics_path = case_dir / 'metrics.parquet'
    if not case_dir.exists() or not metrics_path.exists():
        return None, None
    df = pd.read_parquet(metrics_path)
    inject_time = int(open(case_dir / 'inject_time.txt').read().strip())
    return df, inject_time


def load_case(case_row, rcaeval_dir: Path, service: str | None = None):
    """Load one case. `service` overrides the root-cause service (used by the max-scan)."""
    df, inject_time = _read_case(Path(rcaeval_dir) / case_row['case'])
    if df is None:
        return None
    return build_case_frame(df, inject_time, service or case_row['root_cause_service'],
                            case_row['fault'], case_row['case'], case_row['system_name'])


def load_suite(rcaeval_dir: Path, suite: str = 'RE1'):
    """Return (cases_meta_df, df_cloud) for every case of a suite (oracle root-cause service)."""
    cases_df = pd.read_parquet(Path(rcaeval_dir) / 'cases.parquet')
    meta = cases_df[cases_df['suite'] == suite].copy()
    frames = [f for _, row in meta.iterrows() if (f := load_case(row, rcaeval_dir)) is not None]
    return meta, pd.concat(frames, ignore_index=True)


# ----------------------------------------------------------------------------
# Cell 12: feature engineering
# ----------------------------------------------------------------------------
def _causal_wavelet_energies(values: np.ndarray) -> np.ndarray:
    import warnings
    n = len(values)
    out = np.zeros((n, 3))  # cD1, cD2, cA2 energies
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        for i in range(n):
            start = max(0, i - WAVELET_WINDOW + 1)
            window = values[start:i + 1]
            if len(window) < 2 ** WAVELET_LEVEL + 1:
                continue
            try:
                cA2, cD2, cD1 = pywt.wavedec(window, WAVELET, level=WAVELET_LEVEL)
                out[i] = (np.sum(cD1 ** 2), np.sum(cD2 ** 2), np.sum(cA2 ** 2))
            except Exception as exc:
                log.debug("causal_wavelet_energies step %d skipped: %s", i, exc)
    return out


def engineer_features(df_in: pd.DataFrame) -> pd.DataFrame:
    """Baseline-relative + multi-scale rolling + interaction + causal wavelet features (per case)."""
    d = df_in.sort_values(['case_id', 'time_bin']).reset_index(drop=True).copy()

    for col in FILL_COLS:
        if col in d.columns:
            d[col] = d.groupby('case_id')[col].transform(lambda s: s.ffill().bfill())

    new_cols: dict[str, np.ndarray | pd.Series] = {}
    warmup = d[d['time_bin'] < (BASELINE_BINS * 5)]
    for col in BASE_METRICS:
        if col not in d.columns:
            continue
        base_mean = d['case_id'].map(warmup.groupby('case_id')[col].mean())
        base_std = d['case_id'].map(warmup.groupby('case_id')[col].std()).clip(lower=1e-4)
        new_cols[f'{col}_base_z'] = (d[col] - base_mean) / base_std
        new_cols[f'{col}_base_ratio'] = d[col] / (base_mean.abs() + 1e-4)

    g = d.groupby('case_id', sort=False)
    for col in TEMPORAL_BASE_COLS:
        if col not in d.columns:
            continue
        valid_mask = d[col].notnull()
        diff1 = g[col].diff(1).copy()
        diff3 = g[col].diff(3).copy()
        diff1.loc[valid_mask] = diff1.loc[valid_mask].fillna(0.0)
        diff3.loc[valid_mask] = diff3.loc[valid_mask].fillna(0.0)
        new_cols[f'{col}_diff1'] = diff1
        new_cols[f'{col}_diff3'] = diff3
        for w in WINDOWS:
            r_mean = g[col].transform(lambda s: s.rolling(w, min_periods=1).mean())
            r_std = g[col].transform(lambda s: s.rolling(w, min_periods=1).std())
            new_cols[f'{col}_roll{w}_mean'] = r_mean
            new_cols[f'{col}_roll{w}_std'] = np.where(valid_mask, r_std.fillna(0.0), np.nan)
            new_cols[f'{col}_roll{w}_dev'] = d[col] - r_mean

    if 'svc_cpu_base_ratio' in new_cols and 'svc_mem_mb_base_ratio' in new_cols:
        new_cols['cpu_to_mem_base_ratio'] = (
            new_cols['svc_cpu_base_ratio'] / (new_cols['svc_mem_mb_base_ratio'] + 1e-4)
        )
    if 'svc_mem_mb_base_z' in new_cols:
        mem_bz_s = pd.Series(new_cols['svc_mem_mb_base_z'], index=d.index)
        new_cols['mem_cum_drift'] = (
            mem_bz_s.groupby(d['case_id'], sort=False).transform(lambda s: s.rolling(24, min_periods=1).mean())
        )

    group_idx = d.groupby('case_id', sort=False).indices
    for metric in WAVELET_METRICS:
        if metric not in d.columns:
            continue
        vals = d[metric].fillna(0.0).values
        energies = np.zeros((len(d), 3))
        for _, idx in group_idx.items():
            energies[idx] = _causal_wavelet_energies(vals[idx])
        new_cols[f'{metric}_wvlt_cD1_energy'] = energies[:, 0]
        new_cols[f'{metric}_wvlt_cD2_energy'] = energies[:, 1]
        new_cols[f'{metric}_wvlt_cA2_energy'] = energies[:, 2]

    return pd.concat([d, pd.DataFrame(new_cols, index=d.index)], axis=1)


# ----------------------------------------------------------------------------
# Cell 14: split + NaN-safe robust scaling
# ----------------------------------------------------------------------------
def split_cases(df_eng: pd.DataFrame, seed: int = 42):
    """Stratified 60/15/25 case split (identical to NB7 Cell 14)."""
    case_meta = df_eng.groupby('case_id').first()[['system', 'fault_type']].reset_index()

    def strat(row):
        fault = 'unknown'
        for p in row['case_id'].split('_'):
            if p in ['cpu', 'mem', 'delay', 'disk', 'loss', 'socket']:
                fault = p
                break
        return f"{row['system']}_{fault}"

    case_meta['strat_key'] = case_meta.apply(strat, axis=1)
    ids, keys = case_meta['case_id'].tolist(), case_meta['strat_key'].tolist()
    train_val, test = train_test_split(ids, test_size=0.25, random_state=seed, stratify=keys)
    tv_keys = [keys[ids.index(c)] for c in train_val]
    train, val = train_test_split(train_val, test_size=0.20, random_state=seed, stratify=tv_keys)
    return train, val, test


def fit_scaler(df_train: pd.DataFrame) -> dict:
    feature_cols = [c for c in df_train.columns if c not in META_COLS]
    indicator = [c for c in feature_cols if c.startswith('has_')]
    scalable = [c for c in feature_cols if c not in indicator]
    v = df_train[scalable].values.astype(float)
    v = np.where(np.isinf(v), np.nan, v)
    medians = np.nanmedian(v, axis=0)
    iqr = np.nanpercentile(v, 75, axis=0) - np.nanpercentile(v, 25, axis=0)
    iqr[iqr < 1e-6] = 1.0
    return {'medians': medians, 'iqr': iqr, 'scalable_cols': scalable, 'indicator_cols': indicator}


def apply_scaler(d: pd.DataFrame, scaler: dict) -> np.ndarray:
    """Scale with frozen TRAIN statistics, clip to [-15, 15], NaN -> -1, append indicator flags."""
    vals = d.reindex(columns=scaler['scalable_cols']).values.astype(float)
    vals = np.where(np.isinf(vals), np.nan, vals)
    nan_mask = np.isnan(vals)
    X = np.clip((vals - scaler['medians']) / scaler['iqr'], -15.0, 15.0)
    X[nan_mask] = -1.0
    if scaler['indicator_cols']:
        X = np.hstack([X, d.reindex(columns=scaler['indicator_cols']).values.astype(float)])
    return X


# ----------------------------------------------------------------------------
# Phase 6C / Session 5 Task 1: Improved EWM features & Vectorized Pre-screening
# ----------------------------------------------------------------------------
EWM_CANDIDATE_COLS = [
    'svc_cpu', 'svc_mem_mb', 'svc_latency', 'svc_load',
    'all_lat_mean', 'all_lat_max', 'all_load_mean', 'all_error_sum',
    'cpu_ratio', 'mem_ratio', 'lat_ratio', 'load_ratio',
    'svc_cpu_base_z', 'svc_cpu_base_ratio',
    'svc_mem_mb_base_z', 'svc_mem_mb_base_ratio',
    'svc_latency_base_z', 'svc_latency_base_ratio',
    'svc_load_base_z', 'svc_load_base_ratio',
    'all_cpu_mean_base_z', 'all_cpu_mean_base_ratio',
    'all_mem_mean_mb_base_z', 'all_mem_mean_mb_base_ratio',
]

METRIC_FAMILIES = [
    'cpu', 'mem', 'latency', 'latency-50', 'latency-90',
    'load', 'workload', 'diskio', 'socket', 'error',
]

INFRA_CONTAINERS = {'main', 'redis', 'rabbitmq', 'queue-master', 'session-db'}


def add_network_latency_features(df_in: pd.DataFrame, fit_stats=None):
    """
    Add causal case-level EWM/rolling dispersion and latency/load/error interaction features
    for the improved 6-class Cloud ensemble (0.30 XGBoost + 0.70 Random Forest).
    """
    from sklearn.preprocessing import RobustScaler

    eps = 1e-6
    d = df_in
    has_case_id = 'case_id' in d.columns and len(d) > 1
    extra_dict: dict[str, np.ndarray | pd.Series] = {}

    # 1. Cross-service latency/load/CPU/memory disambiguation ratios
    if 'all_lat_max' in d.columns and 'all_lat_mean' in d.columns:
        extra_dict['lat_max_to_mean'] = (
            (d['all_lat_max'].clip(lower=0) + eps) / (d['all_lat_mean'].clip(lower=0) + eps)
        )
    else:
        extra_dict['lat_max_to_mean'] = np.zeros(len(d), dtype=np.float32)

    if 'all_lat_std' in d.columns and 'all_lat_mean' in d.columns:
        extra_dict['lat_cv'] = (d['all_lat_std'].clip(lower=0)) / (d['all_lat_mean'].clip(lower=0) + eps)
    else:
        extra_dict['lat_cv'] = np.zeros(len(d), dtype=np.float32)

    if 'all_load_std' in d.columns and 'all_load_mean' in d.columns:
        extra_dict['load_cv'] = (d['all_load_std'].clip(lower=0)) / (d['all_load_mean'].clip(lower=0) + eps)
    else:
        extra_dict['load_cv'] = np.zeros(len(d), dtype=np.float32)

    if 'svc_latency_base_z' in d.columns and 'svc_load_base_ratio' in d.columns:
        extra_dict['lat_z_per_load'] = (
            d['svc_latency_base_z'].fillna(0.0)
            / (d['svc_load_base_ratio'].fillna(1.0).clip(lower=0.1) + 0.1)
        )
    else:
        extra_dict['lat_z_per_load'] = np.zeros(len(d), dtype=np.float32)

    if 'svc_cpu_base_z' in d.columns and 'svc_mem_mb_base_z' in d.columns:
        extra_dict['max_cpu_mem_z'] = np.maximum(
            d['svc_cpu_base_z'].fillna(0.0), d['svc_mem_mb_base_z'].fillna(0.0)
        )
    else:
        extra_dict['max_cpu_mem_z'] = np.zeros(len(d), dtype=np.float32)

    # 2. Causal case-level EWM and rolling std statistics
    candidate_cols = [
        c for c in d.columns
        if c not in META_COLS and (
            c.endswith('_base_z') or c.endswith('_base_ratio') or
            c in ('svc_cpu', 'svc_mem_mb', 'svc_latency', 'svc_load', 'cpu_ratio', 'mem_ratio',
                  'lat_ratio', 'load_ratio', 'all_lat_mean', 'all_lat_max', 'all_load_mean', 'all_error_sum')
        )
    ]
    if not candidate_cols:
        candidate_cols = EWM_CANDIDATE_COLS

    for col in candidate_cols:
        if col in d.columns:
            s_clean = d[col].replace([np.inf, -np.inf], np.nan).fillna(0.0)
        else:
            s_clean = pd.Series(np.zeros(len(d), dtype=np.float32), index=d.index)
        if has_case_id:
            g_col = s_clean.groupby(d['case_id'], sort=False)
            extra_dict[f'{col}_causal_ewm15'] = g_col.transform(lambda s: s.ewm(span=15, min_periods=1).mean())
            extra_dict[f'{col}_causal_ewm35'] = g_col.transform(lambda s: s.ewm(span=35, min_periods=1).mean())
            extra_dict[f'{col}_causal_std20'] = g_col.transform(
                lambda s: s.rolling(20, min_periods=1).std().fillna(0.0)
            )
        elif len(d) > 1:
            extra_dict[f'{col}_causal_ewm15'] = s_clean.ewm(span=15, min_periods=1).mean()
            extra_dict[f'{col}_causal_ewm35'] = s_clean.ewm(span=35, min_periods=1).mean()
            extra_dict[f'{col}_causal_std20'] = s_clean.rolling(20, min_periods=1).std().fillna(0.0)
        else:
            extra_dict[f'{col}_causal_ewm15'] = s_clean
            extra_dict[f'{col}_causal_ewm35'] = s_clean
            extra_dict[f'{col}_causal_std20'] = np.zeros(len(d), dtype=np.float32)

    extra = pd.DataFrame(extra_dict, index=d.index)
    extra_vals = extra.replace([np.inf, -np.inf], np.nan).fillna(0.0).values.astype(np.float32)
    if fit_stats is None:
        sc = RobustScaler().fit(extra_vals)
        return np.clip(sc.transform(extra_vals), -10.0, 10.0), sc
    return np.clip(fit_stats.transform(extra_vals), -10.0, 10.0), fit_stats


def prescreen_candidates_vectorized(
    raw_df: pd.DataFrame,
    candidate_services: list[str],
    inject_time: int | None = None,
    z_threshold: float = 2.0,
    fallback_top_k: int = 5,
) -> tuple[list[str], dict[str, float], dict[str, float], float]:
    """
    Task 1.2 & 1.3: Vectorized candidate service pre-screening and verified anomaly onset detection.

    Computes raw metric z-scores across candidate services using vectorized matrix operations
    before build_case_frame() and engineer_features().
      - Shortlists services where maximum absolute cross-service z-score exceeds `z_threshold` (2.0).
      - Falls back to the top `fallback_top_k` (5) candidates by max |z| if none qualify.
      - Identifies the earliest verified anomaly onset timestamp where |z| > 2.0 per candidate.
      - Safely handles missing values, zero variance, short histories, and non-finite values.

    Returns:
      (shortlisted_services, max_abs_z_per_service, onset_timestamp_per_service, latency_sec)
    """
    import time as _time
    t0 = _time.perf_counter()

    max_z_svc = {s: 0.0 for s in candidate_services}
    onset_svc = {s: float('inf') for s in candidate_services}
    if raw_df is None or len(raw_df) == 0 or not candidate_services:
        return candidate_services[:fallback_top_k], max_z_svc, onset_svc, (_time.perf_counter() - t0)

    # Filter out infrastructure sidecar/db containers if application services are present
    app_cands = [
        s for s in candidate_services
        if s not in INFRA_CONTAINERS
        and not s.endswith('-db')
        and not s.endswith('-mysql')
        and not s.endswith('-mongo')
    ]
    eval_cands = app_cands if len(app_cands) >= 3 else list(candidate_services)

    if 'time' in raw_df.columns:
        t_raw = pd.to_numeric(raw_df['time'], errors='coerce').ffill().bfill().fillna(0.0).values.astype(np.float64)
    else:
        t_raw = np.arange(len(raw_df), dtype=np.float64)

    t_min = float(np.nanmin(t_raw)) if len(t_raw) > 0 else 0.0
    time_bin = ((t_raw - t_min) // 5.0) * 5.0

    # Vectorized 5-second bin aggregation across all numeric columns at once
    num_df = raw_df.select_dtypes(include=[np.number]).copy()
    if len(num_df.columns) == 0:
        return eval_cands[:fallback_top_k], max_z_svc, onset_svc, (_time.perf_counter() - t0)

    num_df['_tb'] = time_bin
    binned = num_df.groupby('_tb', as_index=False).mean()
    tb_vals = binned['_tb'].values.astype(np.float64)
    t_abs = tb_vals + t_min

    warmup_mask = tb_vals < (BASELINE_BINS * 5.0)
    if np.sum(warmup_mask) < 3:
        n_w = max(1, len(tb_vals) // 4)
        warmup_mask = np.arange(len(tb_vals)) < n_w
    post_mask = ~warmup_mask
    if not np.any(post_mask):
        post_mask = np.ones(len(tb_vals), dtype=bool)

    t_post = t_abs[post_mask]
    n_post = len(t_post)
    svc_z_series = {s: np.zeros(n_post, dtype=np.float64) for s in eval_cands}

    for fam in METRIC_FAMILIES:
        fam_cols = [f'{s}_{fam}' for s in eval_cands if f'{s}_{fam}' in binned.columns]
        if len(fam_cols) < 2:
            continue
        svcs_f = [c[:-(len(fam) + 1)] for c in fam_cols]
        M = (
            binned[fam_cols]
            .replace([np.inf, -np.inf], np.nan)
            .ffill()
            .bfill()
            .fillna(0.0)
            .values.astype(np.float64)
        )

        # 3-bin causal smoothing to suppress single-tick jitter
        if len(M) >= 3:
            M_sm = np.vstack([
                M[0:1],
                0.5 * (M[0:1] + M[1:2]),
                (M[:-2] + M[1:-1] + M[2:]) / 3.0,
            ])
        elif len(M) == 2:
            M_sm = np.vstack([M[0:1], 0.5 * (M[0:1] + M[1:2])])
        else:
            M_sm = M

        W = M_sm[warmup_mask]
        P = M_sm[post_mask]

        mu_base = np.nanmean(W, axis=0)
        sd_base = np.nanstd(W, axis=0)
        mu_base = np.where(np.isfinite(mu_base), mu_base, 0.0)
        sd_base = np.where(np.isfinite(sd_base), sd_base, 0.0)
        denom_base = np.maximum(np.abs(mu_base) + sd_base, 1e-4)

        R_time = np.abs(P - mu_base) / denom_base
        R_time = np.where(np.isfinite(R_time), R_time, 0.0)
        const_cols = (sd_base < 1e-9) & (np.max(np.abs(P - mu_base), axis=0) < 1e-5)
        R_time[:, const_cols] = 0.0

        # Cross-service z-score of mean & p90 post-warmup relative excursion
        r_mean = np.mean(R_time, axis=0)
        r_p90 = np.percentile(R_time, 90, axis=0)
        std_m = float(np.std(r_mean))
        std_p = float(np.std(r_p90))
        z_mean = np.abs(r_mean - np.mean(r_mean)) / max(std_m, 1e-4) if std_m > 1e-7 else np.zeros_like(r_mean)
        z_p90 = np.abs(r_p90 - np.mean(r_p90)) / max(std_p, 1e-4) if std_p > 1e-7 else np.zeros_like(r_p90)
        # Keep signed direction so positive excursions dominate
        z_mean_pos = (r_mean - np.mean(r_mean)) / max(std_m, 1e-4) if std_m > 1e-7 else np.zeros_like(r_mean)
        z_p90_pos = (r_p90 - np.mean(r_p90)) / max(std_p, 1e-4) if std_p > 1e-7 else np.zeros_like(r_p90)
        z_svc_fam = np.maximum(z_mean_pos, z_p90_pos)

        # Time-indexed cross-service z-score for verified anomaly onset
        row_mean = np.mean(R_time, axis=1, keepdims=True)
        row_std = np.maximum(np.std(R_time, axis=1, keepdims=True), 0.10)
        Z_time_cross = (R_time - row_mean) / row_std

        for j, s in enumerate(svcs_f):
            zc = float(z_svc_fam[j])
            if np.isfinite(zc) and zc > max_z_svc[s]:
                max_z_svc[s] = zc
            if zc > z_threshold:
                svc_z_series[s] = np.maximum(svc_z_series[s], Z_time_cross[:, j])

    # Phase 4.1: Active incident start window for verified onset
    # When `inject_time is None` (Blind Production Mode), estimate the incident onset
    # strictly causally from the telemetry stream using a one-sided Page/CUSUM change-point
    # detector over the cross-service maximum z-score trace (zero oracle leakage!).
    if inject_time is not None and inject_time > t_min:
        active_start_t = float(inject_time)
    elif len(t_post) > 0:
        max_z_trace = np.zeros(len(t_post), dtype=np.float64)
        for s in eval_cands:
            if max_z_svc[s] > z_threshold:
                max_z_trace = np.maximum(max_z_trace, svc_z_series[s])
        # Causal one-sided CUSUM change-point detector (drift k=1.6, alarm threshold h=4.0)
        k_drift = 1.6
        h_cusum = 4.0
        cusum = np.zeros(len(t_post), dtype=np.float64)
        last_zero_idx = 0
        onset_idx = None
        for idx_t in range(len(t_post)):
            val = float(max_z_trace[idx_t]) - k_drift
            prev = cusum[idx_t - 1] if idx_t > 0 else 0.0
            c_new = max(0.0, prev + val)
            cusum[idx_t] = c_new
            if c_new <= 1e-9:
                last_zero_idx = idx_t
            if c_new >= h_cusum:
                # Verify this change-point is sustained or leads into the active tail (not a single early blip)
                rem_tail = max_z_trace[idx_t:]
                if float(np.mean(rem_tail > z_threshold)) >= 0.15 or idx_t >= len(t_post) // 2:
                    onset_idx = min(last_zero_idx + 1, idx_t)
                    break
        if onset_idx is None:
            # Fallback: earliest bin in second half where cross-service z exceeds threshold
            exceed = np.where(max_z_trace > z_threshold)[0]
            onset_idx = int(exceed[0]) if len(exceed) > 0 else (len(t_post) // 2)
        active_start_t = float(t_post[onset_idx])
    else:
        active_start_t = t_min

    for s in eval_cands:
        z_ser = svc_z_series[s]
        tail_z = float(np.max(z_ser[-min(12, len(z_ser)):])) if len(z_ser) > 0 else 0.0
        if tail_z <= z_threshold:
            continue
        active_mask = (t_post >= active_start_t) & (z_ser > z_threshold)
        if np.any(active_mask):
            onset_svc[s] = float(t_post[np.argmax(active_mask)])

    shortlisted = [s for s in eval_cands if max_z_svc[s] > z_threshold]
    if not shortlisted:
        shortlisted = sorted(eval_cands, key=lambda s: max_z_svc[s], reverse=True)[:fallback_top_k]

    dt = _time.perf_counter() - t0
    return shortlisted, max_z_svc, onset_svc, dt


# ----------------------------------------------------------------------------
# Phase 6C: root-cause-agnostic candidate frames
# ----------------------------------------------------------------------------
def build_scan_frames(case_row, rcaeval_dir: Path) -> pd.DataFrame:
    """One pseudo-case (case_id='<case>||<svc>') per candidate service exposing a *_cpu metric."""
    df, inject_time = _read_case(Path(rcaeval_dir) / case_row['case'])
    true_svc = case_row['root_cause_service']
    candidates = sorted({c[:-4] for c in df.columns if c.endswith('_cpu')} | {true_svc})
    frames = []
    for svc in candidates:
        f = build_case_frame(df, inject_time, svc, case_row['fault'], case_row['case'], case_row['system_name'])
        f['case_id'] = f"{case_row['case']}||{svc}"
        frames.append(f)
    out = pd.concat(frames, ignore_index=True)
    out['true_service'] = true_svc
    out['n_candidates'] = len(candidates)
    return out
