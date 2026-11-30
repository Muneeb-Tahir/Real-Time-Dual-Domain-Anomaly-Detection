"""
Sensor-domain (CWRU bearing) pipeline for VectoGuard-PK.

Faithful, reusable extraction of NB6b (chronological block split):
    * Cell 3  -> FILE_MAPPING / load_cwru_raw
    * Cell 5  -> chronological_split   (generalised to N contiguous blocks)
    * Cell 7  -> extract_windows_from_signal (9 NB3 features, 2048-sample windows, 50 % overlap)
    * Cell 10 -> add_time_series_features (rolling/lag/diff, per split)
    * Cell 12 -> create_sequences (within split only, SEQ_LEN = 10)
    * Cell 15 -> GRUAttentionClassifier
    * Cell 17 -> train_model (Adam + ReduceLROnPlateau + early stopping)

Additions for Phase 7 / Phase 8:
    * add_awgn          -- physical (raw-signal) additive white Gaussian noise at a target SNR
    * build_split_arrays -- raw blocks -> scaled sequence tensors in one call
    * predict_proba      -- batched softmax inference
"""
from __future__ import annotations

from functools import lru_cache
import logging
import os
import time

log = logging.getLogger("vectoguard.sensor_pipeline")


@lru_cache(maxsize=256)
def _cached_butter_sos(order: int, wn_key: tuple[float, ...] | float, btype: str):
    """Cache Butterworth SOS filter design across identical (order, normalized freqs, btype)."""
    wn = list(wn_key) if isinstance(wn_key, tuple) else float(wn_key)
    return signal.butter(order, wn, btype=btype, output='sos')


def _fast_kurtosis(x: np.ndarray) -> float:
    """Exact Fisher excess kurtosis matching scipy.stats.kurtosis(x, fisher=True, bias=True) without wrapper overhead."""
    xm = x - np.mean(x)
    m2 = float(np.mean(xm * xm))
    if m2 <= 1e-24:
        return 0.0
    m4 = float(np.mean((xm * xm) ** 2))
    return (m4 / (m2 * m2)) - 3.0


def _fast_skew(x: np.ndarray) -> float:
    """Exact sample skewness matching scipy.stats.skew(x, bias=True) without wrapper overhead."""
    xm = x - np.mean(x)
    m2 = float(np.mean(xm * xm))
    if m2 <= 1e-24:
        return 0.0
    m3 = float(np.mean(xm * xm * xm))
    return m3 / (m2 ** 1.5)

import numpy as np
import pandas as pd
from scipy import stats, signal
from scipy.stats import kurtosis, skew
from scipy.fft import fft, fftfreq
from scipy.io import loadmat
from sklearn.preprocessing import LabelEncoder, RobustScaler

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

# ----------------------------------------------------------------------------
# Constants (must stay in sync with NB6b)
# ----------------------------------------------------------------------------
FILE_MAPPING = {
    'Time_Normal_1_098': ('Normal', '098'),
    'IR007_1_110': ('IR_007', '110'),
    'IR014_1_175': ('IR_014', '175'),
    'IR021_1_214': ('IR_021', '214'),
    'B007_1_123': ('Ball_007', '123'),
    'B014_1_190': ('Ball_014', '190'),
    'B021_1_227': ('Ball_021', '227'),
    'OR007_6_1_136': ('OR_007', '136'),
    'OR014_6_1_202': ('OR_014', '202'),
    'OR021_6_1_239': ('OR_021', '239'),
}
SAMPLE_RATE = 48000
WINDOW_SIZE = 2048
OVERLAP = 0.5
STEP = int(WINDOW_SIZE * (1 - OVERLAP))
SEQ_LEN = 10
SELECTED_FEATURES = [
    'crest_factor', 'kurtosis', 'skewness', 'mean_abs',
    'dominant_freq', 'spectral_entropy', 'total_power',
    'spectral_centroid', 'band_energy_3000_6000',
]
TS_KEY_FEATURES = ['kurtosis', 'total_power', 'spectral_entropy']


# ----------------------------------------------------------------------------
# Loading + splitting
# ----------------------------------------------------------------------------
def load_cwru_raw(raw_dir, use_exact_file_id: bool = False) -> dict[str, np.ndarray]:
    """Load all mapped CWRU .mat files -> {label: drive-end signal}."""
    data = {}
    for fname in sorted(os.listdir(raw_dir)):
        if not fname.endswith('.mat'):
            continue
        prefix = fname.replace('.mat', '')
        if prefix not in FILE_MAPPING:
            continue
        label, fid = FILE_MAPPING[prefix]
        mat = loadmat(os.path.join(raw_dir, fname))
        exact_key = f'X{fid}_DE_time'
        if use_exact_file_id and exact_key in mat:
            data[label] = mat[exact_key].flatten()
        else:
            de_key = [k for k in mat.keys() if 'DE_time' in k]
            if de_key:
                data[label] = mat[de_key[0]].flatten()
    return data


def load_cwru_multichannel(raw_dir, use_exact_file_id: bool = True) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Load both Drive-End (DE_time) and Fan-End (FE_time) signals for dual-sensor fusion."""
    de_data, fe_data = {}, {}
    for fname in sorted(os.listdir(raw_dir)):
        if not fname.endswith('.mat'):
            continue
        prefix = fname.replace('.mat', '')
        if prefix not in FILE_MAPPING:
            continue
        label, fid = FILE_MAPPING[prefix]
        mat = loadmat(os.path.join(raw_dir, fname))
        de_exact, fe_exact = f'X{fid}_DE_time', f'X{fid}_FE_time'
        if use_exact_file_id and de_exact in mat and fe_exact in mat:
            de_data[label] = mat[de_exact].flatten()
            fe_data[label] = mat[fe_exact].flatten()
        else:
            de_keys = [k for k in mat.keys() if 'DE_time' in k]
            fe_keys = [k for k in mat.keys() if 'FE_time' in k]
            if de_keys:
                de_data[label] = mat[de_keys[0]].flatten()
            if fe_keys:
                fe_data[label] = mat[fe_keys[0]].flatten()
    return de_data, fe_data


def chronological_split(signal: np.ndarray, fractions: dict[str, float],
                        guard_samples: int = 0) -> dict[str, np.ndarray]:
    """
    Split a raw signal into contiguous, non-overlapping blocks in the given order.

    `fractions` is an ordered dict such as {'train': .70, 'val': .15, 'test': .15}.
    Boundaries use int(n * cumulative_fraction), identical to NB6b for the 3-block case.
    When `guard_samples > 0`, drops `guard_samples` from the start of each non-initial split
    to eliminate boundary window adjacency.
    """
    n = len(signal)
    out, start, cum = {}, 0, 0.0
    names = list(fractions)
    for i, name in enumerate(names):
        cum += fractions[name]
        end = n if i == len(names) - 1 else int(n * cum)
        s_idx = start + (guard_samples if i > 0 else 0)
        out[name] = signal[s_idx:end]
        start = end
    return out


# ----------------------------------------------------------------------------
# Noise injection (raw-signal level)
# ----------------------------------------------------------------------------
def add_awgn(signal: np.ndarray, snr_db: float | None, rng: np.random.Generator) -> np.ndarray:
    """Additive white Gaussian noise so that 10*log10(P_signal / P_noise) = snr_db. None -> clean."""
    if snr_db is None or np.isinf(snr_db):
        return signal
    p_signal = np.mean(signal.astype(float) ** 2)
    p_noise = p_signal / (10 ** (snr_db / 10))
    return signal + rng.normal(0.0, np.sqrt(p_noise), size=signal.shape)


# ----------------------------------------------------------------------------
# Feature extraction (identical to NB3 / NB6b)
# ----------------------------------------------------------------------------
def extract_time_features(window: np.ndarray) -> dict:
    w = np.asarray(window, dtype=np.float64).ravel()
    if w.size == 0 or not np.all(np.isfinite(w)):
        raise ValueError("extract_time_features requires a non-empty finite signal window.")
    w_ac = w - np.mean(w)
    std_w = float(np.std(w_ac))
    rms = float(np.sqrt(np.mean(w_ac ** 2)))
    if std_w < 1e-12 or rms < 1e-12:
        return {
            'crest_factor': 0.0,
            'kurtosis': 0.0,
            'skewness': 0.0,
            'mean_abs': 0.0,
        }
    kurt = float(np.clip(_fast_kurtosis(w_ac), -3.0, 100.0))
    skw = float(np.clip(_fast_skew(w_ac), -20.0, 20.0))
    if not np.isfinite(kurt):
        kurt = 0.0
    if not np.isfinite(skw):
        skw = 0.0
    return {
        'crest_factor': float(np.max(np.abs(w_ac)) / rms),
        'kurtosis': kurt,
        'skewness': skw,
        'mean_abs': float(np.mean(np.abs(w_ac))),
    }


def extract_frequency_features(window: np.ndarray, sample_rate: int = SAMPLE_RATE) -> dict:
    w = np.asarray(window, dtype=np.float64).ravel()
    N = len(w)
    if N < 4 or not np.all(np.isfinite(w)):
        raise ValueError("extract_frequency_features requires a finite window with >= 4 samples.")
    w_ac = w - np.mean(w)
    if float(np.std(w_ac)) < 1e-12:
        return {
            'dominant_freq': 0.0,
            'spectral_entropy': 0.0,
            'total_power': 0.0,
            'spectral_centroid': 0.0,
            'band_energy_3000_6000': 0.0,
        }
    # Energy-normalized Hann window suppresses rectangular spectral leakage while preserving Parseval energy
    win = np.hanning(N)
    win = win / float(np.sqrt(np.mean(win ** 2) + 1e-12))
    yf = np.abs(fft(w_ac * win))[:N // 2] / N
    xf = fftfreq(N, 1.0 / float(sample_rate))[:N // 2]
    psd = yf ** 2
    total_power = float(np.sum(psd))
    if not np.isfinite(total_power) or total_power <= 1e-24:
        return {
            'dominant_freq': 0.0,
            'spectral_entropy': 0.0,
            'total_power': 0.0,
            'spectral_centroid': 0.0,
            'band_energy_3000_6000': 0.0,
        }
    dominant_idx = int(np.argmax(yf[1:])) + 1 if len(yf) > 1 else 0
    psd_norm = psd / (total_power + 1e-12)
    mask = (xf >= 3000.0) & (xf < 6000.0)
    yf_sum = float(np.sum(yf))
    spec_ent = float(-np.sum(psd_norm * np.log2(psd_norm + 1e-12)))
    spec_cent = float(np.sum(xf * yf) / (yf_sum + 1e-12))
    band_e = float(np.sum(psd[mask]))
    return {
        'dominant_freq': float(xf[dominant_idx]),
        'spectral_entropy': spec_ent if np.isfinite(spec_ent) else 0.0,
        'total_power': total_power,
        'spectral_centroid': spec_cent if np.isfinite(spec_cent) else 0.0,
        'band_energy_3000_6000': band_e if np.isfinite(band_e) else 0.0,
    }


def detect_sensor_signal_ood(
    window: np.ndarray,
    fs: float = float(SAMPLE_RATE),
    f_shaft: float | None = None,
    mode: str = 'universal',
    dataset_dom: str | None = None,
) -> tuple[bool, str, dict]:
    """
    Physics-grounded out-of-distribution (OOD) gate blocking non-bearing signals
    (pure single-tone sinusoids, pure i.i.d. AWGN, or out-of-envelope operating
    regimes for CWRU-only Tier-2 Dual GRU) before downstream fault classification.

    Returns (is_ood, reason_code, diagnostics_dict).
    """
    w = np.asarray(window, dtype=np.float64).ravel()
    N = len(w)
    if N < 256 or not np.all(np.isfinite(w)):
        return True, "INVALID_NONFINITE_OR_SHORT_SIGNAL", {"n_samples": N}

    w_ac = w - np.mean(w)
    std_w = float(np.std(w_ac))
    if std_w < 1e-12:
        return False, "IDLE_SIGNAL", {"ac_std": std_w}

    wz = w_ac / std_w
    win = np.hanning(N)
    spec = np.abs(np.fft.rfft(wz * win)) ** 2
    spec[0] = 0.0
    total = float(np.sum(spec)) + 1e-18

    ac_spec = spec[1:] + 1e-18
    sfm = float(np.exp(np.mean(np.log(ac_spec))) / (np.mean(ac_spec) + 1e-18))

    pk1 = int(np.argmax(spec[1:])) + 1
    lo1, hi1 = max(1, pk1 - 4), min(len(spec), pk1 + 5)
    tonal_1 = float(np.sum(spec[lo1:hi1]) / total)

    # Normalized autocorrelation across lags 1..4 (white noise -> ~0; real bearings -> >= 0.20)
    acf = np.correlate(wz, wz, mode='full')[N - 1:N + 6] / float(N)
    acf_max4 = float(np.max(np.abs(acf[1:5]))) if len(acf) >= 5 else 0.0
    kurt = float(np.clip(_fast_kurtosis(wz), -3.0, 100.0))

    metrics = {
        'sfm': round(sfm, 4),
        'tonal_1': round(tonal_1, 4),
        'acf_max4': round(acf_max4, 4),
        'kurtosis': round(kurt, 4),
        'fs': float(fs),
        'f_shaft': float(f_shaft) if f_shaft is not None else None,
    }

    # 1. Pure single-tone narrowband sinusoid (50 Hz AC hum, 30 Hz pure unbalance, 4 kHz VFD EMI carrier)
    if (tonal_1 > 0.90 and kurt < -1.10) or tonal_1 > 0.95:
        return True, "PURE_TONAL_NON_BEARING_SIGNAL", metrics

    # 2. Pure i.i.d. White Gaussian Noise (flat spectrum, zero short-lag coherence, Gaussian kurtosis)
    if sfm > 0.50 and acf_max4 < 0.12 and tonal_1 < 0.06 and abs(kurt) < 0.60:
        return True, "PURE_WHITE_NOISE_OOD", metrics

    # 3. Tier-2 CWRU 10-Class Dual GRU strict physical operating envelope
    if mode == 'cwru_10class':
        if dataset_dom is not None:
            dom_u = str(dataset_dom).strip().upper()
            if dom_u and dom_u not in ('CWRU', 'DEFAULT', 'NONE'):
                return True, f"NON_CWRU_DATASET_DOMAIN:{dataset_dom}", metrics
        if f_shaft is not None and float(f_shaft) > 0.0:
            if not (22.0 <= float(f_shaft) <= 36.0):
                return True, f"OUTSIDE_CWRU_RPM_ENVELOPE:{float(f_shaft):.1f}Hz", metrics
        # Non-CWRU flat broadband + low autocorrelation non-impulsive profile (e.g., synthetic gearbox/non-CWRU)
        if sfm > 0.16 and acf_max4 < 0.72 and abs(kurt) < 0.80:
            return True, "NON_CWRU_SPECTRAL_PROFILE_OOD", metrics

    return False, "IN_DISTRIBUTION", metrics


def extract_windows_from_signal(signal: np.ndarray, label: str,
                                window_size: int = WINDOW_SIZE, step: int = STEP,
                                sample_rate: int = SAMPLE_RATE, z_norm: bool = False) -> pd.DataFrame:
    rows = []
    n_windows = (len(signal) - window_size) // step + 1
    for i in range(n_windows):
        w = signal[i * step:i * step + window_size]
        if z_norm:
            w = (w - np.mean(w)) / (np.std(w) + 1e-12)
        rows.append({**extract_time_features(w), **extract_frequency_features(w, sample_rate=sample_rate), 'fault': label})
    return pd.DataFrame(rows)


def add_time_series_features(df: pd.DataFrame, feature_cols=SELECTED_FEATURES, window: int = 3):
    """Rolling mean/std, lag-1 and diff per fault group (NB6b Cell 10)."""
    df = df.copy()
    new_cols = []
    for feat in [f for f in TS_KEY_FEATURES if f in feature_cols]:
        g = df.groupby('fault')[feat]
        col = f'{feat}_rolling_mean_{window}'
        df[col] = g.transform(lambda x: x.rolling(window, min_periods=1).mean()); new_cols.append(col)
        col = f'{feat}_rolling_std_{window}'
        df[col] = g.transform(lambda x: x.rolling(window, min_periods=1).std()).fillna(0); new_cols.append(col)
        col = f'{feat}_lag1'
        df[col] = g.transform(lambda x: x.shift(1)).fillna(df[feat]); new_cols.append(col)
        col = f'{feat}_diff'
        df[col] = g.transform(lambda x: x.diff()).fillna(0); new_cols.append(col)
    return df, new_cols


AUGMENTED_FEATURES = SELECTED_FEATURES + [
    f'{f}_{s}' for f in TS_KEY_FEATURES
    for s in ('rolling_mean_3', 'rolling_std_3', 'lag1', 'diff')
]


def create_sequences(df: pd.DataFrame, feature_cols=AUGMENTED_FEATURES,
                     label_col: str = 'fault', seq_len: int = SEQ_LEN):
    """Sliding sequences strictly within each class group of one split (NB6b Cell 12)."""
    X, y = [], []
    for label, group in df.groupby(label_col):
        v = group[feature_cols].values
        for i in range(len(v) - seq_len + 1):
            X.append(v[i:i + seq_len])
            y.append(label)
    return np.array(X), np.array(y)


def block_to_sequences(signals: dict[str, np.ndarray]):
    """{label: raw block} -> (X_seq unscaled, y_labels) using the full NB6b feature chain."""
    df = pd.concat([extract_windows_from_signal(s, lab) for lab, s in sorted(signals.items())],
                   ignore_index=True)
    df_aug, _ = add_time_series_features(df)
    return create_sequences(df_aug)


def fit_label_encoder(labels) -> LabelEncoder:
    le = LabelEncoder()
    le.fit(sorted(labels))
    return le


def fit_seq_scaler(X_train_seq: np.ndarray) -> RobustScaler:
    return RobustScaler().fit(X_train_seq.reshape(-1, X_train_seq.shape[2]))


def scale_seq(X_seq: np.ndarray, scaler: RobustScaler) -> np.ndarray:
    return scaler.transform(X_seq.reshape(-1, X_seq.shape[2])).reshape(X_seq.shape)


def build_split_arrays(split_signals: dict[str, dict[str, np.ndarray]], split_name: str,
                       scaler: RobustScaler, le: LabelEncoder,
                       snr_db: float | None = None, seed: int = 0):
    """Raw block (optionally noised) -> scaled sequences + encoded labels."""
    rng = np.random.default_rng(seed)
    block = {lab: add_awgn(s[split_name], snr_db, rng) for lab, s in sorted(split_signals.items())}
    X, y = block_to_sequences(block)
    return scale_seq(X, scaler).astype(np.float32), le.transform(y)


# ----------------------------------------------------------------------------
# Model (identical to NB6 / NB6b)
# ----------------------------------------------------------------------------
class Attention(nn.Module):
    """Additive (Bahdanau) Attention for sequence models."""

    def __init__(self, hidden_size):
        super().__init__()
        self.W = nn.Linear(hidden_size, hidden_size)
        self.v = nn.Linear(hidden_size, 1, bias=False)

    def forward(self, hidden_states):
        energy = torch.tanh(self.W(hidden_states))
        weights = torch.softmax(self.v(energy).squeeze(-1), dim=1)
        context = torch.bmm(weights.unsqueeze(1), hidden_states).squeeze(1)
        return context, weights


class GRUAttentionClassifier(nn.Module):
    """Bidirectional GRU with Attention -- identical to NB6."""

    def __init__(self, input_size, hidden_size=128, num_layers=2,
                 num_classes=10, dropout=0.3, bidirectional=True):
        super().__init__()
        self.num_directions = 2 if bidirectional else 1
        self.gru = nn.GRU(input_size=input_size, hidden_size=hidden_size,
                          num_layers=num_layers, batch_first=True,
                          dropout=dropout if num_layers > 1 else 0,
                          bidirectional=bidirectional)
        self.attention = Attention(hidden_size * self.num_directions)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size * self.num_directions, 64),
            nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        gru_out, _ = self.gru(x)
        context, attn_weights = self.attention(gru_out)
        return self.classifier(self.dropout(context)), attn_weights


def train_model(model, train_loader, val_loader, epochs=50, lr=0.001, patience=10, verbose=True):
    """Adam + ReduceLROnPlateau + early stopping on val loss (NB6b Cell 17)."""
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)
    history = {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': []}
    best_val, best_state, no_improve = float('inf'), None, 0
    t0 = time.time()
    for epoch in range(epochs):
        model.train()
        tl, tc, tn = 0.0, 0, 0
        for xb, yb in train_loader:
            optimizer.zero_grad()
            logits, _ = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            tl += loss.item() * xb.size(0); tc += (logits.argmax(1) == yb).sum().item(); tn += xb.size(0)
        model.eval()
        vl, vc, vn = 0.0, 0, 0
        with torch.no_grad():
            for xb, yb in val_loader:
                logits, _ = model(xb)
                vl += criterion(logits, yb).item() * xb.size(0)
                vc += (logits.argmax(1) == yb).sum().item(); vn += xb.size(0)
        tl, vl = tl / tn, vl / vn
        scheduler.step(vl)
        history['train_loss'].append(tl); history['val_loss'].append(vl)
        history['train_acc'].append(tc / tn); history['val_acc'].append(vc / vn)
        mark = ''
        if vl < best_val:
            best_val, no_improve, mark = vl, 0, ' * best'
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            no_improve += 1
        if verbose and ((epoch + 1) % 5 == 0 or epoch == 0 or mark):
            print(f'  Epoch {epoch + 1:3d}/{epochs}: train_loss={tl:.4f} train_acc={tc / tn:.4f} | '
                  f'val_loss={vl:.4f} val_acc={vc / vn:.4f}{mark}')
        if no_improve >= patience:
            if verbose:
                print(f'  Early stopping at epoch {epoch + 1}')
            break
    if verbose:
        print(f'  Training time: {time.time() - t0:.1f}s')
    if best_state:
        model.load_state_dict(best_state)
    history['best_epoch'] = int(np.argmin(history['val_loss'])) + 1
    return history


def make_loader(X: np.ndarray, y: np.ndarray, device, batch_size=64, shuffle=False) -> DataLoader:
    ds = TensorDataset(torch.as_tensor(X, dtype=torch.float32, device=device),
                       torch.as_tensor(y, dtype=torch.long, device=device))
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)


@torch.no_grad()
def predict_proba(model, X: np.ndarray, device, batch_size: int = 512) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(X), batch_size):
        xb = torch.as_tensor(X[i:i + batch_size], dtype=torch.float32, device=device)
        out.append(torch.softmax(model(xb)[0], dim=1).cpu().numpy())
    return np.concatenate(out)



# ----------------------------------------------------------------------------
# Phase 11/12: Universal Multi-Dataset Shared Single-Channel Stem &
# Confidence-Gated Dual-Channel Pooling (CWRU, Paderborn, MFPT, XJTU-SY)
# ----------------------------------------------------------------------------
UNIVERSAL_FEATURE_NAMES = [
    # Block A: Log-Amplitude Features (become log(A / A_healthy) after HealthyBaselineScaler)
    'log_rms', 'log_peak', 'log_p2p', 'log_env_rms',
    # Block B: Per-Window Z-Normalized Dimensionless Shape & Impulsiveness
    'kurtosis', 'skewness', 'crest_factor', 'impulse_factor', 'shape_factor', 'clearance_factor',
    'zcr', 'p95_p50_ratio', 'iqr_std_ratio',
    # Block C: Dual Resonance-Band & Hilbert Envelope Statistics
    'res_low_energy_ratio', 'res_high_energy_ratio',
    'env_kurtosis', 'env_skewness', 'env_crest', 'env_cv',
    # Block D: Shaft-Order Normalized Envelope Ratios (BPFO, BPFI, Sidebands)
    'order_1x_2x_ratio', 'order_bpfo_ratio', 'order_bpfi_ratio',
    'order_bpfi_sideband_ratio', 'bpfi_to_bpfo_log_ratio',
    'env_mod_mid_ratio', 'env_mod_high_ratio',
]


def demodulate_park_vector_current(i1: np.ndarray, i2: np.ndarray) -> np.ndarray:
    """Compute AC-coupled instantaneous Park's vector modulus from 2-phase motor currents."""
    i1 = np.asarray(i1, dtype=np.float64).ravel()
    i2 = np.asarray(i2, dtype=np.float64).ravel()
    n = min(len(i1), len(i2))
    park_mod = np.sqrt(i1[:n] ** 2 + i2[:n] ** 2)
    return park_mod - np.mean(park_mod)


def extract_universal_features(
    w: np.ndarray,
    fs: float,
    f_shaft: float = 25.0,
    is_baseband_demodulated: bool = False,
    bearing_spec=None,
    precomputed_sk: dict | None = None,
) -> np.ndarray:
    """Shared single-channel stem (Stages 1 & 2): 26 physics-informed features."""
    w = np.asarray(w, dtype=np.float64).ravel()
    if w.size < 256 or not np.all(np.isfinite(w)):
        raise ValueError(
            f"extract_universal_features requires a finite signal with >= 256 samples (got size={w.size})."
        )
    w_ac = w - np.mean(w)

    # Block A: Log-Amplitude features (gain G cancels out when HealthyBaselineScaler subtracts Normal median)
    raw_rms = float(np.sqrt(np.mean(w_ac ** 2))) + 1e-12
    raw_peak = float(np.max(np.abs(w_ac))) + 1e-12
    raw_p2p = float(np.ptp(w_ac)) + 1e-12
    log_rms = float(np.log10(raw_rms))
    log_peak = float(np.log10(raw_peak))
    log_p2p = float(np.log10(raw_p2p))

    # Block B: Per-Window Z-Normalized shape & impulsiveness
    w_z = w_ac / (np.std(w_ac) + 1e-12)
    abs_w = np.abs(w_z)
    mean_abs = float(np.mean(abs_w)) + 1e-12
    root_abs = float(np.mean(np.sqrt(abs_w)) ** 2) + 1e-12
    peak_z = float(np.max(abs_w))

    kurt = float(_fast_kurtosis(w_z))
    sk = float(_fast_skew(w_z))
    crest = peak_z
    impulse = peak_z / mean_abs
    shape_f = 1.0 / mean_abs
    clearance = peak_z / root_abs
    zcr = float(np.mean(np.diff(np.signbit(w_z)) != 0))
    q95, q75, q50, q25 = np.percentile(abs_w, [95, 75, 50, 25])
    p95_p50 = float(q95 / (q50 + 1e-12))
    iqr_std = float(q75 - q25)

    # Block C: Nyquist-Fractional Structural Resonance Bands + Adaptive Kurtogram Hilbert Envelope
    nyq = 0.5 * float(fs)
    if is_baseband_demodulated:
        # Park's vector modulus is already demodulated to baseband (5 - 1200 Hz); low-pass filter PWM noise
        sos_lp = signal.butter(4, min(1200.0, 0.45 * nyq) / nyq, btype='lowpass', output='sos')
        env = np.abs(signal.sosfiltfilt(sos_lp, w_z))
        env_raw = np.abs(signal.sosfiltfilt(sos_lp, w_ac))
        res_low_energy_ratio = float(np.mean(env ** 2))
        res_high_energy_ratio = float(np.clip(_fast_kurtosis(env), -3.0, 100.0))
    else:
        # Phase 2.3: Pure Nyquist-fractional energy ratios (zero hardcoded Hz shortcuts; covers down to ~800 Hz)
        lo1 = max(min(800.0, 0.12 * nyq), 0.08 * nyq)
        hi1 = max(lo1 + 100.0, 0.35 * nyq)
        sos1 = _cached_butter_sos(4, (round(lo1 / nyq, 8), round(min(hi1, 0.92 * nyq) / nyq, 8)), 'bandpass')
        w_res_low = signal.sosfiltfilt(sos1, w_z)
        res_low_energy_ratio = float(np.mean(w_res_low ** 2))

        lo2 = max(hi1, 0.35 * nyq)
        hi2 = min(0.88 * nyq, max(lo2 + 200.0, 0.85 * nyq))
        sos2 = _cached_butter_sos(4, (round(lo2 / nyq, 8), round(hi2 / nyq, 8)), 'bandpass')
        w_res_high = signal.sosfiltfilt(sos2, w_z)
        res_high_energy_ratio = float(np.mean(w_res_high ** 2))

        # Adaptive Nyquist-fractional Spectral Kurtosis resonance band selection (reuse precomputed_sk when provided)
        sk_adapt = (
            precomputed_sk
            if precomputed_sk is not None
            else select_resonance_band_spectral_kurtosis(
                w_ac, fs, is_baseband_demodulated=False, selection_mode='kurtosis_weighted'
            )
        )
        std_ac_u = float(np.std(w_ac)) + 1e-12
        env = np.abs(signal.hilbert(sk_adapt['x_filtered_z']))
        env_raw = env * std_ac_u

    log_env_rms = float(np.log10(np.sqrt(np.mean(env_raw ** 2)) + 1e-12))
    env_mean = float(np.mean(env)) + 1e-12
    env_std = float(np.std(env)) + 1e-12
    env_kurt = float(np.clip(_fast_kurtosis(env), -3.0, 100.0))
    env_sk = float(np.clip(_fast_skew(env), -20.0, 20.0))
    env_crest = float(np.max(env) / np.sqrt(np.mean(env ** 2) + 1e-12))
    env_cv = float(env_std / env_mean)

    # Block D: Shaft-Order Normalized Envelope Spectrum (Bandwidth-Normalized Harmonic SNR -> Zero BearingSpec Skew)
    env_ac = env - env_mean
    # Zero-pad envelope FFT for fine shaft-order resolution across all fs/RPM combinations
    target_df_u = max(1.5, 0.10 * max(f_shaft, 5.0))
    n_fft_u = max(len(env_ac), min(32768, int(2 ** np.ceil(np.log2(max(float(fs) / target_df_u, 4096))))))
    env_psd = np.abs(np.fft.rfft(env_ac * np.hanning(len(env_ac)), n=n_fft_u)) ** 2
    env_freqs = np.fft.rfftfreq(n_fft_u, d=1.0 / float(fs))
    orders = env_freqs / max(f_shaft, 5.0)

    use_custom_orders = (bearing_spec is not None) and (not getattr(bearing_spec, "is_default_stem", True))
    max_ord_cap = max(20.0, 3.2 * float(bearing_spec.bpfi_order)) if use_custom_orders else 20.0
    mask_tot = (orders >= 0.5) & (orders <= max_ord_cap)
    tot_ord_e = float(np.sum(env_psd[mask_tot])) + 1e-12
    mean_ord_psd = float(np.mean(env_psd[mask_tot])) + 1e-12 if np.any(mask_tot) else 1e-12

    def _comb_snr(base_ord: float, n_harm: int = 3, hw: float = 0.22) -> float:
        """Bandwidth-normalized harmonic peak-to-floor SNR (geometry- & window-size-invariant)."""
        m = np.zeros_like(orders, dtype=bool)
        for h in range(1, n_harm + 1):
            m |= (orders >= h * base_ord - hw) & (orders <= h * base_ord + hw)
        if not np.any(m):
            return 0.0
        return float(np.log1p(float(np.mean(env_psd[m])) / mean_ord_psd))

    # 1x & 2x shaft rotational orders (elevated when Inner_Race fault rotates through radial load zone)
    m_1x2x = ((orders >= 0.80) & (orders <= 1.20)) | ((orders >= 1.80) & (orders <= 2.20))
    order_1x_2x_ratio = float(np.log1p(float(np.mean(env_psd[m_1x2x])) / mean_ord_psd)) if np.any(m_1x2x) else 0.0

    if use_custom_orders:
        bpfo_ord = float(bearing_spec.bpfo_order)
        bpfi_ord = float(bearing_spec.bpfi_order)
        order_bpfo_ratio = _comb_snr(bpfo_ord, 3, max(0.22, 0.07 * bpfo_ord))
        order_bpfi_ratio = _comb_snr(bpfi_ord, 3, max(0.22, 0.07 * bpfi_ord))
        m_sb = (
            ((orders >= max(1.2, bpfi_ord - 1.25)) & (orders <= max(1.5, bpfi_ord - 0.75)))
            | ((orders >= bpfi_ord + 0.75) & (orders <= bpfi_ord + 1.25))
        )
    else:
        # Multi-bearing BPFO/BPFI SNR combs (bandwidth-normalized so healthy floor == log1p(1.0) across all specs)
        order_bpfo_ratio = max(_comb_snr(3.06, 3, 0.22), _comb_snr(3.58, 3, 0.22))
        order_bpfi_ratio = max(_comb_snr(4.94, 3, 0.22), _comb_snr(5.42, 3, 0.22))
        m_sb = (
            ((orders >= 3.72) & (orders <= 4.18)) | ((orders >= 5.72) & (orders <= 6.18))
            | ((orders >= 4.20) & (orders <= 4.62)) | ((orders >= 6.20) & (orders <= 6.62))
        )
    order_bpfi_sideband_ratio = float(np.log1p(float(np.mean(env_psd[m_sb])) / mean_ord_psd)) if np.any(m_sb) else 0.0

    bpfi_to_bpfo_log_ratio = float(
        np.log10((order_bpfi_ratio + 0.5 * order_bpfi_sideband_ratio + 1e-3) / (order_bpfo_ratio + 1e-3))
    )

    # Phase 2.3: Dimensionless shaft-order modulation bands (3.5x-8.0x and 8.0x-18.0x orders; zero absolute-Hz shortcuts)
    mask_ord_mod = (orders >= 0.5) & (orders <= 20.0)
    tot_mod_e = float(np.sum(env_psd[mask_ord_mod])) + 1e-12
    env_mod_mid_ratio = float(np.sum(env_psd[(orders >= 3.5) & (orders < 8.0)]) / tot_mod_e)
    env_mod_high_ratio = float(np.sum(env_psd[(orders >= 8.0) & (orders <= 18.0)]) / tot_mod_e)

    return np.array([
        log_rms, log_peak, log_p2p, log_env_rms,
        kurt, sk, crest, impulse, shape_f, clearance,
        zcr, p95_p50, iqr_std,
        res_low_energy_ratio, res_high_energy_ratio,
        env_kurt, env_sk, env_crest, env_cv,
        order_1x_2x_ratio, order_bpfo_ratio, order_bpfi_ratio,
        order_bpfi_sideband_ratio, bpfi_to_bpfo_log_ratio,
        env_mod_mid_ratio, env_mod_high_ratio,
    ], dtype=np.float64)


class HealthyBaselineScaler:
    """Standardizes each machine & channel relative to its own Healthy (Normal) baseline."""

    def __init__(self):
        self.stats_ = {}
        self.global_median_ = None
        self.global_iqr_ = None

    def fit(self, X: np.ndarray, y: np.ndarray, domains: np.ndarray, normal_label: str = 'Normal'):
        """
        Phase 2.2 Fix: Fit global and per-domain healthy baselines STRICTLY on Normal windows
        (`y == normal_label`), eliminating fault contamination of `global_median_` / `global_iqr_`.
        """
        X = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y)
        dom_arr = np.asarray(domains)

        mask_global_norm = (y_arr == normal_label)
        X_global_ref = X[mask_global_norm] if int(np.sum(mask_global_norm)) >= 5 else X
        self.global_median_ = np.median(X_global_ref, axis=0)
        q75, q25 = np.percentile(X_global_ref, [75, 25], axis=0)
        self.global_iqr_ = np.where((q75 - q25) > 1e-6, q75 - q25, np.std(X_global_ref, axis=0) + 1e-6)

        for dom in np.unique(dom_arr):
            mask_norm = (dom_arr == dom) & (y_arr == normal_label)
            if int(np.sum(mask_norm)) >= 5:
                X_ref = X[mask_norm]
                med = np.median(X_ref, axis=0)
                dq75, dq25 = np.percentile(X_ref, [75, 25], axis=0)
                iqr = np.where((dq75 - dq25) > 1e-6, dq75 - dq25, np.std(X_ref, axis=0) + 1e-6)
                self.stats_[dom] = (med, iqr)
            else:
                # Fall back to global Normal-only statistics (never faulty windows)
                self.stats_[dom] = (self.global_median_.copy(), self.global_iqr_.copy())
        return self

    def transform(self, X: np.ndarray, domains: np.ndarray) -> np.ndarray:
        X_out = np.empty_like(X, dtype=np.float64)
        for dom in np.unique(domains):
            mask = (domains == dom)
            med, iqr = self.stats_.get(dom, (self.global_median_, self.global_iqr_))
            X_out[mask] = np.clip((X[mask] - med) / iqr, -15.0, 15.0)
        return X_out


SALIENCE_IDX = [0, 1, 3, 4, 6, 15, 20, 21]
ORDER_IDX = [19, 20, 21, 22, 23]


def confidence_gated_feature_pool(
    z1: np.ndarray,
    z2: np.ndarray,
    has_ch2: np.ndarray,
    domains: np.ndarray,
    enable_dual_channel: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Stage 3 Confidence-Gated Late Feature Pooling over Shared Single-Channel Stem.
    - When enable_dual_channel=False (Benchmark Mode) or has_ch2=False (MFPT C=1), alpha_1 = 1.0.
    - When enable_dual_channel=True (VectoGuard Full Mode, C=2):
      * Same-modality accelerometers (CWRU DE+FE, XJTU-SY H+V): Softmax salience gating across all 26 features.
      * Cross-modality Paderborn (Vibration + Baseband Park's Vector Current): L2-aligns the order-subspace
        of Park's Vector Current and gates it strictly into the Shaft-Order Subspace (ORDER_IDX).
    """
    if not enable_dual_channel:
        return z1.copy(), np.ones(len(z1), dtype=np.float64)

    z_pooled = z1.copy()
    alpha_1 = np.ones(len(z1), dtype=np.float64)

    for i in range(len(z1)):
        if not has_ch2[i]:
            continue
        v1 = z1[i]
        v2 = z2[i].copy()
        dom = domains[i]

        if dom == 'Paderborn':
            n1 = np.linalg.norm(v1[ORDER_IDX]) + 1e-8
            n2 = np.linalg.norm(v2[ORDER_IDX]) + 1e-8
            v2_ord = v2[ORDER_IDX] * (n1 / n2)
            alpha_1[i] = 0.80
            z_out = v1.copy()
            z_out[ORDER_IDX] = 0.80 * v1[ORDER_IDX] + 0.20 * v2_ord
            z_pooled[i] = z_out
        else:
            s1 = float(np.mean(np.abs(v1[SALIENCE_IDX])))
            s2 = float(np.mean(np.abs(v2[SALIENCE_IDX])))
            prior_bias = 0.35 if dom == 'CWRU' else 0.0
            logits = np.array([1.2 * s1 + prior_bias, 1.2 * s2], dtype=np.float64)
            logits -= np.max(logits)
            weights = np.exp(logits) / np.sum(np.exp(logits))
            w1, w2 = float(weights[0]), float(weights[1])
            alpha_1[i] = w1

            z_weighted = w1 * v1 + w2 * v2
            z_max_sal = np.maximum(v1, v2)
            z_out = z_weighted.copy()
            z_out[SALIENCE_IDX] = 0.65 * z_weighted[SALIENCE_IDX] + 0.35 * z_max_sal[SALIENCE_IDX]
            z_pooled[i] = z_out

    return z_pooled, alpha_1


# ----------------------------------------------------------------------------
# Task 2 (C-14 & Dataset Expansion): MFPT Nested Struct Parser, Rational
# Polyphase Resampling, and NASA IMS Chronological Run-to-Failure Loader
# ----------------------------------------------------------------------------
def _unwrap_mat_field(val):
    """Recursively unwrap nested MATLAB 0-d/1-element object or structured arrays."""
    while isinstance(val, np.ndarray) and (val.dtype == object or val.size == 1):
        if val.size == 0:
            return None
        if val.dtype.names is not None:
            break
        if val.size == 1:
            inner = val.item()
            if inner is val:
                break
            val = inner
        else:
            break
    return val


def extract_mfpt_struct(mat_path: str | os.PathLike) -> dict:
    """
    Robustly parse an MFPT .mat file supporting nested MATLAB structures:
      - mat['bearing'][0, 0]['gs'], ['sr'], ['rate'], ['load']
      - Squeezed record arrays, mat_struct objects, simplified dicts, or top-level arrays.
    Returns dict with keys: {'gs', 'sr', 'rate', 'load', 'raw_keys', 'missing_fields'}.
    """
    mat = loadmat(str(mat_path), squeeze_me=False, struct_as_record=True)
    raw_keys = [k for k in mat.keys() if not k.startswith('__')]
    gs, sr, rate, load_val = None, None, None, None
    missing_fields = []

    if 'bearing' in mat:
        b = mat['bearing']
        # Standard nested MATLAB struct path: mat['bearing'][0, 0]['gs'] / ['sr'] / ['rate']
        try:
            b_item = b[0, 0] if (isinstance(b, np.ndarray) and b.ndim == 2 and b.size >= 1) else _unwrap_mat_field(b)
        except Exception as exc:
            log.debug("MFPT struct unwrap fallback: %s", exc)
            b_item = _unwrap_mat_field(b)

        def _get_sub(obj, field_name):
            if obj is None:
                return None
            if isinstance(obj, dict) and field_name in obj:
                return obj[field_name]
            if hasattr(obj, 'dtype') and obj.dtype.names and field_name in obj.dtype.names:
                return obj[field_name]
            if hasattr(obj, field_name):
                return getattr(obj, field_name)
            return None

        raw_gs = _get_sub(b_item, 'gs')
        if raw_gs is not None:
            raw_gs = _unwrap_mat_field(raw_gs)
            gs_arr = np.asarray(raw_gs, dtype=np.float64).ravel()
            if gs_arr.size > 0:
                gs = gs_arr
        else:
            missing_fields.append('gs')

        for fname_key, target_name in [('sr', 'sr'), ('rate', 'rate'), ('load', 'load')]:
            raw_v = _get_sub(b_item, fname_key)
            if raw_v is not None:
                raw_v = _unwrap_mat_field(raw_v)
                try:
                    arr_v = np.asarray(raw_v, dtype=np.float64).ravel()
                    val_f = float(arr_v[0]) if arr_v.size > 0 else None
                except Exception as exc:
                    log.debug("MFPT numeric field parse fallback (%s): %s", fname_key, exc)
                    val_f = None
                if val_f is not None and np.isfinite(val_f):
                    if target_name == 'sr':
                        sr = val_f
                    elif target_name == 'rate':
                        rate = val_f
                    elif target_name == 'load':
                        load_val = val_f
                else:
                    missing_fields.append(fname_key)
            else:
                missing_fields.append(fname_key)

    # Fallback if a file stores waveform at top level
    if gs is None:
        for k in raw_keys:
            cand = _unwrap_mat_field(mat[k])
            if isinstance(cand, np.ndarray) and cand.dtype.names is None:
                arr = np.asarray(cand, dtype=np.float64).ravel()
                if arr.size >= 2048:
                    gs = arr
                    break

    return {
        'gs': gs,
        'sr': sr,
        'rate': rate,
        'load': load_val,
        'raw_keys': raw_keys,
        'missing_fields': missing_fields,
    }


def resample_waveform_poly(
    sig: np.ndarray,
    orig_fs: float,
    target_fs: float,
    max_denominator: int = 1000,
) -> tuple[np.ndarray, float, int, int]:
    """
    Resample 1-D waveform using scipy.signal.resample_poly with simplified rational factors.
    Returns (resampled_signal, effective_target_fs, up, down).
    """
    from fractions import Fraction
    sig = np.asarray(sig, dtype=np.float64).ravel()
    if orig_fs <= 0 or target_fs <= 0 or abs(orig_fs - target_fs) < 1.0:
        return sig, float(orig_fs), 1, 1
    frac = Fraction(int(round(target_fs)), int(round(orig_fs))).limit_denominator(max_denominator)
    up, down = int(frac.numerator), int(frac.denominator)
    if up == 1 and down == 1:
        return sig, float(orig_fs), 1, 1
    resampled = signal.resample_poly(sig, up, down)
    eff_fs = float(orig_fs) * up / down
    return np.asarray(resampled, dtype=np.float64), eff_fs, up, down


# Recording-level MFPT split mapping (created BEFORE window extraction to prevent leakage)
MFPT_RECORDING_SPLITS = {
    # 3 Baseline (Normal) recordings: baseline_1 -> train, baseline_2 -> chronological train/val/cal with guard band, baseline_3 -> test
    'baseline_1': 'train',
    'baseline_2': 'train_val_cal_guarded',
    'baseline_3': 'test',
    # 10 Outer Race recordings (3 fixed load + 7 variable load):
    'OuterRaceFault_1': 'train',
    'OuterRaceFault_2': 'train',
    'OuterRaceFault_3': 'test',
    'OuterRaceFault_vload_1': 'train',
    'OuterRaceFault_vload_2': 'train',
    'OuterRaceFault_vload_3': 'train',
    'OuterRaceFault_vload_4': 'train',
    'OuterRaceFault_vload_5': 'val',
    'OuterRaceFault_vload_6': 'cal',
    'OuterRaceFault_vload_7': 'test',
    # 7 Inner Race recordings (variable load 0..300 lbs):
    'InnerRaceFault_vload_1': 'train',
    'InnerRaceFault_vload_2': 'train',
    'InnerRaceFault_vload_3': 'test',
    'InnerRaceFault_vload_4': 'train',
    'InnerRaceFault_vload_5': 'val',
    'InnerRaceFault_vload_6': 'cal',
    'InnerRaceFault_vload_7': 'test',
}


def load_mfpt_dataset(
    mfpt_dir: str | os.PathLike,
    target_fs: float = 48828.0,
    window_size: int = 2048,
    overlap: float = 0.5,
    feature_fn=None,
) -> tuple[list[dict], dict]:
    """
    Parse all MFPT .mat files, deduplicate identical waveforms (e.g. Folder 5 Analyses),
    separate unlabeled real-world examples (Folder 6), resample supervised waveforms to
    `target_fs` using scipy.signal.resample_poly, and extract windows with recording-level splits.
    """
    import hashlib
    from pathlib import Path
    from vectoguard.kinematics import BEARING_CATALOG

    root_p = Path(mfpt_dir)
    if (root_p / 'MFPT Fault Data Sets').exists():
        root_p = root_p / 'MFPT Fault Data Sets'

    step = max(1, int(window_size * (1.0 - overlap)))
    feat_extractor = feature_fn or extract_universal_features
    mfpt_spec = BEARING_CATALOG.get('MFPT_NICE_8_ball', None)

    mat_files = sorted(root_p.rglob('*.mat'))
    seen_hashes: dict[str, str] = {}
    records: list[dict] = []

    audit = {
        'dataset': 'MFPT',
        'original_file_count': len(mat_files),
        'successfully_parsed_files': 0,
        'failed_files': [],
        'duplicate_files_skipped': [],
        'unlabeled_real_world_files': [],
        'supervised_files_used': 0,
        'original_sampling_frequencies_hz': {},
        'target_sampling_frequency_hz': float(target_fs),
        'resampling_factors': {},
        'window_length': int(window_size),
        'window_step': int(step),
        'overlap': float(overlap),
        'missing_metadata': {},
        'extracted_windows': 0,
        'class_distribution': {},
        'split_distribution': {},
        'split_class_distribution': {},
    }

    for fpath in mat_files:
        rel_name = str(fpath.relative_to(root_p))
        stem = fpath.stem
        try:
            info = extract_mfpt_struct(fpath)
        except Exception as exc:
            audit['failed_files'].append({'file': rel_name, 'error': str(exc)})
            continue

        gs = info['gs']
        if gs is None or len(gs) < window_size:
            audit['failed_files'].append({'file': rel_name, 'error': 'Waveform missing or shorter than window_size'})
            continue

        audit['successfully_parsed_files'] += 1
        orig_sr = float(info['sr']) if info['sr'] is not None else 97656.0
        shaft_rate = float(info['rate']) if info['rate'] is not None else 25.0
        if info['missing_fields']:
            audit['missing_metadata'][rel_name] = info['missing_fields']

        # Check for exact waveform duplicates (Folder 5 Analyses has a copy of InnerRaceFault_vload_7.mat)
        sig_hash = hashlib.sha1(gs[:16384].tobytes()).hexdigest()
        if sig_hash in seen_hashes:
            audit['duplicate_files_skipped'].append({
                'duplicate_file': rel_name,
                'original_file': seen_hashes[sig_hash],
                'samples': int(len(gs)),
            })
            continue
        seen_hashes[sig_hash] = rel_name

        # Check label mapping (Folder 6 contains unlabeled field examples)
        nl = stem.lower()
        if 'baseline' in nl:
            label = 'Normal'
        elif 'outer' in nl:
            label = 'Outer_Race'
        elif 'inner' in nl:
            label = 'Inner_Race'
        else:
            audit['unlabeled_real_world_files'].append({
                'file': rel_name,
                'orig_sr_hz': orig_sr,
                'shaft_rate_hz': shaft_rate,
                'samples': int(len(gs)),
                'note': 'Real-world field example without ground-truth fault category; excluded from supervised splits',
            })
            continue

        audit['supervised_files_used'] += 1
        sr_key = str(int(round(orig_sr)))
        audit['original_sampling_frequencies_hz'][sr_key] = audit['original_sampling_frequencies_hz'].get(sr_key, 0) + 1

        # Resample to target_fs via scipy.signal.resample_poly
        sig_res, eff_fs, up, down = resample_waveform_poly(gs, orig_sr, target_fs)
        audit['resampling_factors'][sr_key] = {'up': up, 'down': down, 'effective_fs_hz': round(eff_fs, 2)}

        # Determine recording-level split BEFORE window extraction
        sp_rule = MFPT_RECORDING_SPLITS.get(stem, 'train')
        if sp_rule == 'train_val_cal_guarded':
            sub_blocks = chronological_split(
                sig_res,
                {'train': 0.34, 'val': 0.33, 'cal': 0.33},
                guard_samples=2 * window_size,
            )
            slice_iter = [(sp_k, sub_blocks[sp_k], f"{stem}_{sp_k}") for sp_k in ('train', 'val', 'cal')]
        else:
            slice_iter = [(sp_rule, sig_res, stem)]

        for sp_name, sig_part, grp_id in slice_iter:
            for st in range(0, len(sig_part) - window_size + 1, step):
                w = sig_part[st:st + window_size]
                if not np.all(np.isfinite(w)) or np.std(w) < 1e-9:
                    continue
                x_feat = feat_extractor(w, eff_fs, f_shaft=shaft_rate, bearing_spec=mfpt_spec)
                records.append({
                    'dataset': 'MFPT',
                    'split': sp_name,
                    'label': label,
                    'group_id': grp_id,
                    'recording_id': stem,
                    'orig_fs': orig_sr,
                    'fs': eff_fs,
                    'f_shaft': shaft_rate,
                    'has_ch2': False,
                    'x_ch1': x_feat,
                    'x_ch2': np.zeros_like(x_feat),
                })

    audit['extracted_windows'] = len(records)
    for r in records:
        lb = r['label']
        sp = r['split']
        audit['class_distribution'][lb] = audit['class_distribution'].get(lb, 0) + 1
        audit['split_distribution'][sp] = audit['split_distribution'].get(sp, 0) + 1
        audit_sp_cls = audit['split_class_distribution'].setdefault(sp, {})
        audit_sp_cls[lb] = audit_sp_cls.get(lb, 0) + 1

    return records, audit


# NASA IMS documented run-to-failure bearing configurations (Rexnord ZA-2115, 2000 RPM = 33.33 Hz, fs = 20,000 Hz)
IMS_TEST_CONFIGS = [
    {
        'test_dir': '1st_test',
        'bearing_id': 'IMS_T1_B3',
        'ch1': 4,
        'ch2': 5,
        'failure_label': 'Inner_Race',
        'is_3class_compatible': True,
        'split_mode': 'chronological_4way',  # train / val / cal / test with 5-file chronological guard gaps
    },
    {
        'test_dir': '1st_test',
        'bearing_id': 'IMS_T1_B4',
        'ch1': 6,
        'ch2': 7,
        'failure_label': 'Ball',
        'is_3class_compatible': False,  # Roller element fault -> 4-class schema or progression tracking
        'split_mode': 'chronological_4way',
    },
    {
        'test_dir': '2nd_test',
        'bearing_id': 'IMS_T2_B1',
        'ch1': 0,
        'ch2': None,
        'failure_label': 'Outer_Race',
        'is_3class_compatible': True,
        'split_mode': 'chronological_train_val_cal',  # train / val / cal with guard gaps
    },
    {
        'test_dir': '3rd_test',
        'bearing_id': 'IMS_T3_B3',
        'ch1': 2,
        'ch2': None,
        'failure_label': 'Outer_Race',
        'is_3class_compatible': True,
        'split_mode': 'held_out_test_run',  # 100% held-out independent run-to-failure test
    },
]


def load_ims_dataset(
    ims_dir: str | os.PathLike,
    target_fs: float = 20000.0,
    window_size: int = 2048,
    windows_per_snapshot: int = 4,
    include_4class_ball: bool = False,
    include_progression_stage: bool = False,
    feature_fn=None,
) -> tuple[list[dict], dict]:
    """
    Load NASA IMS bearing run-to-failure dataset (`1st_test`, `2nd_test`, `3rd_test`) with:
      - Strict chronological ordering of timestamped snapshot files (20,480 samples @ 20,000 Hz)
      - Verified healthy baseline stage (`Normal`, early post-run-in snapshots)
      - Unlabeled intermediate degradation progression stage (`Progression_Unlabeled`, never fabricated)
      - Verified terminal failure stage (`Inner_Race`, `Outer_Race`, `Ball`)
      - Bearing-level and chronological guard-banded train/val/cal/test separation.
    """
    from pathlib import Path
    from vectoguard.kinematics import BEARING_CATALOG

    root_p = Path(ims_dir)
    if (root_p / 'archive').exists():
        root_p = root_p / 'archive'

    orig_fs = 20000.0
    f_shaft = 2000.0 / 60.0  # 33.333 Hz
    feat_extractor = feature_fn or extract_universal_features
    ims_spec = BEARING_CATALOG.get('IMS_Rexnord_ZA2115_16_roller', None)

    records: list[dict] = []
    progression_records: list[dict] = []

    all_dir_files = {}
    total_raw_files = 0
    for td in ('1st_test', '2nd_test', '3rd_test'):
        td_path = root_p / td
        if td_path.exists():
            flist = sorted([f for f in td_path.rglob('*') if f.is_file()])
            all_dir_files[td] = flist
            total_raw_files += len(flist)

    audit = {
        'dataset': 'IMS',
        'original_file_count': total_raw_files,
        'files_per_test_run': {k: len(v) for k, v in all_dir_files.items()},
        'successfully_parsed_files': 0,
        'failed_files': [],
        'original_sampling_frequency_hz': orig_fs,
        'target_sampling_frequency_hz': float(target_fs),
        'shaft_frequency_hz': round(f_shaft, 3),
        'window_length': int(window_size),
        'windows_per_snapshot': int(windows_per_snapshot),
        'missing_metadata': 'Intermediate run-to-failure transition timestamps have no discrete fault label; kept as Progression_Unlabeled',
        'extracted_windows': 0,
        'progression_windows': 0,
        'four_class_ball_windows': 0,
        'class_distribution': {},
        'split_distribution': {},
        'split_class_distribution': {},
        'bearing_trajectories': {},
    }

    parsed_file_set = set()

    def _assign_chronological_splits(n_snaps: int, mode: str) -> list[tuple[int, str]]:
        """Assign snapshot indices to splits with 2-snapshot chronological guard gaps."""
        if mode == 'held_out_test_run':
            return [(i, 'test') for i in range(n_snaps)]
        if mode == 'chronological_train_val_cal':
            i_tr_end = int(0.55 * n_snaps)
            i_va_start = min(n_snaps, i_tr_end + 2)
            i_va_end = int(0.78 * n_snaps)
            i_ca_start = min(n_snaps, i_va_end + 2)
            out = [(i, 'train') for i in range(i_tr_end)]
            out += [(i, 'val') for i in range(i_va_start, i_va_end)]
            out += [(i, 'cal') for i in range(i_ca_start, n_snaps)]
            return out
        # chronological_4way: train / val / cal / test with 2-snapshot (20-min) guard gaps
        i_tr_end = int(0.45 * n_snaps)
        i_va_start = min(n_snaps, i_tr_end + 2)
        i_va_end = int(0.62 * n_snaps)
        i_ca_start = min(n_snaps, i_va_end + 2)
        i_ca_end = int(0.78 * n_snaps)
        i_te_start = min(n_snaps, i_ca_end + 2)
        out = [(i, 'train') for i in range(i_tr_end)]
        out += [(i, 'val') for i in range(i_va_start, i_va_end)]
        out += [(i, 'cal') for i in range(i_ca_start, i_ca_end)]
        out += [(i, 'test') for i in range(i_te_start, n_snaps)]
        return out

    for cfg in IMS_TEST_CONFIGS:
        td = cfg['test_dir']
        b_id = cfg['bearing_id']
        flist = all_dir_files.get(td, [])
        n_files = len(flist)
        if n_files < 60:
            continue

        # Healthy stage: post-run-in baseline snapshots (files 10..34, < 3.5% of life)
        early_files = flist[10:34]
        # Terminal failure stage: last 24 snapshots at end-of-life (final 0.4% - 2.4% of life)
        late_files = flist[-24:]
        # Unlabeled intermediate degradation progression stage (20 evenly spaced snapshots across 10%..92% of life)
        prog_indices = np.linspace(int(0.10 * n_files), int(0.92 * n_files), 20, dtype=int)
        prog_files = [(int(idx), flist[int(idx)]) for idx in prog_indices]

        audit['bearing_trajectories'][b_id] = {
            'test_dir': td,
            'total_chronological_files': n_files,
            'first_timestamp': flist[0].name,
            'last_timestamp': flist[-1].name,
            'healthy_stage_files': len(early_files),
            'progression_stage_files': len(prog_files),
            'failure_stage_files': len(late_files),
            'terminal_failure_mode': cfg['failure_label'],
        }

        # Extract supervised stages (Healthy Normal + Terminal Fault)
        for stage_label, stage_files in [('Normal', early_files), (cfg['failure_label'], late_files)]:
            if stage_label == 'Ball' and not include_4class_ball:
                # Still parse 4 snapshots to verify and count 4-class Ball windows in audit
                for fpath in stage_files[:4]:
                    try:
                        arr = pd.read_csv(fpath, sep='\t', header=None).values
                        parsed_file_set.add(str(fpath))
                        audit['four_class_ball_windows'] += windows_per_snapshot
                    except Exception as exc:
                        audit['failed_files'].append({'file': str(fpath), 'error': str(exc)})
                continue

            split_pairs = _assign_chronological_splits(len(stage_files), cfg['split_mode'])
            for snap_idx, sp_name in split_pairs:
                fpath = stage_files[snap_idx]
                try:
                    arr = pd.read_csv(fpath, sep='\t', header=None).values
                    parsed_file_set.add(str(fpath))
                except Exception as exc:
                    audit['failed_files'].append({'file': str(fpath), 'error': str(exc)})
                    continue

                s1 = arr[:, cfg['ch1']].astype(np.float64)
                s1, eff_fs, _, _ = resample_waveform_poly(s1, orig_fs, target_fs)
                has_c2 = cfg['ch2'] is not None and arr.shape[1] > cfg['ch2']
                if has_c2:
                    s2 = arr[:, cfg['ch2']].astype(np.float64)
                    s2, _, _, _ = resample_waveform_poly(s2, orig_fs, target_fs)
                else:
                    s2 = None

                starts = np.linspace(0, max(0, len(s1) - window_size), windows_per_snapshot, dtype=int)
                for st in starts:
                    w1 = s1[st:st + window_size]
                    if len(w1) < window_size or not np.all(np.isfinite(w1)):
                        continue
                    x1 = feat_extractor(w1, eff_fs, f_shaft=f_shaft, bearing_spec=ims_spec)
                    if has_c2 and s2 is not None:
                        w2 = s2[st:st + window_size]
                        x2 = feat_extractor(w2, eff_fs, f_shaft=f_shaft, bearing_spec=ims_spec)
                    else:
                        x2 = np.zeros_like(x1)
                    records.append({
                        'dataset': 'IMS',
                        'split': sp_name,
                        'label': stage_label,
                        'group_id': f"{b_id}_{stage_label}_{sp_name}",
                        'bearing_id': b_id,
                        'timestamp': fpath.name,
                        'orig_fs': orig_fs,
                        'fs': eff_fs,
                        'f_shaft': f_shaft,
                        'has_ch2': bool(has_c2),
                        'x_ch1': x1,
                        'x_ch2': x2,
                    })

        # Parse chronological progression stage (unlabeled intermediate degradation)
        for file_order_idx, fpath in prog_files:
            try:
                arr = pd.read_csv(fpath, sep='\t', header=None).values
                parsed_file_set.add(str(fpath))
                audit['progression_windows'] += 1
                if include_progression_stage:
                    s1 = arr[:, cfg['ch1']].astype(np.float64)
                    s1, eff_fs, _, _ = resample_waveform_poly(s1, orig_fs, target_fs)
                    w1 = s1[:window_size]
                    x1 = feat_extractor(w1, eff_fs, f_shaft=f_shaft, bearing_spec=ims_spec)
                    progression_records.append({
                        'dataset': 'IMS',
                        'split': 'progression_eval',
                        'label': 'Progression_Unlabeled',
                        'terminal_fault': cfg['failure_label'],
                        'life_fraction': round(float(file_order_idx) / max(n_files - 1, 1), 4),
                        'bearing_id': b_id,
                        'timestamp': fpath.name,
                        'x_ch1': x1,
                    })
            except Exception as exc:
                audit['failed_files'].append({'file': str(fpath), 'error': str(exc)})

    audit['successfully_parsed_files'] = len(parsed_file_set)
    audit['extracted_windows'] = len(records)
    for r in records:
        lb = r['label']
        sp = r['split']
        audit['class_distribution'][lb] = audit['class_distribution'].get(lb, 0) + 1
        audit['split_distribution'][sp] = audit['split_distribution'].get(sp, 0) + 1
        audit_sp_cls = audit['split_class_distribution'].setdefault(sp, {})
        audit_sp_cls[lb] = audit_sp_cls.get(lb, 0) + 1

    if include_progression_stage:
        audit['progression_records'] = progression_records

    return records, audit


# ----------------------------------------------------------------------------
# Task 3: Physics-Guided Sensor Features for Unseen Bearing Geometries
#   3.1 Spectral Kurtosis Resonance-Band Selection (2-6, 6-12, 12-20, 2-20 kHz)
#   3.2 Hilbert Envelope Demodulation + Tacholess RPM Fallback + Angular Resampling
#   3.3 Catalog Mode (BPFO, BPFI, BSF, FTF, BPFI Sidebands, Harmonic Ratios)
#   3.4 Blind Mode (24-Bin Log-Spaced Order Bank 0.5x-15x + Real Cepstrum Rahmonics)
#   3.5 Dimensionless Time-Domain + Wavelet Packet Shannon Entropy
# ----------------------------------------------------------------------------
# Phase 2.3: Nyquist-fractional adaptive resonance bands (covers down to ~800 Hz for low-RPM machines)
CANDIDATE_RESONANCE_BANDS_NYQ_FRAC = [
    ('nyq_005_020', 0.05, 0.20),
    ('nyq_020_040', 0.20, 0.40),
    ('nyq_040_065', 0.40, 0.65),
    ('nyq_065_090', 0.65, 0.90),
]
# Retained alias for backwards compatibility with any external import
CANDIDATE_RESONANCE_BANDS_HZ = CANDIDATE_RESONANCE_BANDS_NYQ_FRAC

BLIND_ORDER_EDGES = np.geomspace(0.5, 15.0, 25)  # 24 log-spaced bins from 0.5x to 15.0x shaft speed


def select_resonance_band_spectral_kurtosis(
    w_ac: np.ndarray,
    fs: float,
    is_baseband_demodulated: bool = False,
    selection_mode: str = 'kurtosis_weighted',
) -> dict:
    """
    Phase 2.3 / Task 3.1: Evaluate 4 Nyquist-fractional adaptive structural resonance bands:
      [0.05-0.20], [0.20-0.40], [0.40-0.65], [0.65-0.90] * f_Nyq
      (with Band 0 lower cutoff clamped >= min(800 Hz, 0.12 * nyq) to reject 1x-3x shaft hum
       while capturing low-resonance 800-2000 Hz carriers such as 1,500 Hz heavy roller bearings).
    """
    w_ac = np.asarray(w_ac, dtype=np.float64).ravel()
    std_ac = float(np.std(w_ac)) + 1e-12
    w_z = w_ac / std_ac
    nyq = 0.5 * float(fs)

    band_kurt = np.zeros(4, dtype=np.float64)
    band_energy = np.zeros(4, dtype=np.float64)
    valid_flags = np.zeros(4, dtype=bool)
    filtered_z_list = [None] * 4
    filtered_raw_list = [None] * 4

    if not is_baseband_demodulated and nyq > 1200.0:
        band_f_lo = np.zeros(4, dtype=np.float64)
        for idx, (_, frac_lo, frac_hi) in enumerate(CANDIDATE_RESONANCE_BANDS_NYQ_FRAC):
            f_lo = frac_lo * nyq
            if idx == 0:
                # Reject DC / 50-60 Hz hum / 1x-3x low shaft harmonics while reaching down to ~720-800 Hz
                f_lo = max(f_lo, min(800.0, 0.12 * nyq))
            band_f_lo[idx] = f_lo
            f_hi = min(frac_hi * nyq, 0.92 * nyq)
            if f_lo < 0.85 * nyq and f_hi > f_lo + 150.0:
                try:
                    sos = _cached_butter_sos(4, (round(f_lo / nyq, 8), round(f_hi / nyq, 8)), 'bandpass')
                    fz = signal.sosfiltfilt(sos, w_z)
                    if np.all(np.isfinite(fz)) and np.std(fz) > 1e-12:
                        valid_flags[idx] = True
                        band_kurt[idx] = float(np.clip(_fast_kurtosis(fz), -3.0, 100.0))
                        band_energy[idx] = float(np.mean(fz ** 2))
                        filtered_z_list[idx] = fz
                        filtered_raw_list[idx] = fz * std_ac
                except ValueError:
                    continue
    else:
        band_f_lo = np.zeros(4, dtype=np.float64)

    # Fallback when no candidate band is valid (fs <= 2.4 kHz or baseband Park's vector current)
    if not np.any(valid_flags):
        if is_baseband_demodulated:
            sos_fb = signal.butter(4, min(1200.0, 0.45 * nyq) / nyq, btype='lowpass', output='sos')
        else:
            lo_fb = max(50.0, 0.15 * nyq)
            hi_fb = max(lo_fb + 50.0, 0.88 * nyq)
            sos_fb = signal.butter(4, [lo_fb / nyq, hi_fb / nyq], btype='bandpass', output='sos')
        fz_fb = signal.sosfiltfilt(sos_fb, w_z)
        fraw_fb = signal.sosfiltfilt(sos_fb, w_ac)
        k_fb = float(np.clip(_fast_kurtosis(fz_fb), -3.0, 100.0))
        e_fb = float(np.mean(fz_fb ** 2))
        return {
            'x_filtered_z': fz_fb,
            'x_filtered_raw': fraw_fb,
            'band_kurtosis': np.array([k_fb, 0.0, 0.0, k_fb], dtype=np.float64),
            'band_energy_ratios': np.array([e_fb, 0.0, 0.0, e_fb], dtype=np.float64),
            'selected_band_idx': 3,
            'max_kurtosis': k_fb,
            'used_fallback': True,
        }

    valid_indices = np.where(valid_flags)[0]
    best_idx = int(valid_indices[int(np.argmax(band_kurt[valid_indices]))])
    max_k = float(band_kurt[best_idx])

    if selection_mode == 'max_kurtosis':
        x_sel_z = filtered_z_list[best_idx]
        x_sel_raw = filtered_raw_list[best_idx]
    elif selection_mode == 'fixed_band':
        fb_idx = 1 if valid_flags[1] else int(valid_indices[0])
        x_sel_z = filtered_z_list[fb_idx]
        x_sel_raw = filtered_raw_list[fb_idx]
    else:
        # Phase 2.3: Adaptive Kurtogram weighting across mechanical bearing resonance bands.
        # Exclude bands starting >= 12 kHz (VFD inverter 16 kHz PWM switching region at fs=48/64 kHz)
        # whenever mechanical bands below 12 kHz exist; at fs <= 25.6 kHz all 4 bands are < 12 kHz!
        mech_indices = [int(i) for i in valid_indices if band_f_lo[int(i)] < 12000.0]
        use_indices = np.array(mech_indices, dtype=int) if len(mech_indices) > 0 else valid_indices
        scores = np.clip(band_kurt[use_indices], -1.0, 25.0)
        scores = (scores - np.max(scores)) / 3.0
        weights = np.exp(scores) / (np.sum(np.exp(scores)) + 1e-12)
        x_sel_z = np.zeros_like(w_z)
        x_sel_raw = np.zeros_like(w_ac)
        for w_b, b_i in zip(weights, use_indices):
            x_sel_z += float(w_b) * filtered_z_list[b_i]
            x_sel_raw += float(w_b) * filtered_raw_list[b_i]

    return {
        'x_filtered_z': x_sel_z,
        'x_filtered_raw': x_sel_raw,
        'band_kurtosis': band_kurt,
        'band_energy_ratios': band_energy,
        'selected_band_idx': best_idx,
        'max_kurtosis': max_k,
        'used_fallback': False,
    }


def angular_resample_envelope(
    w_raw: np.ndarray,
    env: np.ndarray,
    fs: float,
    f_shaft_nominal: float,
) -> tuple[np.ndarray, float]:
    """
    Task 3.2: Order tracking via angular resampling when shaft RPM varies within a window.
    Estimates instantaneous shaft frequency across sub-windows (beginning, middle, end),
    integrates shaft phase theta(t) = int f_shaft(t) dt, and resamples `env(t)` onto a
    uniform angular grid so shaft-order harmonics remain sharp under speed fluctuations.
    Assumptions & Limitations:
      - Assumes continuous shaft rotation without zero-crossings / reversals inside the window.
      - Limited by time-frequency uncertainty on very short windows (< 3 shaft revolutions),
        where it smoothly falls back to stationary shaft speed normalization.
    """
    n = len(env)
    duration_sec = n / max(float(fs), 1.0)
    n_revs = duration_sec * max(f_shaft_nominal, 5.0)
    if n < 1024 or n_revs < 4.0:
        return env, float(f_shaft_nominal)

    from vectoguard.kinematics import estimate_shaft_freq_and_idle
    half = n // 2
    qtr = n // 4
    f1, idle1, _ = estimate_shaft_freq_and_idle(w_raw[:half], fs, f_shaft_nominal, auto_track_rpm=True)
    f2, idle2, _ = estimate_shaft_freq_and_idle(w_raw[qtr:qtr + half], fs, f_shaft_nominal, auto_track_rpm=True)
    f3, idle3, _ = estimate_shaft_freq_and_idle(w_raw[half:], fs, f_shaft_nominal, auto_track_rpm=True)
    if idle1 or idle2 or idle3:
        return env, float(f_shaft_nominal)

    f_knots = np.array([f1, f2, f3], dtype=np.float64)
    rel_spread = (np.max(f_knots) - np.min(f_knots)) / max(np.mean(f_knots), 5.0)
    f_mean = float(np.mean(f_knots))
    if rel_spread < 0.015:
        # Speed variation < 1.5% -> stationary approximation is already exact
        return env, f_mean

    t_grid = np.arange(n, dtype=np.float64) / float(fs)
    t_knots = np.array([0.25 * duration_sec, 0.50 * duration_sec, 0.75 * duration_sec])
    f_inst = np.interp(t_grid, t_knots, f_knots)
    phase = np.cumsum(f_inst) / float(fs)
    phase -= phase[0]
    uniform_phase = np.linspace(0.0, phase[-1], n)
    env_angular = np.interp(uniform_phase, phase, env)
    return env_angular, f_mean


def extract_catalog_order_features(
    env_psd: np.ndarray,
    orders: np.ndarray,
    env_freqs: np.ndarray,
    bearing_spec=None,
) -> np.ndarray:
    """
    Task 3.3: Catalog Mode — Known Bearing Geometry (with multi-bearing fallback when unknown).
    Computes normalized harmonic energy ratios for:
      - 1x & 2x shaft orders
      - BPFO (1x..3x harmonics)
      - BPFI (1x..3x harmonics)
      - BSF (Ball Spin Frequency 1x..3x harmonics)
      - FTF (Fundamental Train / Cage Frequency 1x..2x)
      - BPFI +/- 1x shaft modulation sidebands
      - BSF +/- FTF roller-cage modulation sidebands
      - Log-ratios (BPFI/BPFO, BSF/BPFO) and modulation band ratios.
    Returns 11 features.
    """
    has_spec = (bearing_spec is not None) and (not getattr(bearing_spec, 'is_default_stem', True))
    max_ord_cap = max(20.0, 3.2 * float(bearing_spec.bpfi_order)) if has_spec else 20.0
    mask_tot = (orders >= 0.35) & (orders <= max_ord_cap)
    mean_ord_psd = float(np.mean(env_psd[mask_tot])) + 1e-12 if np.any(mask_tot) else 1e-12

    def _comb_energy(base_ord: float, n_harm: int = 3, tol_rel: float = 0.08, min_hw: float = 0.22) -> float:
        m = np.zeros_like(orders, dtype=bool)
        for h in range(1, n_harm + 1):
            center = h * base_ord
            hw = max(min_hw, tol_rel * base_ord)
            m |= (orders >= center - hw) & (orders <= center + hw)
        if not np.any(m):
            return 0.0
        return float(np.log1p(float(np.mean(env_psd[m])) / mean_ord_psd))

    # 1x & 2x shaft rotational orders
    m_1x2x = ((orders >= 0.80) & (orders <= 1.20)) | ((orders >= 1.80) & (orders <= 2.20))
    order_1x_2x_ratio = float(np.log1p(float(np.mean(env_psd[m_1x2x])) / mean_ord_psd)) if np.any(m_1x2x) else 0.0

    if has_spec:
        bpfo_ord = float(bearing_spec.bpfo_order)
        bpfi_ord = float(bearing_spec.bpfi_order)
        bsf_ord = float(bearing_spec.bsf_order)
        ftf_ord = float(bearing_spec.ftf_order)

        order_bpfo_ratio = _comb_energy(bpfo_ord, 3, 0.08, 0.22)
        order_bpfi_ratio = _comb_energy(bpfi_ord, 3, 0.08, 0.22)
        order_bsf_ratio = max(_comb_energy(bsf_ord, 3, 0.08, 0.20), _comb_energy(2.0 * bsf_ord, 2, 0.08, 0.22))
        order_ftf_ratio = _comb_energy(ftf_ord, 2, 0.10, 0.10)

        m_sb = (
            ((orders >= max(1.2, bpfi_ord - 1.25)) & (orders <= max(1.5, bpfi_ord - 0.75)))
            | ((orders >= bpfi_ord + 0.75) & (orders <= bpfi_ord + 1.25))
        )
        m_bsf_sb = (
            ((orders >= max(0.8, bsf_ord - ftf_ord - 0.18)) & (orders <= bsf_ord - ftf_ord + 0.18))
            | ((orders >= bsf_ord + ftf_ord - 0.18) & (orders <= bsf_ord + ftf_ord + 0.18))
        )
    else:
        # Composite multi-bearing catalog fallback (6203/UER204, 6205, MFPT NICE, Rexnord ZA-2115)
        order_bpfo_ratio = max(
            _comb_energy(3.06, 3, 0.07, 0.22),
            _comb_energy(3.25, 3, 0.07, 0.22),
            _comb_energy(3.58, 3, 0.07, 0.22),
            _comb_energy(7.09, 2, 0.06, 0.25),
        )
        order_bpfi_ratio = max(
            _comb_energy(4.75, 3, 0.07, 0.22),
            _comb_energy(4.94, 3, 0.07, 0.22),
            _comb_energy(5.42, 3, 0.07, 0.22),
            _comb_energy(8.91, 2, 0.06, 0.25),
        )
        order_bsf_ratio = max(
            _comb_energy(2.03, 3, 0.08, 0.20),
            _comb_energy(2.36, 3, 0.08, 0.20),
            _comb_energy(2.56, 3, 0.08, 0.20),
            _comb_energy(4.19, 2, 0.07, 0.22),
        )
        order_ftf_ratio = _comb_energy(0.40, 2, 0.12, 0.10)
        m_sb = (
            ((orders >= 3.72) & (orders <= 4.18)) | ((orders >= 5.72) & (orders <= 6.18))
            | ((orders >= 4.20) & (orders <= 4.62)) | ((orders >= 6.20) & (orders <= 6.62))
        )
        m_bsf_sb = ((orders >= 1.55) & (orders <= 1.85)) | ((orders >= 2.65) & (orders <= 3.00))

    order_bpfi_sideband_ratio = float(np.log1p(float(np.mean(env_psd[m_sb])) / mean_ord_psd)) if np.any(m_sb) else 0.0
    order_bsf_sideband_ratio = float(np.log1p(float(np.mean(env_psd[m_bsf_sb])) / mean_ord_psd)) if np.any(m_bsf_sb) else 0.0

    bpfi_to_bpfo_log_ratio = float(
        np.log10((order_bpfi_ratio + 0.5 * order_bpfi_sideband_ratio + 1e-3) / (order_bpfo_ratio + 1e-3))
    )
    bsf_to_bpfo_log_ratio = float(
        np.log10((order_bsf_ratio + 0.5 * order_bsf_sideband_ratio + 1e-3) / (order_bpfo_ratio + 1e-3))
    )

    # Phase 2.3: Dimensionless shaft-order modulation bands (3.5x-8.0x & 8.0x-18.0x orders)
    mask_ord_mod = (orders >= 0.5) & (orders <= 20.0)
    tot_mod_e = float(np.sum(env_psd[mask_ord_mod])) + 1e-12
    env_mod_mid_ratio = float(np.sum(env_psd[(orders >= 3.5) & (orders < 8.0)]) / tot_mod_e)
    env_mod_high_ratio = float(np.sum(env_psd[(orders >= 8.0) & (orders <= 18.0)]) / tot_mod_e)

    return np.array([
        order_1x_2x_ratio,
        order_bpfo_ratio,
        order_bpfi_ratio,
        order_bsf_ratio,
        order_ftf_ratio,
        order_bpfi_sideband_ratio,
        order_bsf_sideband_ratio,
        bpfi_to_bpfo_log_ratio,
        bsf_to_bpfo_log_ratio,
        env_mod_mid_ratio,
        env_mod_high_ratio,
    ], dtype=np.float64)


def extract_blind_geometry_features(
    w_filtered_z: np.ndarray,
    env: np.ndarray,
    env_psd: np.ndarray,
    orders: np.ndarray,
    fs: float,
    f_shaft: float,
) -> np.ndarray:
    """
    Task 3.4: Blind Mode — Unseen Bearing Geometry (33 features):
      1. 24-bin logarithmically spaced shaft-order energy bank spanning 0.5x to 15.0x shaft speed.
      2. Normalized energy per order bin.
      3. Top 3 meaningful rahmonic peaks from the real cepstrum (amplitudes + shaft-order quefrencies).
      4. Cepstral peak prominence and SNR.
      5. Envelope spectral entropy.
    Requires zero knowledge of ball count, pitch diameter, or contact angle.
    """
    # 1 & 2: 24-bin log-spaced shaft-order energy bank (0.5x to 15.0x)
    bank_energies = np.zeros(24, dtype=np.float64)
    for b_idx in range(24):
        lo_o, hi_o = BLIND_ORDER_EDGES[b_idx], BLIND_ORDER_EDGES[b_idx + 1]
        m_b = (orders >= lo_o) & (orders < hi_o)
        if np.any(m_b):
            bank_energies[b_idx] = float(np.sum(env_psd[m_b]))
        else:
            # Interpolate nearest bin when FFT spacing is wider than very narrow low-order bin
            mid_o = 0.5 * (lo_o + hi_o)
            nearest_i = int(np.argmin(np.abs(orders - mid_o)))
            bank_energies[b_idx] = float(env_psd[nearest_i])

    tot_bank = float(np.sum(bank_energies)) + 1e-12
    norm_bank = bank_energies / tot_bank

    # Envelope spectral entropy across [0.5x, 15.0x]
    m_ent = (orders >= 0.5) & (orders <= 15.0)
    psd_sub = env_psd[m_ent]
    p_sub = psd_sub / (np.sum(psd_sub) + 1e-12)
    env_spec_entropy = float(-np.sum(p_sub * np.log2(p_sub + 1e-12)) / max(np.log2(max(len(p_sub), 2)), 1.0))

    # 3 & 4: Real Cepstrum rahmonic peak extraction on envelope / resonance-filtered signal
    f_sh = max(float(f_shaft), 5.0)
    # Zero-pad to at least 4096 for fine quefrency resolution
    n_cep = max(len(env), 4096)
    env_ac = env - np.mean(env)
    spec_mag = np.abs(np.fft.rfft(env_ac * np.hanning(len(env_ac)), n=n_cep))
    log_spec = np.log(spec_mag + 1e-8)
    real_cep = np.fft.irfft(log_spec, n=n_cep)
    quefrencies = np.arange(len(real_cep), dtype=np.float64) / float(fs)

    # Bearing fault periodicities correspond to shaft orders in [1.8x, 14.0x] -> tau in [1/(14*f_sh), 1/(1.8*f_sh)]
    tau_min = 1.0 / (14.0 * f_sh)
    tau_max = min(0.45 * (len(env) / float(fs)), 1.0 / (1.8 * f_sh))
    q_mask = (quefrencies >= tau_min) & (quefrencies <= max(tau_min + 2.0 / fs, tau_max))
    q_idx = np.where(q_mask)[0]

    cep_amps = np.zeros(3, dtype=np.float64)
    cep_orders = np.array([3.5, 5.0, 7.0], dtype=np.float64)
    cep_prominence = 0.0
    cep_snr = 0.0

    if len(q_idx) >= 5:
        cep_seg = np.abs(real_cep[q_idx])
        med_c = float(np.median(cep_seg))
        mad_c = float(np.median(np.abs(cep_seg - med_c))) + 1e-9
        peaks, props = signal.find_peaks(cep_seg, distance=max(1, len(cep_seg) // 20), prominence=0.5 * mad_c)
        if len(peaks) == 0:
            peaks = np.argsort(cep_seg)[-3:][::-1]
            proms = cep_seg[peaks] - med_c
        else:
            order_sort = np.argsort(cep_seg[peaks])[::-1]
            peaks = peaks[order_sort[:3]]
            proms = props['prominences'][order_sort[:3]]

        for k_i in range(min(3, len(peaks))):
            p_loc = q_idx[peaks[k_i]]
            tau_k = max(quefrencies[p_loc], 1e-6)
            cep_amps[k_i] = float(cep_seg[peaks[k_i]])
            cep_orders[k_i] = float(np.clip(1.0 / (tau_k * f_sh), 1.5, 15.0))

        cep_prominence = float(proms[0] / (mad_c + 1e-9)) if len(proms) > 0 else 0.0
        cep_snr = float((cep_amps[0] - med_c) / (mad_c + 1e-9))

    return np.concatenate([
        norm_bank,  # 24 bins
        cep_amps,   # 3 top rahmonic amplitudes
        cep_orders, # 3 top rahmonic shaft orders (1 / (tau * f_shaft))
        np.array([cep_prominence, cep_snr, env_spec_entropy], dtype=np.float64),  # 3 summary features
    ])


def extract_dimensionless_wavelet_features(w: np.ndarray) -> np.ndarray:
    """
    Task 3.5: Scale-Invariant Dimensionless Time-Domain & Wavelet Packet Shannon Entropy Features (12 features):
      - kurtosis, skewness, crest_factor, impulse_factor, shape_factor, clearance_factor
      - zcr, p95_p50_ratio, iqr_std_ratio
      - 3-level db4 Wavelet Packet Shannon Entropy (`wp_shannon_entropy`), `wp_max_node_ratio`, `wp_high_to_low_ratio`.
    Handles zero denominators and near-silent signals safely.
    """
    import pywt
    w = np.asarray(w, dtype=np.float64).ravel()
    if w.size == 0 or not np.all(np.isfinite(w)):
        raise ValueError("extract_dimensionless_wavelet_features requires a non-empty finite signal.")
    w_ac = w - np.mean(w)
    std_w = float(np.std(w_ac))
    if std_w < 1e-12 or not np.all(np.isfinite(w_ac)):
        return np.zeros(12, dtype=np.float64)

    w_z = w_ac / std_w
    abs_w = np.abs(w_z)
    mean_abs = float(np.mean(abs_w)) + 1e-12
    root_abs = float(np.mean(np.sqrt(abs_w)) ** 2) + 1e-12
    rms_z = float(np.sqrt(np.mean(w_z ** 2))) + 1e-12
    peak_z = float(np.max(abs_w))

    kurt = float(np.clip(_fast_kurtosis(w_z), -3.0, 100.0))
    sk = float(np.clip(_fast_skew(w_z), -20.0, 20.0))
    crest = float(peak_z / rms_z)
    impulse = float(peak_z / mean_abs)
    shape_f = float(rms_z / mean_abs)
    clearance = float(peak_z / root_abs)
    zcr = float(np.mean(np.diff(np.signbit(w_z)) != 0))
    q95, q75, q50, q25 = np.percentile(abs_w, [95, 75, 50, 25])
    p95_p50 = float(q95 / (q50 + 1e-12))
    iqr_std = float(q75 - q25)

    # 3-level Wavelet Packet decomposition (2^3 = 8 terminal sub-bands)
    try:
        wp = pywt.WaveletPacket(data=w_z, wavelet='db4', mode='symmetric', maxlevel=3)
        nodes = [node.path for node in wp.get_level(3, 'natural')]
        node_energies = np.array([float(np.sum(np.asarray(wp[n_path].data, dtype=np.float64) ** 2)) for n_path in nodes])
        tot_wp = float(np.sum(node_energies)) + 1e-12
        p_wp = node_energies / tot_wp
        wp_entropy = float(-np.sum(p_wp * np.log2(p_wp + 1e-12)) / np.log2(len(p_wp)))
        wp_max_ratio = float(np.max(p_wp))
        wp_hi_lo = float(np.sum(p_wp[4:]) / (np.sum(p_wp[:4]) + 1e-12))
    except Exception as exc:
        log.debug("WaveletPacket decomposition fallback in extract_dimensionless_wavelet_features: %s", exc)
        wp_entropy, wp_max_ratio, wp_hi_lo = 0.5, 0.125, 1.0

    return np.array([
        kurt, sk, crest, impulse, shape_f, clearance,
        zcr, p95_p50, iqr_std,
        wp_entropy, wp_max_ratio, wp_hi_lo,
    ], dtype=np.float64)


UNIVERSAL_PHYSICS_V2_FEATURE_NAMES = (
    UNIVERSAL_FEATURE_NAMES  # 26 core features (Blocks A, B, C, D)
    + [
        # Spectral Kurtosis Resonance Sub-Bands (5 features)
        'sk_band_2_6k', 'sk_band_6_12k', 'sk_band_12_20k', 'sk_band_2_20k', 'sk_max_kurtosis',
        # Additional Catalog Order Features: BSF, FTF, Sidebands (4 features)
        'order_bsf_ratio', 'order_ftf_ratio', 'order_bsf_sideband_ratio', 'bsf_to_bpfo_log_ratio',
        # Wavelet Packet Shannon Entropy Features (3 features)
        'wp_shannon_entropy', 'wp_max_node_ratio', 'wp_high_to_low_ratio',
    ]
    + [f'blind_order_bin_{i:02d}' for i in range(24)]  # 24 log-spaced order bins [0.5x..15x]
    + [
        # Real Cepstrum Rahmonic Peaks & Envelope Entropy (9 features)
        'cep_peak1_amp', 'cep_peak2_amp', 'cep_peak3_amp',
        'cep_peak1_order', 'cep_peak2_order', 'cep_peak3_order',
        'cep_prominence', 'cep_snr', 'env_spec_entropy',
    ]
)  # Total = 26 + 12 + 24 + 9 = 71 physics-guided features


def notch_gear_mesh_harmonics(
    w: np.ndarray,
    fs: float,
    gear_mesh_hz: float,
    f_shaft_stage: float | None = None,
    n_harmonics: int = 3,
) -> np.ndarray:
    """
    Phase 3.1.3: Orthogonal harmonic projection removing deterministic Gear-Mesh Frequency
    (GMF, 2x GMF, 3x GMF) and optional 1x shaft meshing sidebands (GMF +/- f_shaft_stage)
    before bearing envelope demodulation. Zero IIR settling ringing on short windows, while
    leaving stochastic high-frequency bearing impact modulations untouched.
    """
    x = np.asarray(w, dtype=np.float64).ravel()
    n = len(x)
    gmf = float(gear_mesh_hz)
    nyq = 0.5 * float(fs)
    if n < 64 or gmf <= 0.0 or gmf >= 0.95 * nyq:
        return x.copy()

    t = np.arange(n, dtype=np.float64) / float(fs)
    freqs_to_remove = []
    for h in range(1, max(1, int(n_harmonics)) + 1):
        fh = h * gmf
        if 2.0 < fh < 0.95 * nyq:
            freqs_to_remove.append(fh)
            if f_shaft_stage is not None and float(f_shaft_stage) > 1.0:
                f_sh = float(f_shaft_stage)
                if h == 1:
                    for sb in (fh - f_sh, fh + f_sh):
                        if 2.0 < sb < 0.95 * nyq:
                            freqs_to_remove.append(sb)
    if not freqs_to_remove:
        return x.copy()

    cols = [np.ones(n, dtype=np.float64)]
    for f0 in freqs_to_remove:
        cols.append(np.sin(2.0 * np.pi * f0 * t))
        cols.append(np.cos(2.0 * np.pi * f0 * t))
    basis = np.column_stack(cols)
    coeffs, _, _, _ = np.linalg.lstsq(basis, x, rcond=None)
    return x - (basis @ coeffs)


def extract_physics_guided_features(
    w: np.ndarray,
    fs: float,
    f_shaft: float | None = None,
    is_baseband_demodulated: bool = False,
    bearing_spec=None,
    track_variable_rpm: bool = False,
    resonance_mode: str = 'kurtosis_weighted',
    gear_mesh_hz: float | None = None,
) -> np.ndarray:
    """
    Full 71-dimensional Physics-Guided Sensor Feature Extractor (Task 3 + Phase 3.1.3):
      - Automatically falls back to tacholess RPM estimation (`estimate_shaft_freq_and_idle`)
        when `f_shaft is None` or `f_shaft <= 0` (Rule 15).
      - Optional gear-mesh harmonic notch (`gear_mesh_hz`) removes deterministic GMF tones
        on gearbox stages before bearing resonance demodulation.
      - Applies Spectral Kurtosis Resonance-Band Selection across 4 Nyquist-fractional bands (3.1).
      - Performs Hilbert envelope demodulation with high-resolution zero-padded order spectrum
        and optional angular resampling under variable speed (3.2).
      - Computes Catalog Mode harmonic ratios (3.3), Blind Mode 24-bin order bank + Cepstral
        rahmonics (3.4), and Dimensionless Time-Domain + Wavelet Packet Shannon Entropy (3.5).
    """
    from vectoguard.kinematics import estimate_shaft_freq_and_idle

    w = np.asarray(w, dtype=np.float64).ravel()
    if w.size < 256 or not np.all(np.isfinite(w)):
        raise ValueError(
            f"extract_physics_guided_features requires a finite signal with >= 256 samples (got size={w.size})."
        )

    # Rule 15: Tacholess RPM Fallback when nominal RPM metadata is missing or <= 0
    if f_shaft is None or float(f_shaft) <= 0.0:
        f_sh, _, _ = estimate_shaft_freq_and_idle(w - np.mean(w), fs, f_shaft_nominal=25.0, auto_track_rpm=True)
        if f_sh <= 0.0:
            f_sh = 25.0
    else:
        f_sh = float(f_shaft)

    # Phase 3.1.3: Optional deterministic gear-mesh harmonic removal on gearbox stages
    if gear_mesh_hz is not None and float(gear_mesh_hz) > 0.0 and not is_baseband_demodulated:
        w = notch_gear_mesh_harmonics(w, fs, gear_mesh_hz=float(gear_mesh_hz), f_shaft_stage=f_sh)
    w_ac = w - np.mean(w)

    # 3.1 Spectral Kurtosis Resonance-Band Selection (computed once and reused in extract_universal_features)
    sk_res = select_resonance_band_spectral_kurtosis(
        w_ac, fs, is_baseband_demodulated=is_baseband_demodulated, selection_mode=resonance_mode
    )

    # Base 26 features
    f_base26 = extract_universal_features(
        w, fs, f_shaft=f_sh, is_baseband_demodulated=is_baseband_demodulated, bearing_spec=bearing_spec,
        precomputed_sk=sk_res if (not is_baseband_demodulated and resonance_mode == 'kurtosis_weighted') else None,
    )

    x_filt_z = sk_res['x_filtered_z']
    sk_feats = np.append(sk_res['band_kurtosis'], sk_res['max_kurtosis'])  # 5 features

    # 3.2 Hilbert Envelope Demodulation + Optional Angular Resampling + High-Res Order FFT
    env = np.abs(signal.hilbert(x_filt_z)) if not is_baseband_demodulated else np.abs(x_filt_z)
    if track_variable_rpm and not is_baseband_demodulated:
        env, f_sh = angular_resample_envelope(w_ac, env, fs, f_sh)

    env_ac = env - np.mean(env)
    # Zero-pad envelope FFT so order bin width <= 0.12x shaft order across all sampling rates
    target_df = max(1.5, 0.10 * f_sh)
    n_fft = max(len(env_ac), min(65536, int(2 ** np.ceil(np.log2(max(fs / target_df, 4096))))))
    env_win = env_ac * np.hanning(len(env_ac))
    env_psd = np.abs(np.fft.rfft(env_win, n=n_fft)) ** 2
    env_freqs = np.fft.rfftfreq(n_fft, d=1.0 / fs)
    orders = env_freqs / max(f_sh, 5.0)

    # 3.3 Catalog Mode (extract additional BSF, FTF, BSF-sideband, BSF/BPFO ratios while keeping f_base26 untouched)
    cat_all = extract_catalog_order_features(env_psd, orders, env_freqs, bearing_spec=bearing_spec)
    cat_extra = np.array([cat_all[3], cat_all[4], cat_all[6], cat_all[8]], dtype=np.float64)  # 4 features

    # 3.5 Dimensionless Time-Domain + Wavelet Packet Shannon Entropy on mechanical resonance-filtered signal
    dim_wp = extract_dimensionless_wavelet_features(x_filt_z)
    wp_extra = dim_wp[9:12]  # wp_shannon_entropy, wp_max_node_ratio, wp_high_to_low_ratio (3 features)

    # 3.4 Blind Mode (24-bin order bank + 9 cepstral & entropy features = 33 features)
    blind_feats = extract_blind_geometry_features(x_filt_z, env, env_psd, orders, fs, f_sh)

    out = np.concatenate([f_base26, sk_feats, cat_extra, wp_extra, blind_feats])
    return np.nan_to_num(out, nan=0.0, posinf=15.0, neginf=-15.0)


# ============================================================================
# Session 5 Task 4.1: CORAL (Correlation Alignment) Domain Adaptation
# ============================================================================
class CORALAligner:
    """
    Task 4.1: Regularized Correlation Alignment (CORAL) for Unseen Machine & Cross-Dataset Adaptation.

    Fits source mean and covariance strictly on permitted training data (`train` split only).
    Aligns target features using permitted UNLABELED target adaptation windows (never test labels)
    with shrinkage regularization to handle small sample sizes and near-singular covariances safely.

    Supports both:
      - `target_to_source`: Whitens target unlabeled distribution and re-colors with source training
        covariance so a fixed source-trained classifier can operate without retraining.
      - `source_to_target`: Whitens source training distribution and re-colors with target unlabeled
        covariance prior to fitting a target-adapted classifier.
      - `subspace_indices`: Optional feature subset (e.g., dimensionless order/cepstral features)
        so healthy-anchored amplitude ratios are not rotated when target fault proportions differ.
    """

    def __init__(
        self,
        reg_source: float = 1e-2,
        reg_target: float = 5e-2,
        shrinkage_to_source: float = 0.25,
        blend_alpha: float = 0.50,
        subspace_indices: list[int] | None = None,
        clip_bound: float = 15.0,
    ):
        self.reg_source = float(reg_source)
        self.reg_target = float(reg_target)
        self.shrinkage_to_source = float(shrinkage_to_source)
        self.blend_alpha = float(blend_alpha)
        self.subspace_indices = subspace_indices
        self.clip_bound = float(clip_bound)

        self.mu_s_: np.ndarray | None = None
        self.cov_s_: np.ndarray | None = None
        self.cov_s_sqrt_: np.ndarray | None = None
        self.cov_s_inv_sqrt_: np.ndarray | None = None
        self.mu_t_: np.ndarray | None = None
        self.transform_mat_: np.ndarray | None = None

    @staticmethod
    def _mat_sqrt_and_inv_sqrt(cov: np.ndarray, reg: float) -> tuple[np.ndarray, np.ndarray]:
        d = cov.shape[0]
        cov_reg = 0.5 * (cov + cov.T) + reg * np.eye(d, dtype=np.float64)
        eigvals, eigvecs = np.linalg.eigh(cov_reg)
        eigvals = np.maximum(eigvals, 1e-6)
        sqrt_eig = np.sqrt(eigvals)
        inv_sqrt_eig = 1.0 / sqrt_eig
        cov_sqrt = (eigvecs * sqrt_eig) @ eigvecs.T
        cov_inv_sqrt = (eigvecs * inv_sqrt_eig) @ eigvecs.T
        return cov_sqrt, cov_inv_sqrt

    def fit_source(self, Z_source: np.ndarray, y_source: np.ndarray | None = None, normal_only: bool = False):
        """Fit source mean and covariance strictly on permitted training data."""
        Z = np.asarray(Z_source, dtype=np.float64)
        if normal_only and y_source is not None:
            m_norm = (np.asarray(y_source) == 'Normal') | (np.asarray(y_source) == 1)
            if np.sum(m_norm) >= 10:
                Z = Z[m_norm]
        if self.subspace_indices is not None:
            Z = Z[:, self.subspace_indices]

        self.mu_s_ = np.mean(Z, axis=0)
        Z_c = Z - self.mu_s_
        n_s = max(len(Z_c) - 1, 1)
        self.cov_s_ = (Z_c.T @ Z_c) / float(n_s)
        self.cov_s_sqrt_, self.cov_s_inv_sqrt_ = self._mat_sqrt_and_inv_sqrt(self.cov_s_, self.reg_source)
        return self

    def transform_target_to_source(
        self,
        Z_target_eval: np.ndarray,
        Z_target_unlabeled_adapt: np.ndarray | None = None,
    ) -> np.ndarray:
        """
        Align target features to the source distribution using permitted UNLABELED target windows.
        Never accesses or uses target labels.
        """
        Z_eval = np.asarray(Z_target_eval, dtype=np.float64).copy()
        if self.mu_s_ is None or self.cov_s_sqrt_ is None:
            return Z_eval

        Z_adapt = (
            np.asarray(Z_target_unlabeled_adapt, dtype=np.float64)
            if Z_target_unlabeled_adapt is not None
            else Z_eval
        )
        if len(Z_adapt) < 6:
            return Z_eval

        idx = self.subspace_indices if self.subspace_indices is not None else list(range(Z_eval.shape[1]))
        Z_sub_eval = Z_eval[:, idx]
        Z_sub_adapt = Z_adapt[:, idx]

        # Robust Huber/Winsorized target covariance estimation to prevent extreme spall outliers from skewing whitening
        med_t = np.median(Z_sub_adapt, axis=0)
        q75, q25 = np.percentile(Z_sub_adapt, [75, 25], axis=0)
        iqr_t = np.maximum(q75 - q25, 0.25)
        Z_sub_winsor = np.clip(Z_sub_adapt, med_t - 4.0 * iqr_t, med_t + 4.0 * iqr_t)

        mu_t = np.mean(Z_sub_winsor, axis=0)
        Z_c = Z_sub_winsor - mu_t
        n_t = max(len(Z_c) - 1, 1)
        cov_t_raw = (Z_c.T @ Z_c) / float(n_t)

        # Adaptive Ledoit-Wolf style shrinkage toward source covariance when n_t is small relative to D
        d = len(idx)
        gamma = max(self.shrinkage_to_source, min(0.85, float(d) / float(n_t + d)))
        cov_t_shrunk = (1.0 - gamma) * cov_t_raw + gamma * self.cov_s_
        _, cov_t_inv_sqrt = self._mat_sqrt_and_inv_sqrt(cov_t_shrunk, self.reg_target)

        # Target-to-source whitening + re-coloring: (Z - mu_T) @ C_T^{-1/2} @ C_S^{1/2} + mu_S
        transform_mat = cov_t_inv_sqrt @ self.cov_s_sqrt_
        Z_coral = (Z_sub_eval - mu_t) @ transform_mat + self.mu_s_

        Z_blended = (1.0 - self.blend_alpha) * Z_sub_eval + self.blend_alpha * Z_coral
        Z_eval[:, idx] = np.clip(Z_blended, -self.clip_bound, self.clip_bound)
        return np.nan_to_num(Z_eval, nan=0.0, posinf=self.clip_bound, neginf=-self.clip_bound)

    def fit_target(self, Z_target_unlabeled_adapt: np.ndarray) -> 'CORALAligner':
        """Fit and cache target whitening + source re-coloring matrix on permitted unlabeled target data."""
        Z_adapt = np.asarray(Z_target_unlabeled_adapt, dtype=np.float64)
        if self.mu_s_ is None or self.cov_s_sqrt_ is None or len(Z_adapt) < 6:
            return self
        idx = self.subspace_indices if self.subspace_indices is not None else list(range(Z_adapt.shape[1]))
        Z_sub_adapt = Z_adapt[:, idx]
        med_t = np.median(Z_sub_adapt, axis=0)
        q75, q25 = np.percentile(Z_sub_adapt, [75, 25], axis=0)
        iqr_t = np.maximum(q75 - q25, 0.25)
        Z_sub_winsor = np.clip(Z_sub_adapt, med_t - 4.0 * iqr_t, med_t + 4.0 * iqr_t)
        self.mu_t_ = np.mean(Z_sub_winsor, axis=0)
        Z_c = Z_sub_winsor - self.mu_t_
        n_t = max(len(Z_c) - 1, 1)
        cov_t_raw = (Z_c.T @ Z_c) / float(n_t)
        d = len(idx)
        gamma = max(self.shrinkage_to_source, min(0.85, float(d) / float(n_t + d)))
        cov_t_shrunk = (1.0 - gamma) * cov_t_raw + gamma * self.cov_s_
        _, cov_t_inv_sqrt = self._mat_sqrt_and_inv_sqrt(cov_t_shrunk, self.reg_target)
        self.transform_mat_ = cov_t_inv_sqrt @ self.cov_s_sqrt_
        return self

    def transform(self, Z_eval: np.ndarray) -> np.ndarray:
        """Apply cached target-to-source CORAL transformation to single window or batch."""
        Z_out = np.asarray(Z_eval, dtype=np.float64).copy()
        squeeze_1d = False
        if Z_out.ndim == 1:
            Z_out = Z_out[np.newaxis, :]
            squeeze_1d = True
        if self.mu_s_ is None or self.mu_t_ is None or self.transform_mat_ is None:
            return Z_out[0] if squeeze_1d else Z_out
        idx = self.subspace_indices if self.subspace_indices is not None else list(range(Z_out.shape[1]))
        Z_sub = Z_out[:, idx]
        Z_coral = (Z_sub - self.mu_t_) @ self.transform_mat_ + self.mu_s_
        Z_blended = (1.0 - self.blend_alpha) * Z_sub + self.blend_alpha * Z_coral
        Z_out[:, idx] = np.clip(Z_blended, -self.clip_bound, self.clip_bound)
        Z_out = np.nan_to_num(Z_out, nan=0.0, posinf=self.clip_bound, neginf=-self.clip_bound)
        return Z_out[0] if squeeze_1d else Z_out


# ============================================================================
# Session 5 Task 4.2: Safeguard-Gated Test-Time EMA Feature Normalization
# ============================================================================
class SafeguardGatedEMAScaler:
    """
    Task 4.2: Safeguard-Gated Online Test-Time EMA Feature Normalization (`momentum = 0.05`).

    Maintains auditable per-machine / per-channel running baseline statistics `(median, iqr)`
    and updates them via Exponential Moving Average (`momentum = 0.05`) ONLY when all 4
    industrial safety gates hold:
      1. S1 Contamination Check: `not is_contaminated` and current window kurtosis/envelope-kurtosis
         are below physical spall thresholds (`kurt <= 8.0`, `env_kurt <= 10.0`).
      2. S2 Idle Check: `not is_machine_idle` (machine is actively running).
      3. Healthy Confidence Check: `prob_normal >= min_healthy_prob` (`0.70`).
      4. Physical Degradation Check: current window's standardized amplitude/impulse drift
         relative to the locked baseline is below `max_degradation_z` (`2.5` IQR).

    When `gated=False` (for ablation comparison), updates running statistics on every active
    window regardless of health confidence, demonstrating why ungated EMA suffers from
    fault self-normalization ("boiling frog" degradation suppression).
    """

    def __init__(
        self,
        base_scaler: HealthyBaselineScaler,
        n_cal: int = 10,
        momentum: float = 0.05,
        gated: bool = True,
        min_healthy_prob: float = 0.70,
        max_degradation_z: float = 2.5,
        kurt_spall_limit: float = 8.0,
        env_kurt_spall_limit: float = 10.0,
        clip_bound: float = 15.0,
    ):
        self.base_scaler = base_scaler
        self.n_cal = int(n_cal)
        self.momentum = float(momentum)
        self.gated = bool(gated)
        self.min_healthy_prob = float(min_healthy_prob)
        self.max_degradation_z = float(max_degradation_z)
        self.kurt_spall_limit = float(kurt_spall_limit)
        self.env_kurt_spall_limit = float(env_kurt_spall_limit)
        self.clip_bound = float(clip_bound)

        self.cal_buffers: dict[tuple[str, int], list[np.ndarray]] = {}
        self.running_stats: dict[tuple[str, int], tuple[np.ndarray, np.ndarray]] = {}
        self.initial_locked_stats: dict[tuple[str, int], tuple[np.ndarray, np.ndarray]] = {}
        self.is_contaminated_map: dict[tuple[str, int], bool] = {}
        self.audit_log: dict[tuple[str, int], dict[str, int | str | float]] = {}

    def _safe_iqr(self, med: np.ndarray, raw_iqr: np.ndarray, dataset_dom: str) -> np.ndarray:
        _, prior_iqr = self.base_scaler.stats_.get(
            dataset_dom, (self.base_scaler.global_median_, self.base_scaler.global_iqr_)
        )
        prior_floor = 0.25 * np.asarray(prior_iqr, dtype=np.float64)
        scale_floor = np.maximum(0.05 * np.abs(med), 1e-4)
        return np.maximum(raw_iqr, np.maximum(prior_floor, scale_floor))

    def scale_step(
        self,
        source_id: str,
        ch_idx: int,
        x_vec: np.ndarray,
        dataset_dom: str,
        is_machine_idle: bool = False,
    ) -> tuple[np.ndarray, str, bool]:
        """
        Standardize `x_vec` using the current locked/running baseline.
        During Ticks 1..N_CAL, buffers active windows and standardizes with `base_scaler`.
        """
        key = (source_id, int(ch_idx))
        x_arr = np.asarray(x_vec, dtype=np.float64).ravel()
        dom_arr = np.array([dataset_dom])

        if is_machine_idle:
            z_idle = self.base_scaler.transform(x_arr[np.newaxis, :], dom_arr)
            return z_idle, "MACHINE_IDLE", False

        if key in self.running_stats:
            med, iqr = self.running_stats[key]
            z = np.clip((x_arr - med) / iqr, -self.clip_bound, self.clip_bound)
            contam = self.is_contaminated_map.get(key, False)
            st = "PROVISIONAL_CONTAMINATED" if contam else "LOCKED_EMA"
            return z[np.newaxis, :], st, contam

        buf = self.cal_buffers.setdefault(key, [])
        buf.append(x_arr.copy())
        z_prior = self.base_scaler.transform(x_arr[np.newaxis, :], dom_arr)

        if len(buf) >= self.n_cal:
            arr = np.vstack(buf)
            med = np.median(arr, axis=0)
            q75, q25 = np.percentile(arr, [75, 25], axis=0)
            safe_iqr = self._safe_iqr(med, q75 - q25, dataset_dom)
            max_kurt = float(np.max(arr[:, 4])) if arr.shape[1] > 4 else 0.0
            max_env_kurt = float(np.max(arr[:, 15])) if arr.shape[1] > 15 else 0.0
            is_contam = (max_kurt > self.kurt_spall_limit) or (max_env_kurt > self.env_kurt_spall_limit)

            self.running_stats[key] = (med.copy(), safe_iqr.copy())
            self.initial_locked_stats[key] = (med.copy(), safe_iqr.copy())
            self.is_contaminated_map[key] = bool(is_contam)
            self.audit_log[key] = {
                'n_updates': 0,
                'n_frozen': 0,
                'last_gate_status': 'INITIAL_LOCK_CONTAMINATED' if is_contam else 'INITIAL_LOCK_CLEAN',
                'drift_from_initial_iqr': 0.0,
            }

        return z_prior, "CALIBRATING", False

    def maybe_update_ema(
        self,
        source_id: str,
        ch_idx: int,
        x_vec: np.ndarray,
        dataset_dom: str,
        prob_normal: float,
        is_machine_idle: bool = False,
    ) -> str:
        """
        Update running baseline `(med, iqr)` with `momentum = 0.05` if and only if
        all safeguard gates pass (when `self.gated=True`). Returns gate decision reason.
        """
        key = (source_id, int(ch_idx))
        if key not in self.running_stats:
            return "CALIBRATING"

        log_entry = self.audit_log.setdefault(
            key, {'n_updates': 0, 'n_frozen': 0, 'last_gate_status': 'INIT', 'drift_from_initial_iqr': 0.0}
        )
        if is_machine_idle:
            log_entry['n_frozen'] = int(log_entry['n_frozen']) + 1
            log_entry['last_gate_status'] = 'FROZEN_S2_MACHINE_IDLE'
            return 'FROZEN_S2_MACHINE_IDLE'

        x_arr = np.asarray(x_vec, dtype=np.float64).ravel()
        med, iqr = self.running_stats[key]
        init_med, init_iqr = self.initial_locked_stats.get(key, (med, iqr))

        if self.gated:
            # Gate 1: S1 Startup Contamination or current physical spall kurtosis
            is_contam = self.is_contaminated_map.get(key, False)
            cur_kurt = float(x_arr[4]) if len(x_arr) > 4 else 0.0
            cur_env_kurt = float(x_arr[15]) if len(x_arr) > 15 else 0.0
            if is_contam or (cur_kurt > self.kurt_spall_limit) or (cur_env_kurt > self.env_kurt_spall_limit):
                log_entry['n_frozen'] = int(log_entry['n_frozen']) + 1
                log_entry['last_gate_status'] = 'FROZEN_S1_CONTAMINATION_OR_SPALL'
                return 'FROZEN_S1_CONTAMINATION_OR_SPALL'

            # Gate 3: Independent Healthy-Confidence Gate
            if float(prob_normal) < self.min_healthy_prob:
                log_entry['n_frozen'] = int(log_entry['n_frozen']) + 1
                log_entry['last_gate_status'] = f'FROZEN_LOW_HEALTHY_CONF({prob_normal:.2f})'
                return str(log_entry['last_gate_status'])

            # Gate 4: Physical Degradation Indicator Check against initial locked baseline
            check_idx = [i for i in (0, 1, 4, 6, 15, 19, 20) if i < len(x_arr)]
            deg_z = float(np.median(np.abs(x_arr[check_idx] - init_med[check_idx]) / init_iqr[check_idx]))
            if deg_z > self.max_degradation_z:
                log_entry['n_frozen'] = int(log_entry['n_frozen']) + 1
                log_entry['last_gate_status'] = f'FROZEN_DEGRADATION_DRIFT(z={deg_z:.2f})'
                return str(log_entry['last_gate_status'])

        # Perform EMA update with momentum = 0.05
        m = self.momentum
        med_new = (1.0 - m) * med + m * x_arr
        # Robust online IQR update (~1.35 * std or 2.0 * |x - med| smoothed with prior floor)
        iqr_inst = 2.0 * np.abs(x_arr - med_new)
        iqr_raw_new = (1.0 - m) * iqr + m * iqr_inst
        iqr_new = self._safe_iqr(med_new, iqr_raw_new, dataset_dom)

        self.running_stats[key] = (med_new, iqr_new)
        log_entry['n_updates'] = int(log_entry['n_updates']) + 1
        log_entry['last_gate_status'] = 'UPDATED_EMA_HEALTHY' if self.gated else 'UPDATED_EMA_UNGATED'
        log_entry['drift_from_initial_iqr'] = round(
            float(np.median(np.abs(med_new - init_med) / init_iqr)), 4
        )
        return str(log_entry['last_gate_status'])





