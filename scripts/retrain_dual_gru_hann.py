"""
Retrain Tier-2 10-Class Dual-Channel Z-Norm GRU+Attention (`models/sensor_gru_improved_dual.pt`)
using the Phase 1 Hann-windowed `extract_frequency_features()` and AC-detrended `extract_time_features()`
at true CWRU fs=48,000 Hz so there is zero train-serving skew and zero spectral leakage.

Strict zero-leakage chronological splits per recording:
  train: 60% | val: 10% (2048-sample guard) | cal: 15% (2048-sample guard) | test: 15% (2048-sample guard)
"""
import json
import random
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from vectoguard.sensor_pipeline import (
    AUGMENTED_FEATURES,
    GRUAttentionClassifier,
    SAMPLE_RATE,
    SEQ_LEN,
    STEP,
    WINDOW_SIZE,
    add_awgn,
    add_time_series_features,
    chronological_split,
    create_sequences,
    extract_windows_from_signal,
    fit_label_encoder,
    fit_seq_scaler,
    load_cwru_multichannel,
    predict_proba,
    scale_seq,
    train_model,
)
from vectoguard.conformal import ConformalAnomalyDetector, SplitConformalClassifier
from vectoguard.reproducibility import seed_everything


def seed_all(seed: int = 42):
    seed_everything(seed)


def extract_split_channel(signals_map: dict[str, np.ndarray], fractions: dict[str, float],
                          split_name: str, snr_levels: list[float | None], seed_base: int):
    X_list, y_list = [], []
    for s_i, snr_db in enumerate(snr_levels):
        rng = np.random.default_rng(seed_base + s_i * 97)
        dfs = []
        for label, sig in sorted(signals_map.items()):
            sp = chronological_split(sig, fractions)[split_name]
            if split_name != "train":
                sp = sp[WINDOW_SIZE:]  # 2048-sample guard band
            sp_n = add_awgn(sp, snr_db, rng=rng)
            dfs.append(
                extract_windows_from_signal(
                    sp_n, label, window_size=WINDOW_SIZE, step=STEP,
                    sample_rate=SAMPLE_RATE, z_norm=True,
                )
            )
        df_all = pd.concat(dfs, ignore_index=True)
        df_aug, _ = add_time_series_features(df_all)
        Xs, ys = create_sequences(df_aug, AUGMENTED_FEATURES, seq_len=SEQ_LEN)
        X_list.append(Xs)
        y_list.append(ys)
    return np.concatenate(X_list, axis=0), np.concatenate(y_list, axis=0)


def dual_entropy_fuse(P_de: np.ndarray, P_fe: np.ndarray) -> np.ndarray:
    K = P_de.shape[1]
    h_de = -np.sum(P_de * np.log(P_de + 1e-12), axis=1, keepdims=True) / np.log(K)
    h_fe = -np.sum(P_fe * np.log(P_fe + 1e-12), axis=1, keepdims=True) / np.log(K)
    w_de = np.exp(-4.0 * h_de)
    w_fe = np.exp(-4.0 * h_fe)
    return (w_de * P_de + w_fe * P_fe) / (w_de + w_fe)


def main():
    seed_all(42)
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Retraining Tier-2 Dual GRU+Attention (Hann-windowed, fs={SAMPLE_RATE} Hz) on {device}...")

    de_raw, fe_raw = load_cwru_multichannel(str(ROOT / "CWRU_dataset" / "raw"), use_exact_file_id=True)
    # Trim each class so DE and FE have identical length
    for k in list(de_raw.keys()):
        m = min(len(de_raw[k]), len(fe_raw[k]))
        de_raw[k] = de_raw[k][:m].astype(np.float64)
        fe_raw[k] = fe_raw[k][:m].astype(np.float64)

    fractions = {"train": 0.60, "val": 0.10, "cal": 0.15, "test": 0.15}
    le = fit_label_encoder(sorted(de_raw.keys()))
    class_names = list(le.classes_)
    normal_idx = class_names.index("Normal")

    train_snrs = [None, 20.0, 15.0, 10.0, 5.0]
    val_snrs = [None, 10.0]

    X_tr_de, y_tr_de = extract_split_channel(de_raw, fractions, "train", train_snrs, seed_base=100)
    X_va_de, y_va_de = extract_split_channel(de_raw, fractions, "val", val_snrs, seed_base=200)
    X_tr_fe, y_tr_fe = extract_split_channel(fe_raw, fractions, "train", train_snrs, seed_base=300)
    X_va_fe, y_va_fe = extract_split_channel(fe_raw, fractions, "val", val_snrs, seed_base=400)

    sc_de = fit_seq_scaler(X_tr_de)
    sc_fe = fit_seq_scaler(X_tr_fe)

    X_tr_de_s = scale_seq(X_tr_de, sc_de).astype(np.float32)
    X_va_de_s = scale_seq(X_va_de, sc_de).astype(np.float32)
    X_tr_fe_s = scale_seq(X_tr_fe, sc_fe).astype(np.float32)
    X_va_fe_s = scale_seq(X_va_fe, sc_fe).astype(np.float32)

    y_tr_de_i = le.transform(y_tr_de)
    y_va_de_i = le.transform(y_va_de)
    y_tr_fe_i = le.transform(y_tr_fe)
    y_va_fe_i = le.transform(y_va_fe)

    model_config = {
        "input_size": X_tr_de_s.shape[2],
        "hidden_size": 128,
        "num_layers": 2,
        "num_classes": len(class_names),
        "dropout": 0.3,
        "bidirectional": True,
    }

    def _fit_one(X_tr, y_tr, X_va, y_va, name: str):
        seed_all(42)
        m = GRUAttentionClassifier(**model_config).to(device)
        tr_loader = DataLoader(
            TensorDataset(torch.as_tensor(X_tr, device=device), torch.as_tensor(y_tr, dtype=torch.long, device=device)),
            batch_size=64, shuffle=True,
        )
        va_loader = DataLoader(
            TensorDataset(torch.as_tensor(X_va, device=device), torch.as_tensor(y_va, dtype=torch.long, device=device)),
            batch_size=128, shuffle=False,
        )
        hist = train_model(m, tr_loader, va_loader, epochs=50, lr=1e-3, patience=10, verbose=False)
        print(f"  [{name}] best val_acc={max(hist['val_acc']):.4f} (epochs={len(hist['val_loss'])})")
        return m

    de_model = _fit_one(X_tr_de_s, y_tr_de_i, X_va_de_s, y_va_de_i, "DE_GRU")
    fe_model = _fit_one(X_tr_fe_s, y_tr_fe_i, X_va_fe_s, y_va_fe_i, "FE_GRU")

    # Calibrate conformal predictors strictly on CAL split (clean + 10 dB for noise-robust conformal)
    X_cal_de, y_cal_de = extract_split_channel(de_raw, fractions, "cal", [None], seed_base=500)
    X_cal_fe, y_cal_fe = extract_split_channel(fe_raw, fractions, "cal", [None], seed_base=500)
    n_cal = min(len(X_cal_de), len(X_cal_fe))
    P_cal_de = predict_proba(de_model, scale_seq(X_cal_de[:n_cal], sc_de).astype(np.float32), device)
    P_cal_fe = predict_proba(fe_model, scale_seq(X_cal_fe[:n_cal], sc_fe).astype(np.float32), device)
    P_cal_dual = dual_entropy_fuse(P_cal_de, P_cal_fe)
    y_cal_i = le.transform(y_cal_de[:n_cal])

    imp_lac = SplitConformalClassifier(score="lac", mondrian=False).calibrate(P_cal_dual, y_cal_i)
    imp_lac_mond = SplitConformalClassifier(score="lac", mondrian=True).calibrate(P_cal_dual, y_cal_i)
    imp_aps = SplitConformalClassifier(score="aps", mondrian=False).calibrate(P_cal_dual, y_cal_i)
    imp_aps_mond = SplitConformalClassifier(score="aps", mondrian=True).calibrate(P_cal_dual, y_cal_i)
    norm_mask = (y_cal_i == normal_idx)
    imp_anom = ConformalAnomalyDetector().calibrate(1.0 - np.max(P_cal_dual[norm_mask], axis=1))

    # Evaluate held-out TEST split across SNRs
    results = {}
    for snr in [None, 15.0, 10.0, 5.0]:
        X_te_de, y_te_de = extract_split_channel(de_raw, fractions, "test", [snr], seed_base=900)
        X_te_fe, y_te_fe = extract_split_channel(fe_raw, fractions, "test", [snr], seed_base=901)
        n_te = min(len(X_te_de), len(X_te_fe))
        P_de = predict_proba(de_model, scale_seq(X_te_de[:n_te], sc_de).astype(np.float32), device)
        P_fe = predict_proba(fe_model, scale_seq(X_te_fe[:n_te], sc_fe).astype(np.float32), device)
        P_dual = dual_entropy_fuse(P_de, P_fe)
        yt = le.transform(y_te_de[:n_te])
        yp_de = P_de.argmax(axis=1)
        yp_dual = P_dual.argmax(axis=1)
        tag = "clean" if snr is None else f"{int(snr)}dB"
        results[tag] = {
            "n": int(n_te),
            "de_acc": round(float(accuracy_score(yt, yp_de)), 4),
            "dual_acc": round(float(accuracy_score(yt, yp_dual)), 4),
            "dual_macro_f1": round(float(f1_score(yt, yp_dual, average="macro")), 4),
            "dual_mcc": round(float(matthews_corrcoef(yt, yp_dual)), 4),
        }
        print(f"  [TEST {tag:5s}] DE acc={results[tag]['de_acc']:.4f} | Dual acc={results[tag]['dual_acc']:.4f} | Macro-F1={results[tag]['dual_macro_f1']:.4f} | MCC={results[tag]['dual_mcc']:.4f}")

    # Save updated checkpoint (will also be migrated to weights_only=True + sibling JSON in Phase 5)
    out_path = ROOT / "models" / "sensor_gru_improved_dual.pt"
    ckpt = {
        "de_model_state": {k: v.cpu() for k, v in de_model.state_dict().items()},
        "fe_model_state": {k: v.cpu() for k, v in fe_model.state_dict().items()},
        "de_scaler": sc_de,
        "fe_scaler": sc_fe,
        "label_encoder": le,
        "model_config": model_config,
        "conformal_lac": imp_lac,
        "conformal_lac_mondrian": imp_lac_mond,
        "conformal_aps": imp_aps,
        "conformal_aps_mondrian": imp_aps_mond,
        "anomaly_detector": imp_anom,
        "hann_windowed": True,
        "sample_rate": SAMPLE_RATE,
        "test_metrics": results,
    }
    torch.save(ckpt, str(out_path))
    print(f"Saved Hann-windowed Tier-2 Dual GRU to {out_path} in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()

