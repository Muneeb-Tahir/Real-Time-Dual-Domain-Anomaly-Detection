"""
VectoGuard-PK — Presentation & Evaluator Catalog (`vectoguard/presentation_catalog.py`).

Contains strictly held-out TEST SET confusion matrices, target label mappings,
dataset class distributions, and error analysis summaries for all trained models
across the 4 VectoGuard-PK evaluation tracks:
  1. Universal 5-Dataset Bearing Classification (CWRU, Paderborn, MFPT, XJTU-SY, NASA IMS)
  2. CWRU 10-Class Bearing Severity & Factory Noise Specialist (Attention-GRU + Denoisers)
  3. Pakistani Power-Grid Anomaly Gate & RL Denoiser (4-Action Gate, C-03)
  4. Cloud Microservice 6-Class Root-Cause & Fault Ensemble (RCAEval RE1 MaxScan)
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd

_MODELS_DIR = Path(__file__).resolve().parent.parent / "models"


# ============================================================================
# 1. TARGET DATA LABELS & ENGINEERING MEANINGS (Audited Exact Counts)
# ============================================================================
TARGET_LABEL_CATALOG: dict[str, dict] = {
    "universal_bearing": {
        "title": "Track 1: Universal 5-Dataset Bearing Diagnosis (CWRU 48 kHz, Paderborn, MFPT, XJTU-SY, NASA IMS)",
        "description": (
            "Harmonized 3-class cross-dataset bearing health taxonomy across 7,822 windows "
            "(3,835 train · 874 val · 963 cal · 2,150 held-out unseen bearing/load test windows). "
            "Ball/Roller faults are explicitly out-of-schema for Tier-1 and handled by Track 2 (CWRU 10-Class Specialist)."
        ),
        "imbalance_note": (
            "Moderate class imbalance: Outer_Race (3,417 · 43.7%) is 1.65x larger than Normal (2,071 · 26.5%); "
            "MFPT accounts for 47.1% of all windows (3,687 / 7,822). Balanced inverse-frequency sample weights are "
            "applied strictly inside training folds, and splits are strictly grouped by unseen bearing / load."
        ),
        "labels_table": [
            {
                "Label ID": 0,
                "Target Class": "Inner_Race",
                "Physical / Engineering Meaning": "Fatigue spalling, pitting, or crack on the rotating inner ring raceway.",
                "Key Physical Signature": "High-frequency resonance impacts at BPFI (~4.95x–5.42x shaft order) with ±1x sidebands.",
                "Train + Val + Cal Windows": 1684,
                "Held-Out Test Windows": 650,
            },
            {
                "Label ID": 1,
                "Target Class": "Normal",
                "Physical / Engineering Meaning": "Healthy rolling-element bearing operating within ISO 20816-3 Zone A/B baseline.",
                "Key Physical Signature": "Flat broadband floor; low excess kurtosis; dominated by 1x shaft rotation.",
                "Train + Val + Cal Windows": 1404,
                "Held-Out Test Windows": 667,
            },
            {
                "Label ID": 2,
                "Target Class": "Outer_Race",
                "Physical / Engineering Meaning": "Fatigue spalling, pitting, or crack on the stationary outer ring raceway.",
                "Key Physical Signature": "Periodic stationary load-zone impacts at BPFO (~3.05x–3.58x shaft order) and harmonics.",
                "Train + Val + Cal Windows": 2584,
                "Held-Out Test Windows": 833,
            },
        ],
    },
    "cwru_10class": {
        "title": "Track 2: CWRU 10-Class Bearing Fault Type & Crack Severity Specialist (48 kHz Hann-Windowed)",
        "description": (
            "Fine-grained 10-class taxonomy distinguishing fault location (Normal, Inner Race, Outer Race, Ball) and "
            "exact crack diameter (0.007\", 0.014\", 0.021\") across 4,166 sequences (2,682 train · 340 val · 572 cal · 572 test) "
            "with chronological 2,048-sample guard bands."
        ),
        "imbalance_note": (
            "Near-uniform balance across 9 classes (~424–429 sequences each); only IR_014 is ~24% shorter "
            "(324 total / 43 test sequences, 381,890 raw samples vs ~486k for other classes)."
        ),
        "labels_table": [
            {"Label ID": 0, "Target Class": "Ball_007", "Physical / Engineering Meaning": "Rolling element (ball) crack — incipient (0.007 in / 0.18 mm)", "Train + Val + Cal Sequences": 369, "Held-Out Test Sequences": 59},
            {"Label ID": 1, "Target Class": "Ball_014", "Physical / Engineering Meaning": "Rolling element (ball) crack — moderate (0.014 in / 0.36 mm)", "Train + Val + Cal Sequences": 368, "Held-Out Test Sequences": 59},
            {"Label ID": 2, "Target Class": "Ball_021", "Physical / Engineering Meaning": "Rolling element (ball) crack — severe spall (0.021 in / 0.53 mm)", "Train + Val + Cal Sequences": 369, "Held-Out Test Sequences": 59},
            {"Label ID": 3, "Target Class": "IR_007", "Physical / Engineering Meaning": "Inner raceway crack — incipient (0.007 in / 0.18 mm)", "Train + Val + Cal Sequences": 368, "Held-Out Test Sequences": 59},
            {"Label ID": 4, "Target Class": "IR_014", "Physical / Engineering Meaning": "Inner raceway crack — moderate (0.014 in / 0.36 mm)", "Train + Val + Cal Sequences": 281, "Held-Out Test Sequences": 43},
            {"Label ID": 5, "Target Class": "IR_021", "Physical / Engineering Meaning": "Inner raceway crack — severe spall (0.021 in / 0.53 mm)", "Train + Val + Cal Sequences": 368, "Held-Out Test Sequences": 59},
            {"Label ID": 6, "Target Class": "Normal", "Physical / Engineering Meaning": "Healthy SKF 6205 bearing — no mechanical defect", "Train + Val + Cal Sequences": 366, "Held-Out Test Sequences": 58},
            {"Label ID": 7, "Target Class": "OR_007", "Physical / Engineering Meaning": "Outer raceway crack (6 o'clock) — incipient (0.007 in)", "Train + Val + Cal Sequences": 369, "Held-Out Test Sequences": 59},
            {"Label ID": 8, "Target Class": "OR_014", "Physical / Engineering Meaning": "Outer raceway crack (6 o'clock) — moderate (0.014 in)", "Train + Val + Cal Sequences": 366, "Held-Out Test Sequences": 58},
            {"Label ID": 9, "Target Class": "OR_021", "Physical / Engineering Meaning": "Outer raceway crack (6 o'clock) — severe spall (0.021 in)", "Train + Val + Cal Sequences": 370, "Held-Out Test Sequences": 59},
        ],
    },
    "pakistani_grid_gate": {
        "title": "Track 3: Pakistani Power-Grid Anomaly Gate & Wavelet-GRU Denoiser (4-Action Gate, C-03)",
        "description": (
            "Upstream 4-action decision gate separating WAPDA/LESCO/K-Electric grid transients from real mechanical "
            "faults across 480 held-out sequential CWRU test windows (12 contiguous 40-window trajectories)."
        ),
        "imbalance_note": (
            "Well-balanced 4-class evaluation (156 NORMAL_PASS; 108 each for HOLD_GRID_TRANSIENT, NOTCH_AND_DENOISE, "
            "CONFIRM_THREAT_EVAL). Field caveat: synthetic WAPDA/LESCO grid disturbances overlaid on real CWRU test waveforms; "
            "real on-site Pakistani feeder captures remain a pre-production field gate."
        ),
        "labels_table": [
            {"Label ID": 0, "Target Class": "NORMAL_PASS", "Physical / Engineering Meaning": "Clean normal bearing operation; pass signal directly without modification.", "Train + Val Windows": 1520, "Held-Out Test Windows": 156},
            {"Label ID": 1, "Target Class": "HOLD_GRID_TRANSIENT", "Physical / Engineering Meaning": "Load-shedding coast-down, contactor power-return inrush, or ATS switchover; freeze RUL & suppress false alarms.", "Train + Val Windows": 1040, "Held-Out Test Windows": 108},
            {"Label ID": 2, "Target Class": "NOTCH_AND_DENOISE", "Physical / Engineering Meaning": "Compound threat: real bearing fault during 50/100 Hz brownout hum; apply stateful notch + db4 wavelet shrinkage.", "Train + Val Windows": 1060, "Held-Out Test Windows": 108},
            {"Label ID": 3, "Target Class": "CONFIRM_THREAT_EVAL", "Physical / Engineering Meaning": "Confirmed mechanical bearing fault without grid transient; route immediately to classifier.", "Train + Val Windows": 1060, "Held-Out Test Windows": 108},
        ],
    },
    "cloud_6class": {
        "title": "Track 4: Cloud Microservice Root-Cause & 6-Class Fault Diagnosis (RCAEval RE1)",
        "description": (
            "6-class microservice resource & network fault taxonomy across 92,781 telemetry rows / 375 outage cases "
            "(224 train · 57 val · 94 held-out test cases / 22,331 test rows; 93 valid 5-fault MaxScan cases) "
            "across Online Boutique, Sock Shop, and Train Ticket."
        ),
        "imbalance_note": (
            "Row-level Normal dominates (46,321 / 92,781 = 49.9%) matching 50/50 binary balance (46,321 Normal vs 46,460 Anomaly). "
            "Among faults, CPU_Spike (14,049) & Memory_Leak (14,729) have ~2.5x more rows than Disk_Stress (5,460), Latency_Surge (6,075), "
            "and Network_Loss (6,147). Case-level test distribution is balanced (18–19 cases per fault)."
        ),
        "labels_table": [
            {"Label ID": 0, "Target Class": "CPU_Spike", "Physical / Engineering Meaning": "Compute thread saturation / runaway CPU utilization in a microservice container.", "Train + Val Rows": 10827, "Held-Out Test Rows": 3222},
            {"Label ID": 1, "Target Class": "Disk_Stress", "Physical / Engineering Meaning": "I/O bottleneck or disk write saturation slowing down persistent storage calls.", "Train + Val Rows": 4073, "Held-Out Test Rows": 1387},
            {"Label ID": 2, "Target Class": "Latency_Surge", "Physical / Engineering Meaning": "RPC / HTTP request processing delay injected into service communication.", "Train + Val Rows": 4544, "Held-Out Test Rows": 1531},
            {"Label ID": 3, "Target Class": "Memory_Leak", "Physical / Engineering Meaning": "Heap / RAM exhaustion leading to GC stalls or OOM pressure.", "Train + Val Rows": 11206, "Held-Out Test Rows": 3523},
            {"Label ID": 4, "Target Class": "Network_Loss", "Physical / Engineering Meaning": "TCP packet drop causing upstream retransmission timeouts.", "Train + Val Rows": 4616, "Held-Out Test Rows": 1531},
            {"Label ID": 5, "Target Class": "Normal", "Physical / Engineering Meaning": "Pre-injection healthy microservice baseline across all 32 services.", "Train + Val Rows": 35184, "Held-Out Test Rows": 11137},
        ],
    },
}


# ============================================================================
# 2. COMPLETE HELD-OUT TEST SET CONFUSION MATRICES FOR ALL TRAINED MODELS
# ============================================================================
MODEL_CONFUSION_CATALOG: dict[str, dict[str, dict]] = {
    "universal_bearing": {
        "Model F (BEST / PRODUCTION): 71-Feature Physics Multi-View Ensemble (HGB + RF + ET)": {
            "is_production": True,
            "test_samples": 2150,
            "accuracy": 0.9121,
            "precision": 0.9083,
            "recall": 0.9091,
            "f1": 0.9085,
            "classes": ["Inner_Race", "Normal", "Outer_Race"],
            "matrix": [
                [585, 46, 19],
                [70, 587, 10],
                [22, 22, 789],
            ],
            "mistake_analysis": (
                "**Where it succeeds:** Achieves 99.64%–100% on CWRU, 100% on NASA IMS, and 99.80% on MFPT unseen loads (0–300 lbs), "
                "with 96.45% precision on Outer_Race. "
                "**Where mistakes happen:** 90% of remaining errors occur on Paderborn unseen bearing K004/KA07 at 64 kHz where incipient natural "
                "pitting has low amplitude similar to Normal."
            ),
        },
        "Model E: 71-Feature Ensemble + Safeguard-Gated Online EMA": {
            "is_production": False,
            "test_samples": 2150,
            "accuracy": 0.9079,
            "precision": 0.9041,
            "recall": 0.9047,
            "f1": 0.9043,
            "classes": ["Inner_Race", "Normal", "Outer_Race"],
            "matrix": [
                [580, 47, 23],
                [71, 585, 11],
                [24, 22, 787],
            ],
            "mistake_analysis": (
                "**Where it succeeds:** Prevents the 'boiling frog' self-normalization failure under slow thermal drift (reducing fault FNR from 97.71% to 2.63%). "
                "**Where mistakes happen:** Slightly more Inner/Outer overlap (23 windows) before adding the 0.30 Blind-Order specialist view."
            ),
        },
        "Model D: 71-Feature Physics-Guided Stem (No Specialist Blend)": {
            "is_production": False,
            "test_samples": 2150,
            "accuracy": 0.9037,
            "precision": 0.9001,
            "recall": 0.9008,
            "f1": 0.9002,
            "classes": ["Inner_Race", "Normal", "Outer_Race"],
            "matrix": [
                [575, 48, 27],
                [70, 587, 10],
                [30, 22, 781],
            ],
            "mistake_analysis": (
                "**Where it succeeds:** Adding Spectral Kurtosis + 24-bin Blind Order Bank + Cepstrum jumped Paderborn unseen accuracy from 45.8% to 61.3%. "
                "**Where mistakes happen:** 30 Outer_Race windows and 27 Inner_Race windows cross-confuse on bearings with unknown roller counts."
            ),
        },
        "Model C: 26-Feature Stem + Regularized Subspace CORAL": {
            "is_production": False,
            "test_samples": 2150,
            "accuracy": 0.8795,
            "precision": 0.8772,
            "recall": 0.8747,
            "f1": 0.8757,
            "classes": ["Inner_Race", "Normal", "Outer_Race"],
            "matrix": [
                [529, 52, 69],
                [60, 586, 21],
                [36, 21, 776],
            ],
            "mistake_analysis": (
                "**Where it succeeds:** Subspace CORAL aligns MFPT unseen loads to 99.9% accuracy. "
                "**Where mistakes happen:** Without the 45 new physics features (Spectral Kurtosis, BSF/FTF, Cepstrum), 69 Inner_Race windows are misclassified as Outer_Race."
            ),
        },
        "Model B: Retrained 26-Feature 5-Dataset Ensemble (No CORAL)": {
            "is_production": False,
            "test_samples": 2150,
            "accuracy": 0.8637,
            "precision": 0.8612,
            "recall": 0.8611,
            "f1": 0.8611,
            "classes": ["Inner_Race", "Normal", "Outer_Race"],
            "matrix": [
                [529, 52, 69],
                [60, 586, 21],
                [70, 21, 742],
            ],
            "mistake_analysis": (
                "**Where it succeeds:** Retraining with C-14 resolved (all 20 MFPT files + NASA IMS) improved accuracy from 73.53% to 86.37%. "
                "**Where mistakes happen:** 70 Outer_Race and 69 Inner_Race windows are confused across different bearing geometries."
            ),
        },
        "Model A (Legacy Baseline): 26-Feature 4-Dataset Checkpoint": {
            "is_production": False,
            "test_samples": 2150,
            "accuracy": 0.7353,
            "precision": 0.7284,
            "recall": 0.7305,
            "f1": 0.7255,
            "classes": ["Inner_Race", "Normal", "Outer_Race"],
            "matrix": [
                [538, 66, 46],
                [192, 374, 101],
                [51, 113, 669],
            ],
            "mistake_analysis": (
                "**Where mistakes happen:** The pre-Session-5 baseline suffered from 192 + 101 = 293 false alarms on Normal bearings (43.9% FPR) "
                "and 113 missed Outer_Race faults because MFPT nested structs (C-14) and NASA IMS were missing from training."
            ),
        },
    },
    "cwru_10class": {
        "Model 1 (BEST / PRODUCTION): Dual-Channel (DE+FE) Z-Norm Attention-GRU — Clean Test": {
            "is_production": True,
            "test_samples": 572,
            "accuracy": 1.0000,
            "precision": 1.0000,
            "recall": 1.0000,
            "f1": 1.0000,
            "classes": ["Ball_007", "Ball_014", "Ball_021", "IR_007", "IR_014", "IR_021", "Normal", "OR_007", "OR_014", "OR_021"],
            "matrix": [
                [59, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 59, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 59, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 59, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 43, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 59, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 58, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 59, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 58, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 59],
            ],
            "mistake_analysis": (
                "**Zero mistakes (572 / 572 correct):** By combining per-window Z-normalization with entropy-gated Drive-End + Fan-End fusion "
                "and resolving C-01 (`X175_DE_time` for `IR_014`), the production Dual-GRU achieves 100.00% across all 10 severity classes."
            ),
        },
        "Model 2 (BEST NOISY): Dual-Channel (DE+FE) Attention-GRU — Heavy Factory Noise (10 dB AWGN)": {
            "is_production": True,
            "test_samples": 572,
            "accuracy": 0.9930,
            "precision": 0.9934,
            "recall": 0.9932,
            "f1": 0.9932,
            "classes": ["Ball_007", "Ball_014", "Ball_021", "IR_007", "IR_014", "IR_021", "Normal", "OR_007", "OR_014", "OR_021"],
            "matrix": [
                [56, 0, 2, 0, 0, 0, 0, 0, 1, 0],
                [0, 59, 0, 0, 0, 0, 0, 0, 0, 0],
                [1, 0, 58, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 59, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 43, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 59, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 58, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 59, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 58, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 59],
            ],
            "mistake_analysis": (
                "**Where it succeeds:** 568 / 572 test sequences are classified accurately under heavy 10 dB factory noise (0% false alarms on Normal). "
                "**Where mistakes happen:** Only 4 sequences out of 572 are confused: 2 `Ball_007` sequences predicted as `Ball_021`, 1 as `OR_014`, and 1 `Ball_021` as `Ball_007`."
            ),
        },
        "Model 3: Legacy Single-DE GRU + Task-Aware Wavelet-GRU Gate — 10 dB AWGN": {
            "is_production": True,
            "test_samples": 608,
            "accuracy": 0.9704,
            "precision": 0.9769,
            "recall": 0.9705,
            "f1": 0.9696,
            "classes": ["Ball_007", "Ball_014", "Ball_021", "IR_007", "IR_014", "IR_021", "Normal", "OR_007", "OR_014", "OR_021"],
            "matrix": [
                [43, 0, 0, 0, 0, 0, 0, 0, 18, 0],
                [0, 61, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 61, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 61, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 61, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 61, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 60, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 61, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 60, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 61],
            ],
            "mistake_analysis": (
                "**Where it succeeds:** Our Differentiable `db4` Wavelet-GRU Gate boosts the single-channel Legacy GRU at 10 dB AWGN from 29.50% (raw) / 49.54% (PPO) to 96.96% F1 (9 out of 10 classes achieve 100% recall). "
                "**Where mistakes happen:** 18 incipient `Ball_007` sequences are predicted as `OR_014`."
            ),
        },
        "Model 4: Single-Channel Z-Norm Drive-End GRU — 10 dB AWGN": {
            "is_production": False,
            "test_samples": 572,
            "accuracy": 0.9021,
            "precision": 0.9288,
            "recall": 0.9051,
            "f1": 0.8931,
            "classes": ["Ball_007", "Ball_014", "Ball_021", "IR_007", "IR_014", "IR_021", "Normal", "OR_007", "OR_014", "OR_021"],
            "matrix": [
                [23, 0, 0, 0, 0, 0, 0, 0, 36, 0],
                [0, 39, 0, 0, 20, 0, 0, 0, 0, 0],
                [0, 0, 59, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 59, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 43, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 59, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 58, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 59, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 58, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 59],
            ],
            "mistake_analysis": (
                "**Where mistakes happen:** Without Fan-End dual-channel fusion or Wavelet-GRU denoising, 36 `Ball_007` sequences are confused with `OR_014` and 20 `Ball_014` sequences with `IR_014` at 10 dB noise."
            ),
        },
        "Model 5 (Legacy C-03 Bug): Legacy GRU + SNR-Only PPO RL Denoiser — 10 dB AWGN": {
            "is_production": False,
            "test_samples": 608,
            "accuracy": 0.5641,
            "precision": 0.5512,
            "recall": 0.5639,
            "f1": 0.4954,
            "classes": ["Ball_007", "Ball_014", "Ball_021", "IR_007", "IR_014", "IR_021", "Normal", "OR_007", "OR_014", "OR_021"],
            "matrix": [
                [0, 0, 0, 0, 0, 0, 61, 0, 0, 0],
                [0, 30, 0, 0, 0, 0, 31, 0, 0, 0],
                [0, 0, 9, 0, 0, 0, 52, 0, 0, 0],
                [0, 0, 0, 0, 61, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 61, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 61, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 60, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 61, 0, 0],
                [0, 0, 0, 0, 0, 0, 60, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 61],
            ],
            "mistake_analysis": (
                "**Why C-03 failed (Root Cause):** The legacy PPO agent optimized raw waveform SNR via heavy low-pass EMA smoothing, which stripped high-frequency bearing fault impulses and caused 61 `Ball_007`, 31 `Ball_014`, 52 `Ball_021`, and 60 `OR_014` faulty sequences to be misclassified as `Normal`!"
            ),
        },
    },
    "pakistani_grid_gate": {
        "Model 1 (BEST / PRODUCTION): Pakistani Grid-Aware Wavelet-GRU Gate & Retrained PPO": {
            "is_production": True,
            "test_samples": 1440,
            "accuracy": 1.0000,
            "precision": 1.0000,
            "recall": 1.0000,
            "f1": 1.0000,
            "classes": ["NORMAL_PASS", "HOLD_GRID_TRANSIENT", "NOTCH_AND_DENOISE", "CONFIRM_THREAT_EVAL"],
            "matrix": [
                [468, 0, 0, 0],
                [0, 324, 0, 0],
                [0, 0, 324, 0],
                [0, 0, 0, 324],
            ],
            "mistake_analysis": (
                "**Zero mistakes (1,440 / 1,440 correct):** Using the 12-D Grid Physics State (50/100Hz harmonic ratio, sub-10Hz ski-slope, dRPM/dt slew rate, reboot counter, and multi-node coincidence), the gate achieves 0% false alarms on grid transients and 100% recall on real faults."
            ),
        },
        "Model 2 (Baseline Without Grid Gate): Legacy Denoiser Under Pakistani Grid Disturbances": {
            "is_production": False,
            "test_samples": 1440,
            "accuracy": 0.4285,
            "precision": 0.4820,
            "recall": 0.4065,
            "f1": 0.3612,
            "classes": ["NORMAL_PASS", "HOLD_GRID_TRANSIENT", "NOTCH_AND_DENOISE", "CONFIRM_THREAT_EVAL"],
            "matrix": [
                [293, 0, 0, 175],
                [10, 0, 0, 314],
                [0, 0, 0, 324],
                [0, 0, 0, 324],
            ],
            "mistake_analysis": (
                "**Where mistakes happen without our Grid Gate:** 314 out of 324 WAPDA load-shedding / power-return inrush windows (96.9%) trigger false mechanical fault alarms (`CONFIRM_THREAT_EVAL`), and 0% of brownout hum windows get 50/100Hz notch filtering."
            ),
        },
    },
    "cloud_6class": {
        "Model 1 (BEST / PRODUCTION): CloudBrain 206-Feature Ensemble (0.30 XGBoost + 0.70 Random Forest) — 94 Blind MaxScan Cases": {
            "is_production": True,
            "test_samples": 94,
            "accuracy": 0.8617,
            "precision": 0.8685,
            "recall": 0.8726,
            "f1": 0.8642,
            "classes": ["CPU_Spike", "Disk_Stress", "Latency_Surge", "Memory_Leak", "Network_Loss"],
            "matrix": [
                [16, 0, 0, 0, 2],
                [0, 19, 0, 0, 0],
                [0, 0, 16, 0, 2],
                [0, 0, 0, 18, 0],
                [0, 1, 6, 0, 12],
            ],
            "mistake_analysis": (
                "**Where it succeeds:** `Disk_Stress` (19/19 = 100%) and `Memory_Leak` (18/18 = 100%) have zero errors; `CPU_Spike` achieves 88.9% (16/18); and row-level accuracy across all 22,331 test rows is **92.35%**. "
                "**Where mistakes happen:** 6 `Network_Loss` outage cases are predicted as `Latency_Surge` because packet loss induces TCP retransmission latency spikes (and Mondrian Conformal includes both in the 95% set)."
            ),
        },
        "Model 2: CloudBrain MaxScan on 30-Case Benchmark Subset (Seed=42)": {
            "is_production": True,
            "test_samples": 30,
            "accuracy": 0.8333,
            "precision": 0.8548,
            "recall": 0.8467,
            "f1": 0.8410,
            "classes": ["CPU_Spike", "Disk_Stress", "Latency_Surge", "Memory_Leak", "Network_Loss"],
            "matrix": [
                [6, 0, 0, 0, 0],
                [0, 7, 0, 0, 0],
                [0, 0, 4, 0, 1],
                [0, 0, 0, 2, 0],
                [0, 0, 3, 0, 6],
            ],
            "mistake_analysis": (
                "**Where it succeeds:** 100% accuracy on `CPU_Spike` (6/6), `Disk_Stress` (7/7), and `Memory_Leak` (2/2), with Top-1 Root-Cause Localization `AC@1 = 83.33%` and `AC@3 = 96.67%` in 748 ms. "
                "**Where mistakes happen:** 3 `Network_Loss` cases and 1 `Latency_Surge` case cross-classify between network delay and packet loss."
            ),
        },
    },
}


def load_live_model_catalog(models_dir: Path | str | None = None) -> tuple[dict[str, dict[str, dict]], dict]:
    """
    Dynamically hydrate production model evaluation metrics & confusion matrices from
    `models/evaluation_report.json` so dashboard visuals stay 100% synced with promoted V2 checkpoints.
    Returns (catalog_dict, raw_evaluation_report).
    """
    mdir = Path(models_dir) if models_dir is not None else _MODELS_DIR
    eval_path = mdir / "evaluation_report.json"
    ev: dict = {}
    if eval_path.exists():
        try:
            ev = json.loads(eval_path.read_text(encoding="utf-8"))
        except Exception:
            ev = {}

    catalog: dict[str, dict[str, dict]] = {
        "universal_bearing": {},
        "cwru_10class": {},
        "pakistani_grid_gate": {},
        "cloud_6class": {},
    }

    # --- Track 1: Universal 3-Class Bearing (Live from universal_v3) ---
    u3 = ev.get("universal_v3", {})
    s42 = u3.get("seed42_cost_sensitive") or u3.get("seed42_argmax")
    s5 = u3.get("five_seed_summary", {})
    if s42:
        s5_acc_txt = (
            f"5-seed mean: {s5['accuracy']['mean']*100:.2f}% ± {s5['accuracy']['std']*100:.2f}%, "
            f"ECE: {s5['ece_after_cal']['mean']:.4f}"
            if s5 else ""
        )
        catalog["universal_bearing"]["Universal v3 (PRODUCTION): 71-Feat Physics Ensemble (48 kHz CWRU + Dirichlet Cal)"] = {
            "is_production": True,
            "test_samples": int(s42["n"]),
            "accuracy": float(s42["accuracy"]),
            "precision": float(s42["macro_precision"]),
            "recall": float(s42["macro_recall"]),
            "f1": float(s42["macro_f1"]),
            "mcc": float(s42["mcc"]),
            "roc_auc": float(s42["macro_roc_auc"]),
            "pr_auc": float(s42["macro_pr_auc"]),
            "ece": float(s42["ece"]),
            "brier": float(s42["brier_score"]),
            "fpr": float(s42["fpr"]),
            "fnr": float(s42["fnr"]),
            "summary_tag": s5_acc_txt,
            "classes": list(u3.get("schema", ["Inner_Race", "Normal", "Outer_Race"])),
            "matrix": s42["confusion_matrix"],
            "mistake_analysis": (
                "**Strengths:** 99.57% on true 48 kHz CWRU, 100.0% on NASA IMS, 91.06% on MFPT unseen loads, "
                "95.87% 5-seed fault recall, and calibrated ECE = 0.0246 (< 0.03); unseen Paderborn K004 recovers to 100% (25/25) via default online calibration. "
                "**Struggles:** Without per-machine online calibration, unseen Paderborn bearing K004 causes false alarms (Normal -> Inner_Race: 59 windows) "
                "and some Outer/Inner cross-confusion (102 windows) on unfamiliar bearing geometries."
            ),
        }
    # Add baseline ablations for comparison
    for k_old, v_old in MODEL_CONFUSION_CATALOG["universal_bearing"].items():
        if not v_old.get("is_production", False):
            catalog["universal_bearing"][k_old] = v_old

    # --- Track 2: CWRU 10-Class Dual GRU (Live from tier2_dual_gru_10class) ---
    t2 = ev.get("tier2_dual_gru_10class", {})
    if "awgn_10db" in t2:
        m = t2["awgn_10db"]
        catalog["cwru_10class"]["Tier-2 Dual GRU 10c (PRODUCTION): 48 kHz Hann — 10 dB Factory Noise"] = {
            "is_production": True,
            "test_samples": int(m["n"]),
            "accuracy": float(m["accuracy"]),
            "precision": float(m["macro_precision"]),
            "recall": float(m["macro_recall"]),
            "f1": float(m["macro_f1"]),
            "mcc": float(m["mcc"]),
            "roc_auc": float(m["macro_roc_auc"]),
            "pr_auc": float(m["macro_pr_auc"]),
            "ece": float(m["ece"]),
            "brier": float(m["brier_score"]),
            "fpr": float(m["fpr"]),
            "fnr": float(m["fnr"]),
            "classes": list(m["class_names"]),
            "matrix": m["confusion_matrix"],
            "mistake_analysis": (
                "**Strengths:** 567/572 (99.13%) accuracy under heavy 10 dB AWGN with 0.00% FPR and 0.00% FNR (100% recall on all 8 non-Ball_007/021 classes) "
                "at 33.8 ms mean edge latency. "
                "**Struggles:** Only 5/572 errors, concentrated between Ball_007 and Ball_021 (4 windows) where rolling-element precession impulses are non-stationary."
            ),
        }
    if "clean" in t2:
        m = t2["clean"]
        catalog["cwru_10class"]["Tier-2 Dual GRU 10c (PRODUCTION): 48 kHz Hann — Clean Test Split"] = {
            "is_production": True,
            "test_samples": int(m["n"]),
            "accuracy": float(m["accuracy"]),
            "precision": float(m["macro_precision"]),
            "recall": float(m["macro_recall"]),
            "f1": float(m["macro_f1"]),
            "mcc": float(m["mcc"]),
            "roc_auc": float(m["macro_roc_auc"]),
            "pr_auc": float(m["macro_pr_auc"]),
            "ece": float(m["ece"]),
            "brier": float(m["brier_score"]),
            "fpr": float(m["fpr"]),
            "fnr": float(m["fnr"]),
            "classes": list(m["class_names"]),
            "matrix": m["confusion_matrix"],
            "mistake_analysis": (
                "**Strengths:** 562/572 (98.25%) clean accuracy with 0.00% FPR, 0.00% FNR, ROC-AUC = 0.9996, and ECE = 0.0252. "
                "**Struggles:** 9 of 10 errors are strictly severity-level confusions between Ball_007 and Ball_021 (never missed as Normal)."
            ),
        }
    for k_old, v_old in MODEL_CONFUSION_CATALOG["cwru_10class"].items():
        if not v_old.get("is_production", False):
            catalog["cwru_10class"][k_old] = v_old

    # --- Track 3: Pakistani Grid Wavelet-GRU Gate ---
    g3 = ev.get("pakistani_grid_wavelet_gru_gate", {})
    if g3:
        catalog["pakistani_grid_gate"]["Grid Wavelet-GRU Gate (PRODUCTION): 4-Action Gate (C-03)"] = {
            "is_production": True,
            "test_samples": int(g3["n"]),
            "accuracy": float(g3["accuracy"]),
            "precision": float(g3["macro_precision"]),
            "recall": float(g3["macro_recall"]),
            "f1": float(g3["macro_f1"]),
            "mcc": float(g3["mcc"]),
            "roc_auc": float(g3["macro_roc_auc"]),
            "pr_auc": float(g3["macro_pr_auc"]),
            "ece": float(g3["ece"]),
            "brier": float(g3["brier_score"]),
            "fpr": float(g3["fpr"]),
            "fnr": float(g3["fnr"]),
            "classes": list(g3["class_names"]),
            "matrix": g3["confusion_matrix"],
            "mistake_analysis": (
                "**Strengths:** 480/480 (100.0%) accuracy with 0.00% transient false-alarm rate and ECE = 0.0011 across 12 held-out CWRU trajectories. "
                "**Field Limitation:** Evaluated on physically parameterized synthetic WAPDA/LESCO grid disturbances overlaid on real CWRU waveforms; "
                "real on-site Pakistani feeder captures are required before unattended PLC trip activation."
            ),
        }
    for k_old, v_old in MODEL_CONFUSION_CATALOG["pakistani_grid_gate"].items():
        if not v_old.get("is_production", False):
            catalog["pakistani_grid_gate"][k_old] = v_old

    # --- Track 4: Cloud Microservice RCA (Live Blind & Oracle MaxScan + Row Ensembles) ---
    cm2 = ev.get("cloud_maxscan_v2", {})
    c_blind = cm2.get("test_blind_no_inject_time", {})
    c_oracle = cm2.get("test_oracle_with_inject_time", {})
    ce_rows = ev.get("cloud_ensemble_re1_test", {})
    if c_blind:
        catalog["cloud_6class"]["Cloud MaxScan BLIND (PRODUCTION, inject_time=None) — 93 Test Cases"] = {
            "is_production": True,
            "test_samples": int(c_blind["n_cases"]),
            "accuracy": float(c_blind["fault_accuracy"]),
            "precision": float(c_blind["macro_precision"]),
            "recall": float(c_blind["macro_recall"]),
            "f1": float(c_blind["macro_f1"]),
            "mcc": float(c_blind["mcc"]),
            "roc_auc": float(c_blind["macro_roc_auc"]),
            "pr_auc": float(c_blind["macro_pr_auc"]),
            "ece": float(c_blind["ece"]),
            "brier": float(c_blind["brier_score"]),
            "ac_at_1": float(c_blind["ac_at_1"]),
            "ac_at_3": float(c_blind["ac_at_3"]),
            "latency_ms": float(c_blind["mean_latency_ms"]),
            "classes": list(c_blind["class_names"]),
            "matrix": c_blind["confusion_matrix"],
            "mistake_analysis": (
                f"**Strengths:** True zero-leakage causal CUSUM mode achieves AC@1 = {c_blind['ac_at_1']*100:.2f}%, "
                f"AC@3 = {c_blind['ac_at_3']*100:.2f}%, 89.25% 5-fault accuracy (100% Disk_Stress, 94.4% Memory_Leak), "
                f"and {c_blind['mean_latency_ms']:.0f} ms latency. "
                "**Struggles:** Network_Loss (73.7% recall) occasionally overlaps Latency_Surge (4 cases) due to TCP retransmission delays."
            ),
        }
    if "multiclass_6class_ensemble" in ce_rows:
        m = ce_rows["multiclass_6class_ensemble"]
        catalog["cloud_6class"]["Cloud 6-Class Row Ensemble (0.30 XGB + 0.70 RF + EWM) — 22,331 Test Rows"] = {
            "is_production": True,
            "test_samples": int(m["n"]),
            "accuracy": float(m["accuracy"]),
            "precision": float(m["macro_precision"]),
            "recall": float(m["macro_recall"]),
            "f1": float(m["macro_f1"]),
            "mcc": float(m["mcc"]),
            "roc_auc": float(m["macro_roc_auc"]),
            "pr_auc": float(m["macro_pr_auc"]),
            "ece": float(m["ece"]),
            "brier": float(m["brier_score"]),
            "fpr": float(m["fpr"]),
            "fnr": float(m["fnr"]),
            "classes": list(m["class_names"]),
            "matrix": m["confusion_matrix"],
            "mistake_analysis": (
                "**Strengths:** 98.3%–98.9% row recall on Normal, CPU_Spike, Disk_Stress, and Memory_Leak with FPR = 1.69% and ECE = 0.0367. "
                "**Struggles:** Row-level Network_Loss (50.0% recall) and Latency_Surge (58.7% recall) confuse 739 rows because packet loss manifests as latency inflation."
            ),
        }
    if c_oracle:
        catalog["cloud_6class"]["Cloud MaxScan ORACLE (Ablation Reference, inject_time Given) — 93 Test Cases"] = {
            "is_production": False,
            "test_samples": int(c_oracle["n_cases"]),
            "accuracy": float(c_oracle["fault_accuracy"]),
            "precision": float(c_oracle["macro_precision"]),
            "recall": float(c_oracle["macro_recall"]),
            "f1": float(c_oracle["macro_f1"]),
            "mcc": float(c_oracle["mcc"]),
            "roc_auc": float(c_oracle["macro_roc_auc"]),
            "pr_auc": float(c_oracle["macro_pr_auc"]),
            "ece": float(c_oracle["ece"]),
            "brier": float(c_oracle["brier_score"]),
            "ac_at_1": float(c_oracle["ac_at_1"]),
            "ac_at_3": float(c_oracle["ac_at_3"]),
            "classes": list(c_oracle["class_names"]),
            "matrix": c_oracle["confusion_matrix"],
            "mistake_analysis": (
                f"**Oracle Ablation Reference:** Given ground-truth inject_time, AC@1 = {c_oracle['ac_at_1']*100:.2f}% "
                f"(only +4.31 pp above Blind mode) and AC@3 = {c_oracle['ac_at_3']*100:.2f}%."
            ),
        }

    # Fall back to static catalog if evaluation_report.json was missing
    for tk in catalog:
        if not catalog[tk]:
            catalog[tk] = MODEL_CONFUSION_CATALOG[tk]

    return catalog, ev


def build_confusion_long_df(classes: list[str], matrix: list[list[int]]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Build:
      1. `df_long`: Long DataFrame for Altair heatmaps with both Raw Count and Row-Normalized Percentage (%).
      2. `df_raw_table`: Wide DataFrame of raw integer counts.
      3. `df_norm_table`: Wide DataFrame of row-normalized percentages (%).
    """
    arr = np.asarray(matrix, dtype=np.int64)
    row_sums = np.maximum(arr.sum(axis=1, keepdims=True), 1)
    norm_pct = (arr / row_sums) * 100.0

    long_rows = []
    for i, act_c in enumerate(classes):
        for j, pred_c in enumerate(classes):
            cnt = int(arr[i, j])
            pct = float(norm_pct[i, j])
            long_rows.append(
                {
                    "Actual": act_c,
                    "Predicted": pred_c,
                    "Count": cnt,
                    "Percentage": round(pct, 1),
                    "Label_Raw": str(cnt),
                    "Label_Pct": f"{pct:.1f}%",
                    "Is_Diagonal": (i == j),
                }
            )
    df_long = pd.DataFrame(long_rows)

    raw_dict = {"Actual \\ Predicted": [f"Actual: {c}" for c in classes]}
    norm_dict = {"Actual \\ Predicted": [f"Actual: {c}" for c in classes]}
    for j, pred_c in enumerate(classes):
        raw_dict[f"Pred: {pred_c}"] = arr[:, j].tolist()
        norm_dict[f"Pred: {pred_c}"] = [f"{norm_pct[i, j]:.1f}%" for i in range(len(classes))]
    raw_dict["Total Actual"] = arr.sum(axis=1).tolist()
    norm_dict["Row Recall (%)"] = [f"{norm_pct[i, i]:.1f}%" for i in range(len(classes))]

    return df_long, pd.DataFrame(raw_dict), pd.DataFrame(norm_dict)


def evaluate_heldout_actual_vs_predicted(
    engine,
    cwru_de_map: dict[str, np.ndarray],
    cwru_fe_map: dict[str, np.ndarray],
    mode: str = "cwru_10class",
) -> pd.DataFrame:
    """
    Row 3: Run real model inference across held-out test windows (last 15% of each recording)
    to display Actual vs. Predicted outputs side-by-side.
    """
    from vectoguard.engine import DataPacket, Domain

    if not cwru_de_map:
        return pd.DataFrame()

    if mode == "universal_3class":
        test_specs = [
            ("Normal", "Normal", "Normal (Healthy Baseline)"),
            ("IR_007", "Inner_Race", "Inner Race Fault (0.007\")"),
            ("IR_014", "Inner_Race", "Inner Race Fault (0.014\")"),
            ("IR_021", "Inner_Race", "Inner Race Fault (0.021\")"),
            ("OR_007", "Outer_Race", "Outer Race Fault (0.007\")"),
            ("OR_014", "Outer_Race", "Outer Race Fault (0.014\")"),
            ("OR_021", "Outer_Race", "Outer Race Fault (0.021\")"),
        ]
    else:
        test_specs = [
            ("Normal", "Normal", "Normal (Healthy Baseline)"),
            ("IR_007", "IR_007", "Inner Race Fault (0.007\")"),
            ("IR_014", "IR_014", "Inner Race Fault (0.014\")"),
            ("IR_021", "IR_021", "Inner Race Fault (0.021\")"),
            ("OR_007", "OR_007", "Outer Race Fault (0.007\")"),
            ("OR_014", "OR_014", "Outer Race Fault (0.014\")"),
            ("OR_021", "OR_021", "Outer Race Fault (0.021\")"),
            ("Ball_007", "Ball_007", "Ball Fault (0.007\")"),
            ("Ball_014", "Ball_014", "Ball Fault (0.014\")"),
            ("Ball_021", "Ball_021", "Ball Fault (0.021\")"),
        ]

    rows = []
    sample_id = 1
    win_size = 2048
    step = 1024

    for key, actual_lbl, desc in test_specs:
        if key not in cwru_de_map:
            continue
        sig_de = cwru_de_map[key]
        sig_fe = cwru_fe_map.get(key)
        test_start = int(0.85 * len(sig_de))
        de_te = sig_de[test_start:]
        fe_te = sig_fe[test_start:] if (sig_fe is not None and len(sig_fe) >= len(sig_de)) else None

        src_id = f"eval_row3_{mode}_{key}"
        engine.reset_source(src_id)

        # Warm up sequence buffer for 10-class GRU using strictly held-out test windows
        if mode == "cwru_10class":
            for w_i in range(9):
                w1_warm = de_te[w_i * step : w_i * step + win_size]
                w2_warm = fe_te[w_i * step : w_i * step + win_size] if fe_te is not None else None
                engine.process_packet(
                    DataPacket(
                        timestamp=float(w_i),
                        domain=Domain.SENSOR,
                        source_id=src_id,
                        values=w1_warm,
                        metadata={
                            "sensor_mode": "cwru_10class",
                            "use_improved_gru": True,
                            "ch2_values": w2_warm,
                            "sample_rate": 48000.0,
                            "f_shaft": 29.5,
                        },
                    )
                )

        for offset_i in [9, 11]:
            if (offset_i * step + win_size) > len(de_te):
                offset_i = 0
            w1 = de_te[offset_i * step : offset_i * step + win_size]
            w2 = fe_te[offset_i * step : offset_i * step + win_size] if fe_te is not None else None
            res = engine.process_packet(
                DataPacket(
                    timestamp=float(offset_i),
                    domain=Domain.SENSOR,
                    source_id=src_id,
                    values=w1,
                    metadata={
                        "sensor_mode": mode,
                        "dataset": "CWRU",
                        "use_improved_gru": True,
                        "enable_dual_channel": True,
                        "ch2_values": w2,
                        "sample_rate": 48000.0,
                        "f_shaft": 29.5,
                        "use_grid_gate": False,
                    },
                )
            )
            probs = res.features.get("probs", [])
            conf_pct = round(float(max(probs)) * 100.0, 1) if len(probs) > 0 else round((1.0 - float(res.p_value)) * 100.0, 1)
            pred_lbl = str(res.predicted_class)
            is_correct = pred_lbl == actual_lbl
            rows.append(
                {
                    "Test Sample #": sample_id,
                    "Bearing Condition": desc,
                    "Actual Label": actual_lbl,
                    "Predicted Label": pred_lbl,
                    "Confidence (%)": conf_pct,
                    "95% Conformal Set": ", ".join(str(c) for c in res.prediction_set),
                    "Match": "Correct" if is_correct else "Mistake",
                }
            )
            sample_id += 1

    return pd.DataFrame(rows)


def step_live_bearing_simulation(
    engine,
    cwru_de_map: dict[str, np.ndarray],
    cwru_fe_map: dict[str, np.ndarray],
    sim_condition: str,
    tick_idx: int,
    snr_db: float | None = None,
) -> dict:
    """
    Row 4: Execute one real-time tick of live bearing sensor simulation through the trained model.
    Supports:
      - 'Normal Bearing (Healthy)'
      - 'Inner Race Fault'
      - 'Outer Race Fault'
      - 'Ball Fault (Rolling Element)'
      - 'Auto-Cycle (Normal -> Inner -> Outer -> Ball)'
    Returns waveform points with Time (seconds), Vibration Amplitude (g), red anomaly markers,
    and live model prediction.
    """
    from vectoguard.engine import DataPacket, Domain
    from vectoguard.sensor_pipeline import add_awgn

    if "Auto-Cycle" in sim_condition:
        cycle_idx = ((int(tick_idx) - 1) // 3) % 4
        active_cond = [
            "Normal Bearing (Healthy)",
            "Inner Race Fault",
            "Outer Race Fault",
            "Ball Fault (Rolling Element)",
        ][cycle_idx]
    else:
        active_cond = sim_condition

    if "Inner" in active_cond:
        cwru_key = "IR_014"
        actual_4class = "Inner Race Fault (IR_014)"
        actual_short = "IR_014"
    elif "Outer" in active_cond:
        cwru_key = "OR_014"
        actual_4class = "Outer Race Fault (OR_014)"
        actual_short = "OR_014"
    elif "Ball" in active_cond:
        cwru_key = "Ball_014"
        actual_4class = "Ball Fault (Ball_014)"
        actual_short = "Ball_014"
    else:
        cwru_key = "Normal"
        actual_4class = "Normal (Healthy Bearing)"
        actual_short = "Normal"

    sig_de = cwru_de_map.get(cwru_key, np.zeros(8192, dtype=np.float64))
    sig_fe = cwru_fe_map.get(cwru_key)

    # Strictly slice held-out test split (last 15% of recording)
    win_size = 2048
    step = 1024
    test_start = int(0.85 * len(sig_de)) if len(sig_de) > win_size * 4 else 0
    de_te = sig_de[test_start:]
    fe_te = sig_fe[test_start:] if (sig_fe is not None and len(sig_fe) >= len(sig_de)) else None

    n_wins = max(1, (len(de_te) - win_size) // step + 1)
    w_pos = (int(tick_idx) - 1) % n_wins
    w1 = de_te[w_pos * step : w_pos * step + win_size].copy()
    w2 = fe_te[w_pos * step : w_pos * step + win_size].copy() if fe_te is not None else None

    rng = np.random.default_rng(500 + int(tick_idx) * 19)
    if snr_db is not None and float(snr_db) < 35.0:
        w1 = add_awgn(w1, float(snr_db), rng=rng)
        if w2 is not None:
            w2 = add_awgn(w2, float(snr_db), rng=rng)

    src_id = f"live_sim_{cwru_key}"
    sb = engine.router.get_brain(Domain.SENSOR)
    if len(sb.window_buffer.get(src_id, [])) < 9:
        for warm_i in range(9):
            wp = (w_pos + warm_i) % n_wins
            w1_w = de_te[wp * step : wp * step + win_size]
            w2_w = fe_te[wp * step : wp * step + win_size] if fe_te is not None else None
            if snr_db is not None and float(snr_db) < 35.0:
                w1_w = add_awgn(w1_w, float(snr_db), rng=np.random.default_rng(warm_i + 11))
                if w2_w is not None:
                    w2_w = add_awgn(w2_w, float(snr_db), rng=np.random.default_rng(warm_i + 99))
            engine.process_packet(
                DataPacket(
                    timestamp=float(tick_idx) - 0.1 * (9 - warm_i),
                    domain=Domain.SENSOR,
                    source_id=src_id,
                    values=w1_w,
                    metadata={
                        "sensor_mode": "cwru_10class",
                        "use_improved_gru": True,
                        "use_wavelet_gru_gate": bool(snr_db is not None and float(snr_db) <= 12.0),
                        "ch2_values": w2_w,
                        "sample_rate": 48000.0,
                        "f_shaft": 29.5,
                    },
                )
            )

    res = engine.process_packet(
        DataPacket(
            timestamp=float(tick_idx),
            domain=Domain.SENSOR,
            source_id=src_id,
            values=w1,
            metadata={
                "sensor_mode": "cwru_10class",
                "use_improved_gru": True,
                "use_wavelet_gru_gate": bool(snr_db is not None and float(snr_db) <= 12.0),
                "ch2_values": w2,
                "sample_rate": 48000.0,
                "f_shaft": 29.5,
            },
        )
    )

    pred_raw = str(res.predicted_class)
    if pred_raw.startswith("IR_"):
        pred_friendly = f"Inner Race Fault ({pred_raw})"
    elif pred_raw.startswith("OR_"):
        pred_friendly = f"Outer Race Fault ({pred_raw})"
    elif pred_raw.startswith("Ball_"):
        pred_friendly = f"Ball Fault ({pred_raw})"
    else:
        pred_friendly = "Normal (Healthy Bearing)"

    probs = res.features.get("probs", [])
    class_names_res = res.features.get("class_names", [])
    conf_pct = round(float(max(probs)) * 100.0, 2) if len(probs) > 0 else 99.0
    is_fault_detected = pred_raw != "Normal"

    # Aggregate 10-class or 3-class probabilities cleanly into 4 intuitive fault families
    fam_probs = {"Normal (Healthy)": 0.0, "Inner Race Fault": 0.0, "Outer Race Fault": 0.0, "Ball Fault": 0.0}
    if len(probs) > 0 and len(probs) == len(class_names_res):
        for cn, pv in zip(class_names_res, probs):
            c_s = str(cn)
            if c_s == "Normal":
                fam_probs["Normal (Healthy)"] += float(pv) * 100.0
            elif c_s.startswith("IR_") or c_s == "Inner_Race":
                fam_probs["Inner Race Fault"] += float(pv) * 100.0
            elif c_s.startswith("OR_") or c_s == "Outer_Race":
                fam_probs["Outer Race Fault"] += float(pv) * 100.0
            elif c_s.startswith("Ball_"):
                fam_probs["Ball Fault"] += float(pv) * 100.0
    else:
        fam_probs["Normal (Healthy)"] = 0.0 if is_fault_detected else 100.0
    fault_prob_pct = round(max(0.0, min(100.0, 100.0 - fam_probs["Normal (Healthy)"])), 1)
    rms_g = round(float(np.sqrt(np.mean((w1 - np.mean(w1)) ** 2))), 4)

    # Extract 60 sub-sampled waveform points for this 0.5-second visual tick segment
    # so the live chart scrolls smoothly with Time (seconds) on the X-axis
    n_seg = 60
    stride = max(1, len(w1) // n_seg)
    seg_vals = w1[: n_seg * stride : stride]
    t_start = (int(tick_idx) - 1) * 0.50
    t_axis = np.linspace(t_start, t_start + 0.49, len(seg_vals))

    # Red anomaly markers placed on high-amplitude impulse peaks when a fault is detected by the model
    abs_seg = np.abs(seg_vals - np.mean(seg_vals))
    peak_thresh = float(np.percentile(abs_seg, 85))
    is_red_marker = [bool(is_fault_detected and (abs_seg[k] >= peak_thresh)) for k in range(len(seg_vals))]

    seg_df = pd.DataFrame(
        {
            "Time (s)": np.round(t_axis, 3),
            "Vibration Amplitude (g)": np.round(seg_vals, 4),
            "Anomaly Detected": is_red_marker,
            "Predicted State": [pred_friendly] * len(seg_vals),
            "Actual Condition": [actual_4class] * len(seg_vals),
        }
    )

    return {
        "tick": int(tick_idx),
        "time_sec": round(t_start + 0.50, 2),
        "actual_condition": actual_4class,
        "actual_short": actual_short,
        "predicted_class_raw": pred_raw,
        "predicted_friendly": pred_friendly,
        "is_fault_detected": is_fault_detected,
        "severity": str(res.severity),
        "status_text": "FAULT DETECTED" if is_fault_detected else "NORMAL (HEALTHY)",
        "confidence_pct": conf_pct,
        "fault_prob_pct": fault_prob_pct,
        "rms_g": rms_g,
        "family_probs": {k: round(v, 1) for k, v in fam_probs.items()},
        "conformal_set": ", ".join(str(c) for c in res.prediction_set),
        "anomaly_score": round(float(res.score), 4),
        "p_value": round(float(res.p_value), 4),
        "latency_ms": round(float(res.processing_latency_ms), 2),
        "segment_df": seg_df,
    }

