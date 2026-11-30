# VectoGuard-PK

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch 2.15](https://img.shields.io/badge/PyTorch-2.15-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit%20%2B%20Altair-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Tests](https://img.shields.io/badge/pytest-28%2F28%20passing-2EA44F)](#verification--reproducibility)
[![OOD Safety](https://img.shields.io/badge/OOD%20Hallucinations-0%2F900-2EA44F)](#benchmark-results)

**Uncertainty-aware, OOD-safe fault intelligence engine for industrial rotating machinery and distributed cloud microservices.**

VectoGuard-PK (`v2.0.0`) unifies physics-guided vibration signal processing, Pakistani power-grid transient resilience, zero-leakage blind cloud root-cause localization, Mondrian conformal uncertainty quantification, and cryptographic model-loading controls inside a single real-time engine (`VectoGuardEngine`) paired with an interactive Streamlit + Altair dashboard.

---

## Core Capabilities

| Capability | Technical Implementation | Verified Outcome |
| :--- | :--- | :--- |
| **Cross-Machine Bearing Diagnostics (`Domain.SENSOR`)** | Two-tier routing: 71-D physics-invariant Tier-1 ensemble (`HGB + RF + ET`) with 10-window regime-binned online calibration, plus 48 kHz Hann-FFT Dual BiGRU+Attention Tier-2 specialist | `86.69% ± 0.54%` 5-seed accuracy (`95.87%` fault recall) across 5 datasets; `98.25%` clean / `99.13%` 10 dB AWGN on CWRU 10-class; `0% -> 100%` recovery on unseen Paderborn `K004` |
| **Pakistani Grid Transient Shield (`C-03`)** | Stateful 50/60 Hz DSP ring buffer + differentiable 3-level `db4` DWT (`7.15e-7` reconstruction error) + 4-action Wavelet-GRU gate separating load-shedding, inrush jolts, ATS switchovers, and 50/100 Hz hum from bearing spalls | `100.0%` action accuracy, `0.00%` transient false-alarm rate, `< 10 ms` *(validated on physics-parameterized synthetic grid overlays on real CWRU bearings)* |
| **Blind Cloud Root-Cause Analysis (`Domain.CLOUD`)** | Causal vectorized Page/CUSUM change-point pre-screener (`inject_time=None`, `19.4 ms`) -> 177-D Binary XGBoost -> 257-D 6-Class XGB+RF MaxScan with onset tie-breaking | **`78.49% AC@1`**, **`93.55% AC@3`**, `89.25%` fault accuracy across 93 held-out RCAEval RE1 outages in `752.7 ms` mean latency |
| **Physical Health, ISO & RUL Diagnostics** | Strict physical ISO 20816-3 velocity RMS (`10–1,000 Hz` Parseval), mechanical harmonic root-cause indicators (`1x/2x/3x–5x`), and cadence-invariant Log-Linear Theil-Sen RUL trend warnings | Active causal warnings on `6/6` unseen run-to-failure bearings (`+0.675` mean Spearman $\rho$ & `24.6%` MAE on XJTU-SY) |
| **Zero-Hallucination Safety & Security** | Entry integrity gates, Safeguard `S2` idle gate, signal/telemetry OOD gates, Dirichlet probability calibration, Mondrian Conformal sets, mandatory SHA-256 manifest (`38` files), `weights_only=True`, allowlisted unpickler, LRU/TTL bounded caches, SQLite `WAL` | **`0 / 900`** phantom hallucinations across 9 randomized adversarial OOD suites; **`28 / 28`** automated `pytest` tests passing |

---

## System Architecture

```text
  [Vibration Accelerometer: 20–97.7 kHz]               [32+ Microservice Cloud Telemetry]
                     |                                                  |
                     v                                                  v
  +--------------------------------------------------------------------------------------+
  |                          VectoGuardEngine (vectoguard/engine.py)                     |
  |  Backpressure Queue (5k)  |  Entry Integrity & S2 Idle Gates  |  OOD Safety Shield   |
  |  SHA-256 Model Verification  |  BoundedLRUTTLCache  |  EventEngine + SQLite WAL      |
  +--------------------------------------------------------------------------------------+
                     |                                                  |
                     v                                                  v
  +-----------------------------------------+        +-----------------------------------+
  |      SensorBrain (Domain.SENSOR)        |        |     CloudBrain (Domain.CLOUD)     |
  |  1. Optional 50/60 Hz Grid Gate (C-03)  |        |  1. Dead-Collector & Z-OOD Gates  |
  |  2. Tier-1 Universal (3-Class):         |        |  2. Blind Causal CUSUM (19.4 ms)  |
  |     71-D Physics + Online Cal (N=10)    |        |     (inject_time=None default)    |
  |     HGB(0.40)+RF(0.35)+ET(0.25)         |        |  3. 177-D Binary XGBoost          |
  |     Dirichlet Cal + Mondrian Conformal  |        |  4. 257-D 6-Class XGB+RF MaxScan  |
  |  3. Tier-2 CWRU Specialist (10-Class):  |        |     Onset Tie-Break + Top-3 RCA   |
  |     48 kHz Hann FFT Dual BiGRU+Attn     |        |     Mondrian Conformal Sets       |
  |  4. ISO 20816-3 mm/s + Theil-Sen RUL    |        +-----------------------------------+
  +-----------------------------------------+                           |
                     |                                                  |
                     +------------------------+-------------------------+
                                              v
  +--------------------------------------------------------------------------------------+
  |  DetectionResult  |  Atomic PLC Coils  |  SQLite WAL Audit Log  |  7-View Dashboard  |
  +--------------------------------------------------------------------------------------+
```

---

## Benchmark Results

All metrics below are reproduced verbatim from [`models/evaluation_report.json`](models/evaluation_report.json) and [`models/rul_benchmark.json`](models/rul_benchmark.json):

| Model / Track | Held-Out `n` | Primary Metrics | MCC | ROC / PR AUC | ECE | Latency (Mean / p95) |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| **Tier-1 Universal v3 (5-Seed)** | `2,150` windows | `86.69% ± 0.54%` Acc · `95.87%` Fault Recall | `0.7999` | `0.9617 / 0.9288` | `0.0246` | `47.0 / 51.5 ms` *(1ch)*<br>`54.3 / 58.7 ms` *(2ch)* |
| **Tier-2 Dual BiGRU 10-Class (Clean)** | `572` seqs | `98.25%` Acc · `98.29%` Macro-F1 | `0.9807` | `0.9996 / 0.9976` | `0.0252` | `33.8 / 36.3 ms` |
| **Tier-2 Dual BiGRU 10-Class (10 dB)** | `572` seqs | `99.13%` Acc · `99.15%` Macro-F1 | `0.9903` | `0.9996 / 0.9976` | `0.0257` | `33.8 / 36.3 ms` |
| **Pakistani Grid Gate (`C-03`)** | `480` windows | `100.00%` Action Acc · `0.00%` Transient FAR | `1.0000` | `1.0000 / 1.0000` | `0.0011` | `< 10 ms` |
| **Cloud Binary XGBoost (RE1 Rows)** | `22,331` rows | `95.58%` Acc · `95.58%` Macro-F1 | `0.9124` | `0.9899 / 0.9915` | `0.0189` | `< 5 ms` |
| **Cloud 6-Class Ensemble (RE1 Rows)** | `22,331` rows | `92.35%` Acc · `84.97%` Macro-F1 | `0.8885` | `0.9828 / 0.8703` | `0.0367` | `< 15 ms` |
| **Cloud MaxScan — BLIND (`inject_time=None`)** | `93` outages | **`78.49% AC@1`** · **`93.55% AC@3`** · `89.25%` Fault | `0.8661` | `0.9752 / 0.9215` | `0.1350` | `752.7 / 1,648.6 ms` |
| **Cloud MaxScan — ORACLE (`inject_time`)** | `93` outages | `82.80% AC@1` · `95.70% AC@3` · `89.25%` Fault | `0.8667` | `0.9773 / 0.9251` | `0.1074` | `777.6 / 1,670.6 ms` |

### Key Generalization & Safety Findings
- **Cross-Machine Online Calibration:** Uncalibrated offline Universal v3 achieves `99.57%` on CWRU, `100.00%` on NASA IMS, `91.06%` on MFPT, `83.10%` on XJTU-SY, and `61.25%` on unseen Paderborn bearings (`11.45%` pooled offline FPR). Enabling default 10-window regime-binned online calibration recovers unseen healthy bearing `K004` from `0.0%` to **`100.0%` (`25/25`)** and maintains `5/5` accuracy across `900 ↔ 1,500 RPM` speed switches.
- **Adversarial OOD Safety:** **`0 / 900`** hallucinations (`0.00%`) across 9 randomized 100-trial suites (Sensor Tier-1/Tier-2 pure AWGN, 50 Hz sine hum, constant DC; Cloud high-variance AWGN, all-`NaN`, all-zero collectors).
- **Run-to-Failure RUL Trend:** Emits causal TTC warnings on `6/6` unseen bearings (`XJTU-SY` mean Spearman $\rho = +0.675$, MAE `24.6%` life; overall 6-bearing mean MAE `37.01%`, where flat-plateau NASA IMS `IMS_2nd_Bearing1_OR` MAE `84.89%` confirms it operates as an early trend-warning indicator rather than a parametric survival model).
- **Primary Error Modes:** Tier-2 clean errors (`9/10`) occur strictly between `Ball_007` and `Ball_021` (rolling-element spin precession); Cloud 6-class overlap occurs primarily between `Network_Loss` and `Latency_Surge` (`739` rows, due to TCP retransmission delays without socket-retransmit counters).

---

## Quick Start

### 1. Clone & Install Dependencies
```bash
git clone https://github.com/Muneeb-Tahir/Real-Time-Dual-Domain-Anomaly-Detection.git
cd Real-Time-Dual-Domain-Anomaly-Detection

python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux / macOS:
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Download Pre-Trained Checkpoints & Sample Waveforms
To keep Git history lightweight, binary checkpoints (`models/*.pkl`, `models/*.pt`, `models/*.zip`) and the 10 raw 48 kHz CWRU sample waveforms (`CWRU_dataset/raw/*.mat`) are distributed via **GitHub Releases**:

1. Download **`VectoGuard_PK_v2_Release_Assets.zip`** (`~120 MB`) from the [`v2.0.0` Release page](https://github.com/Muneeb-Tahir/Real-Time-Dual-Domain-Anomaly-Detection/releases).
2. Extract it directly into the repository root so `models/` and `CWRU_dataset/raw/` sit alongside `vectoguard/`.
3. All model checkpoints are automatically SHA-256 verified against [`models/checksums.json`](models/checksums.json) on load.

### 3. Verify Installation (`pytest`)
```bash
python -m pytest -v
```
Runs all **28 automated tests** covering OOD hallucination resistance, conformal invariants, `db4` DWT reconstruction (`< 1e-6`), ISO 20816-3 Parseval accuracy, `48 kHz` CWRU physical alignment, SHA-256 tamper rejection, allowlisted unpickling, Pydantic v2 validation, and LRU/TTL cache bounds.

### 4. Launch the Interactive Dashboard
```bash
python run_demo.py
# Or directly:
python -m streamlit run dashboard/app.py --server.port 8501
```
Open **http://localhost:8501** in your browser. The default **`Simplified Overview`** view provides live KPI cards hydrated directly from `models/evaluation_report.json` alongside three focused tabs (`Live Simulation` with 3 synchronized real-time Altair charts, `Dataset & Labels`, and `Evaluation & Confusion Matrix`), plus 6 deeper views (`Classroom live demo`, `Sensor diagnostics`, `Live stream simulator`, `Cloud RCA`, `Unseen benchmarks`, and `System telemetry`).

### 5. Run Headless Edge Drop-Folder Daemon (Optional)
```bash
python -m vectoguard.edge_daemon --models-dir models --inbox data/edge_inbox --source-id Motor_01
```

---

## Repository Structure

```text
.
├── README.md                                  # Project documentation, benchmarks & quick start
├── pyproject.toml                             # Package metadata & pytest configuration
├── requirements.txt                           # Pinned Python 3.12 dependencies
├── run_demo.py                                # Cross-platform Streamlit dashboard launcher
├── run_classroom_demo.bat                     # Portable Windows launcher
├── .streamlit/config.toml                     # Dark-slate dashboard theme & chart palette
│
├── vectoguard/                                # Core ML, DSP, Conformal, Security & Persistence Package
│   ├── engine.py                              # VectoGuardEngine, DomainRouter, SensorBrain, CloudBrain, EventEngine
│   ├── sensor_pipeline.py                     # 71-D physics stem, Nyquist SK, order/cepstrum, HealthyBaselineScaler, Dual BiGRU
│   ├── rl_denoiser.py                         # DifferentiableDb4DWT1D, StatefulGridDSPRingBuffer, GridAwareWaveletGRUGate
│   ├── cloud_features.py                      # RCAEval RE1 loader, 177-D/257-D features, vectorized blind CUSUM pre-screener
│   ├── cloud_eval.py                          # Case-level AC@K, detection delay & RCA ranking utilities
│   ├── conformal.py                           # Mondrian SplitConformalClassifier (LAC/APS), Dirichlet calibrator, drift guard
│   ├── security.py                            # SHA-256 manifest verifier, weights_only=True loader, RestrictedCheckpointUnpickler, LRU/TTL
│   ├── schemas.py                             # Pydantic v2 input schemas (SensorPacketSchema, CloudPacketSchema)
│   ├── persistence.py                         # SQLite WAL + os.fsync atomic JSON baselines, PLC registers, AlertDispatcher
│   ├── kinematics.py                          # Bearing catalog, tacholess VFD speed tracker & RPM-bin quantization
│   ├── iso_diagnostics.py                     # Physical ISO 20816-3 velocity RMS (10–1,000 Hz) & mechanical harmonic diagnostics
│   ├── rul_tracker.py                         # Cadence-invariant Safeguard-4 dual-gated Log-Linear Theil-Sen RUL tracker
│   ├── grid_disturbance_sim.py                # Parameterized Pakistani power-grid disturbance generator
│   ├── simulation.py                          # Bearing lifecycle & cloud outage stream simulators
│   ├── presentation_catalog.py                # Audited label catalog, live report loader & held-out live stepper
│   ├── demo_streamer.py                       # Preset dual-domain scenarios & live SHA-256 manifest inspector
│   ├── edge_daemon.py                         # Headless drop-folder ingestion daemon (.npy/.csv/.mat)
│   └── reproducibility.py                     # Global deterministic seeding (random, NumPy, PyTorch)
│
├── dashboard/
│   └── app.py                                 # 7-view Streamlit + Altair application
│
├── scripts/                                   # Reproducible Training, Migration & Audit Scripts
│   ├── train_universal_v3.py                  # 5-dataset Tier-1 training (5 seeds, Dirichlet cal, bootstrap CIs)
│   ├── retrain_dual_gru_hann.py               # Tier-2 48 kHz Hann-FFT Dual BiGRU retraining
│   ├── evaluate_cloud_maxscan_blind_vs_oracle.py  # Validation sweep + 93-case Blind vs. Oracle RCA benchmark
│   ├── benchmark_rul_ground_truth.py          # Causal 6-bearing XJTU-SY & NASA IMS RUL benchmark
│   ├── migrate_checkpoints_safe_v2.py         # Pure weights_only=True migration & SHA-256 manifest generator
│   └── generate_full_audit_evidence.py        # Multi-model metrics, 900-trial OOD audit & latency benchmarks
│
├── tests/                                     # Automated Pytest Suite (28 tests)
│   ├── test_safety_and_hallucinations.py      # Adversarial OOD probes (sensor & cloud), gearbox & CWRU checks
│   ├── test_conformal_and_math.py             # Conformal invariants, DWT < 1e-6, ISO Parseval, normal-only scaler, grid DSP
│   ├── test_security_and_schemas.py           # SHA-256 tamper rejection, unpickler RCE blocking, Pydantic v2, LRU/TTL
│   └── test_cwru_sampling_rate.py             # 48 kHz raw waveform duration & BPFO/BPFI envelope verification
│
├── models/                                    # SHA-256 manifest, model configs & evaluation reports (weights via Releases)
├── notebooks/                                 # Research & exploratory notebooks (01_EDA through 11_MultiDataset)
└── experiments/                               # Cross-domain experiment harness
```

---

## Verification & Reproducibility

With the full training datasets and release assets present locally, every benchmark artifact can be regenerated from scratch:

```bash
# Retrain Tier-1 Universal v3 (5 seeds + Dirichlet calibration + K004 online check)
python -u scripts/train_universal_v3.py

# Retrain Tier-2 CWRU 10-Class Dual BiGRU (48 kHz Hann FFT + multi-SNR AWGN)
python -u scripts/retrain_dual_gru_hann.py

# Refresh weights_only=True checkpoints & models/checksums.json
python -u scripts/migrate_checkpoints_safe_v2.py

# Re-run Cloud MaxScan, RUL, OOD (900 trials) & latency benchmarks -> models/evaluation_report.json
python -u scripts/evaluate_cloud_maxscan_blind_vs_oracle.py
python -u scripts/benchmark_rul_ground_truth.py
python -u scripts/generate_full_audit_evidence.py
```

---

## Engineering Scope & Roadmap

VectoGuard-PK is currently a **staging-ready, hardened pre-pilot release**. Planned engineering milestones prior to unattended commercial production include:

1. **Field Grid Data Capture (`C-03`):** Validate and fine-tune `grid_wavelet_gru_gate.pt` on real field-captured WAPDA/LESCO motor feeder drops and diesel ATS switchovers (replacing current physics-parameterized synthetic overlays).
2. **ARM Edge Acceleration & Zero-Pickle Serialization:** Export the Tier-1 tree ensemble (`HGB + RF + ET`) to ONNX Runtime / Treelite to bring dual-channel p95 latency (`58.7 ms` on CPU) cleanly under `< 25 ms` on embedded ARM hardware and remove `.pkl` serialization from the runtime completely.
3. **Production Serving & CI/CD:** Wrap `VectoGuardEngine` in a FastAPI / MQTT microservice with Docker packaging, Prometheus/OpenTelemetry metrics, and automated GitHub Actions CI, alongside modularizing large source files and adding standalone CLI training scripts for the Grid Gate and Cloud models.
4. **Commercial-Clean Retraining & Two-Stage RUL:** Replace non-commercial academic datasets (Paderborn `CC BY-NC 4.0`, XJTU-SY) with proprietary pilot telemetry before commercial distribution, and upgrade `RULDegradationTracker` with change-point wear-onset detection for flat-plateau run-to-failure bearings.

---

## Datasets, Citations & Licensing

VectoGuard-PK was developed and benchmarked using public academic datasets. **Note on commercial deployment:** Several upstream datasets restrict commercial redistribution; review upstream terms and retrain on proprietary telemetry prior to commercial weight distribution.

| Dataset | Domain & Rate | Split Protocol | Upstream License / Terms |
| :--- | :--- | :--- | :--- |
| **CWRU Bearing Data Center** | Vibration (`48,000 Hz`, 10 classes) | Chronological contiguous blocks (`2,048`-sample guard band) | Public academic research benchmark (attribution required) |
| **Paderborn University (KAT)** | Vibration + Current (`64,000 Hz`, 32 bearings) | Unseen physical bearings held out (`K004`, `KA07/16`, `KI07/16`) | **CC BY-NC 4.0** (Non-Commercial) |
| **MFPT Society** | Vibration (`48,828` & `97,656 Hz`) | Unseen load regimes held out (`0–300 lbs`) | Public open research release (attribution required) |
| **XJTU-SY Bearing Dataset** | Dual-axis RTF (`25,600 Hz`, 15 bearings) | Unseen run-to-failure bearings held out (`B1_3`, `B2_4`, `B3_4`) | **Academic Research Only** (Wang et al., IEEE Trans. Rel. 2020) |
| **NASA Ames IMS** | Multi-ch RTF (`20,000 Hz`) | Chronological holdout + unseen full-life RUL trajectories | NASA Open Data / Public Domain (Qiu et al., JSV 2006) |
| **RCAEval (RE1)** | Cloud microservices (`375` cases, `92,781` rows) | Strict case-grouped split (`224` train / `57` val / `94` test) | **MIT License** (Pham et al., WWW 2025) |
