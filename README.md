# VectoGuard-PK — Technical Architecture & Audit Context Reference

> **Purpose of This Document:** Complete, code-grounded engineering reference for **VectoGuard-PK** (v2.0.0). Every file path, class/function symbol, tensor shape, feature dimension, hyperparameter, dataset count, and metric below was verified directly against the repository source code, saved checkpoints, and `models/evaluation_report.json` (`generated_at_utc: 2026-11-20T21:43:26Z`). Genuine gaps are explicitly tagged `[Missing / Not Found in Codebase]`.

---

## 1. Project Overview & Problem Statement

### Problem Statement & Real-World Use Case
**VectoGuard-PK** is a dual-domain anomaly detection, fault classification, and root-cause localization engine targeting two distinct operational environments within industrial plants and enterprise infrastructure:

1. **Industrial Rotating Machinery Predictive Maintenance (`Domain.SENSOR`):**
   - Classifies rolling-element bearing faults from high-frequency vibration (and optional Park's vector motor-current) waveforms across heterogeneous machines, speeds, sampling rates (`20 kHz`–`97.7 kHz`), and factory noise levels.
   - Addresses Pakistani industrial grid instability (**WAPDA / LESCO / K-Electric**): separates power-grid load-shedding coast-downs, contactor power-return inrush jolts, ATS switchovers, and `50/100 Hz` brownout electromagnetic hum from genuine mechanical bearing spalls (`C-03`).
   - Computes **ISO 20816-3** velocity RMS (`mm/s`, `10–1,000 Hz`), upstream mechanical root causes (unbalance, misalignment, looseness), **Mondrian Conformal** uncertainty prediction sets, and causal **Log-Linear Theil-Sen RUL Trend** warnings.
2. **Cloud Microservice Outage Detection & Root-Cause Localization (`Domain.CLOUD`):**
   - Scans multi-service telemetry frames (up to 32+ microservices) without requiring future fault-injection timestamps (`inject_time=None` blind causal CUSUM mode) to rank the root-cause service (`AC@1`, `AC@3`) and classify the fault category (`CPU_Spike`, `Disk_Stress`, `Latency_Surge`, `Memory_Leak`, `Network_Loss`, `Normal`).

### Target Users & Intended Outputs
- **Target Users:** Plant reliability/vibration engineers, PLC/SCADA automation operators, cloud SREs, and academic/technical evaluators.
- **Primary Output Contract (`DetectionResult` in `vectoguard/engine.py`):** Structured per-packet diagnosis containing `score`, null-hypothesis conformal `p_value`, `is_anomaly`, `severity` (`NORMAL`, `WARNING`, `ANOMALY`, `CRITICAL`, `CALIBRATING`, `MACHINE_IDLE`, `PROVISIONAL_GRID_TRANSIENT`, `SENSOR_FAULT_INVALID_DATA`, `OOD_ABSTAIN_INSPECT`, `OOD_UNSUPPORTED_MACHINE_OR_SIGNAL`, `COLLECTOR_FAULT_INVALID_DATA`, `OOD_TELEMETRY_ANOMALY`), `predicted_class`, `prediction_set`, `processing_latency_ms`, and domain-specific diagnostic `features` (ISO zone, health index, RUL trend, MaxScan ranked services).
- **Business Cost Asymmetry:** False Negatives on bearing spalls (catastrophic seizure) are weighted $\ge 10\times$ higher than False Positives, while chronic False Positives during grid transients cause alarm fatigue. Target industrial KPI: $\ge 95\%$ Fault Recall at $\le 2\%$ FPR; Edge SLA $< 50\text{ ms/window}$; Cloud SLA $< 1,500\text{ ms/case}$.

### Current Maturity Stage
- **Stage:** **Staging-Ready Hardened Prototype / Pre-Pilot Release (`CONDITIONAL SHIP — STAGING READY`)** per `FORENSIC_TECHNICAL_AUDIT_REPORT_V2.md`.
- **Verified Hardening:** Cryptographic SHA-256 checkpoint verification (`models/checksums.json`, 38 entries), PyTorch `weights_only=True` tensor loading, restricted allowlist unpickler, Pydantic v2 input schemas, bounded LRU/TTL caches, SQLite `WAL` atomic persistence, `0/900` OOD phantom hallucinations, and `28/28` automated `pytest` tests passing.
- **Blocking Unattended Commercial Production:** (1) Real on-site Pakistani WAPDA/LESCO feeder recordings are `[Missing / Not Found in Codebase]` (current `C-03` grid gate is evaluated on synthetic grid disturbances overlaid onto real CWRU waveforms); (2) non-commercial/academic dataset licenses (`Paderborn CC BY-NC 4.0`, `XJTU-SY` academic terms) documented in `NOTICE.md`; (3) no REST/gRPC/MQTT network serving daemon or CI/CD pipeline (`[Missing / Not Found in Codebase]`).

---

## 2. System Architecture & End-to-End Data Flow

### End-to-End Data Flow Diagram

```text
========================================================================================
                           RAW TELEMETRY / DATA INGESTION
========================================================================================
  [Vibration Accelerometer / .mat / .csv / .npy]     [32-Service Cloud Telemetry Frame]
        |  (EdgeIngestionDaemon / Simulator / UI)                 |  (RCAEval RE1 / Live)
        v                                                         v
  DataPacket(domain=SENSOR)                              DataPacket(domain=CLOUD)
  [Optional: SensorPacketSchema (Pydantic v2)]           [Optional: CloudPacketSchema]
        |                                                         |
        +--------------------------> VectoGuardEngine <-----------+
                                     (vectoguard/engine.py)
                                     - BackpressureController (max_queue=5000)
                                     - DomainRouter -> SensorBrain / CloudBrain
                                     - EventEngine (OPENED / ESCALATED / RESOLVED)
                                     - AlertDispatcher + IndustrialPersistenceManager
                                       (SQLite WAL + atomic JSON + PLC interlock coils)
                                               |
            +----------------------------------+----------------------------------+
            |                                                                     |
            v                                                                     v
==================================================   ================================================
        SensorBrain (vectoguard/engine.py)                 CloudBrain (vectoguard/engine.py)
==================================================   ================================================
1. Entry Integrity Gate:                             [Path A: Single-Row Stream -> process()]
   - size < 256 or non-finite -> SENSOR_FAULT        1. Collector Gate: <50% finite or all-zero
2. Safeguard S2 Idle Gate:                              -> COLLECTOR_FAULT_INVALID_DATA
   - AC RMS < min_running_rms -> MACHINE_IDLE        2. apply_scaler(177 feats) + OOD Gate:
3. Physics Signal OOD Gate (detect_sensor_signal_ood):  med|z|>4.0 or frac>|5|>0.45 -> OOD_TELEMETRY
   - Pure AWGN / Pure 30,50,4000Hz tones / Tier-2    3. Binary XGB (177-D) -> Conformal p-value
     speed mismatch -> OOD_ABSTAIN_INSPECT /         4. Causal History Buffer (LRU/TTL, <=150 rows)
     OOD_UNSUPPORTED_MACHINE_OR_SIGNAL                  -> add_network_latency_features (+80 EWM)
4. Optional Pakistani Grid Gate (50/60 Hz):          5. 6-Class Ensemble (257-D: 0.30 XGB + 0.70 RF)
   - StatefulGridDSPRingBuffer (lfilter zi)             + Mondrian Conformal Prediction Set
   - 12-D Grid Physics State -> GridAwareWaveletGRUGate
   - Actions: PASS | HOLD_TRANSIENT | NOTCH+DWT | EVAL [Path B: Multi-Service -> process_maxscan()]
5. Two-Tier Inference Routing:                       1. Default BLIND mode (inject_time=None):
   +---------------------------------------------+      prescreen_candidates_vectorized()
   | Tier 1: Universal 3-Class (Default/Cross)   |      Causal Page/CUSUM change-point (k=1.6, h=4.0)
   |  - Independent ch1/ch2 stage kinematics     |      -> shortlist candidates (~19 ms)
   |  - Optional GMF harmonic notch (gearbox)    |   2. Optional CLOUD_UPS_BLINK coincidence gate
   |  - 71-D Physics Stem (Nyquist SK + Order    |   3. build_case_frame + engineer_features (177-D)
   |    Envelope + Cepstrum + 24-bin Order Bank) |      -> Binary XGB per shortlisted service
   |  - Regime-binned (src, rpm_bin, ch) Online  |   4. Onset Tie-Breaking (val-tuned th=0.40,
   |    Calibration (N_cal=10, S1 Kurt>8 guard)  |      tm=0.04) -> Ranked Root-Cause Services
   |  - HGB(0.40)+RF(0.35)+ET(0.25) Fast Cython  |   5. Top-2 Tie-Band 6-Class Ensemble Pooling
   |  - Causal EMA -> Dirichlet Prob Calibrator  |      -> Predicted Fault + Mondrian Conformal Set
   |  - Cost-Sensitive Fault Threshold (tau=0.80)|
   |  - Null-H0 Mondrian Conformal + Drift Guard |
   |  - Strict Physical ISO 20816-3 mm/s         |
   |  - Cadence-Invariant Theil-Sen RUL Tracker  |
   +---------------------------------------------+
   | Tier 2: CWRU 10-Class Dual GRU (Specialist) |
   |  - 48 kHz Hann FFT + AC-detrended 9 feats   |
   |  - Rolling window buffer (SEQ_LEN=10, 21-D) |
   |  - Dual DE+FE BiGRU+Attention (entropy fuse)|
   |  - Split Conformal Anomaly + Mondrian Sets  |
   +---------------------------------------------+
            |                                                                     |
            +-------------------------------+-------------------------------------+
                                            v
========================================================================================
                 STREAMLIT DASHBOARD & LIVE SIMULATORS (dashboard/app.py)
========================================================================================
- In-process `@st.cache_resource` singleton `VectoGuardEngine` (no HTTP/IPC boundary)
- `Simplified Overview` (Default: 3 tabs -> Live Simulation [3 Altair charts], Labels, CM)
- 6 Engineering Views: Classroom Live Demo, Sensor Diagnostics, Live Stream Simulator,
  Cloud RCA, Unseen Benchmarks (live `models/evaluation_report.json`), System Telemetry
```

### Subsystem Breakdown & Communication Mechanisms
- **In-Process Synchronous Coupling:** `dashboard/app.py`, `vectoguard/edge_daemon.py`, and scripts instantiate `VectoGuardEngine` directly in Python memory. There is no REST API, gRPC server, or message broker (`[Missing / Not Found in Codebase]`).
- **State & Memory Bounds:** Per-source buffers (`window_buffer`, `window_buffer_fe`, `grid_ring_buffers`, `univ_ema_state`, `online_baseline_stats`, `stage_registry`, `_last_plc_state`, `case_history_buffers`, and `RULDegradationTracker._history`) use thread-safe `BoundedLRUTTLCache(max_size=500, ttl_seconds=86400.0)` in `vectoguard/security.py`.
- **Persistence & Alerting (`vectoguard/persistence.py`):**
  - SQLite database (`data/vectoguard_industrial.db`) in `WAL` journal mode storing `machine_baselines` and `alarm_audit_log`.
  - Atomic JSON mirrors (`os.fsync` + `os.replace`) at `models/calibrated_machines.json` and `data/plc_registers.json` (quantized to 5% Health Index bands or severity/ISO transitions to prevent per-tick `fsync` thrashing).
  - `AlertDispatcher` fires on `EventEngine` transitions (`OPENED`, `ESCALATED_TO_CRITICAL`, `RESOLVED`) with 60s per-asset cooldown and optional HTTP webhook.
- **Observability:** `VectoGuardEngine.get_status()` exposes queue stats, event counts, `error_counters` (incremented on every handled runtime exception), and `cache_stats` (size/evictions/expirations).

---

## 3. Repository Map

```text
Vecto_Guard/
├── README.md                                  # This complete technical reference & audit context
├── NOTICE.md                                  # Third-party dataset licenses, citations & commercial-use warnings
├── FORENSIC_TECHNICAL_AUDIT_REPORT_V2.md      # Post-remediation V1-vs-V2 forensic audit report & scorecards
├── REMEDIATION_PROGRESS.md                    # 7-phase remediation log with exact files, commands & metrics
├── pyproject.toml                             # Project metadata, dependency bounds & pytest config
├── requirements.txt                           # Pinned UTF-8 package freeze from active vectoguard env
├── run_demo.py                                # Cross-platform Python launcher for Streamlit dashboard
├── run_classroom_demo.bat                     # Portable Windows batch launcher (CONDA_PREFIX/PATH discovery)
├── .streamlit/config.toml                     # Dark slate theme, Inter/JetBrains Mono fonts, chart palette
│
├── vectoguard/                                # Core ML, DSP, Conformal, Security & Persistence Package
│   ├── __init__.py                            # Package exports
│   ├── engine.py                              # VectoGuardEngine, DomainRouter, SensorBrain, CloudBrain, EventEngine (2,810 LOC)
│   ├── sensor_pipeline.py                     # 71-D physics stem, Nyquist SK, order/cepstrum, CWRU/MFPT loaders, HealthyBaselineScaler, GRUAttentionClassifier (2,298 LOC)
│   ├── rl_denoiser.py                         # DifferentiableDb4DWT1D, StatefulGridDSPRingBuffer (50/60 Hz), WaveletGRUDenoisingGate, GridAwareWaveletGRUGate, PPO envs (1,528 LOC)
│   ├── presentation_catalog.py                # Audited label tables, live evaluation_report.json loader, held-out live simulation stepper
│   ├── demo_streamer.py                       # 6 classroom scenarios, SHA-256 manifest inspector, 4-stage dual-domain pipeline trace
│   ├── cloud_features.py                      # RCAEval RE1 loader, 177-D feature engineering, +80 EWM features, vectorized blind CUSUM pre-screener (601 LOC)
│   ├── conformal.py                           # SplitConformalClassifier (LAC/APS, Mondrian, top-1 invariant), ConformalAnomalyDetector, MulticlassProbCalibrator, drift-adjusted alpha (539 LOC)
│   ├── grid_disturbance_sim.py                # Synthetic Pakistani grid disturbances (load-shedding, inrush, ATS brownout, cloud UPS blink) (448 LOC)
│   ├── persistence.py                         # SQLite WAL + fsync atomic JSON baselines, PLC coil registers, AlertDispatcher (437 LOC)
│   ├── security.py                            # SHA-256 manifest verifier, weights_only=True loader, RestrictedCheckpointUnpickler, BoundedLRUTTLCache (340 LOC)
│   ├── simulation.py                          # Deterministic SensorStreamSimulator (Phases A–D power-preserving blend) & CloudStreamSimulator (330 LOC)
│   ├── kinematics.py                          # BEARING_CATALOG, tacholess VFD shaft-speed tracker, Rayleigh guard, RPM-bin quantization, intra-window slew estimator (310 LOC)
│   ├── cloud_eval.py                          # Case-level AC@K, detection delay, and RCA ranking evaluation utilities
│   ├── iso_diagnostics.py                     # Strict physical ISO 20816-3 velocity RMS (10–1,000 Hz Parseval) + 1x/2x/3x-5x mechanical root cause (245 LOC)
│   ├── edge_daemon.py                         # Headless drop-folder ingestion daemon (.npy/.csv/.mat -> inbox/processed/failed) (205 LOC)
│   ├── rul_tracker.py                         # Cadence-invariant Safeguard-4 dual-gated Log-Linear Theil-Sen RUL trend tracker (180 LOC)
│   ├── schemas.py                             # Pydantic v2 runtime validators (SensorPacketSchema, CloudPacketSchema) (152 LOC)
│   ├── reproducibility.py                     # Global deterministic seed_everything() (random, numpy, torch, cudnn) (32 LOC)
│   └── engine.py.maxscan_bak                  # Legacy backup file [Technical Debt — safe to remove]
│
├── dashboard/
│   └── app.py                                 # Multi-view Streamlit + Altair UI (3,190 LOC; default Simplified Overview + 6 deep-dive views)
│
├── scripts/                                   # Standalone Production Training, Migration & Audit Scripts
│   ├── train_universal_v3.py                  # 5-dataset v3 extraction (48 kHz CWRU), 5-seed training, Dirichlet cal, bootstrap CIs, K004 online cal
│   ├── retrain_dual_gru_hann.py               # Retrains Tier-2 10-class Dual BiGRU+Attention with Hann FFT at 48 kHz + SNR augmentation
│   ├── evaluate_cloud_maxscan_blind_vs_oracle.py # Val sweep (th, tm) + 93-case Blind vs Oracle Cloud MaxScan benchmark
│   ├── benchmark_rul_ground_truth.py          # Causal run-to-failure RUL benchmark across 6 unseen XJTU-SY & NASA IMS bearings
│   ├── migrate_checkpoints_safe_v2.py         # Migrates .pt files to pure weights_only=True state_dicts + generates models/checksums.json
│   └── generate_full_audit_evidence.py        # Computes 5-model multi-view CMs, MCC/ROC/PR/ECE/Brier, 900-trial OOD audit & latencies
│
├── tests/                                     # Automated Pytest Regression Suite (28 tests)
│   ├── conftest.py                            # Session-scoped VectoGuardEngine fixture
│   ├── test_safety_and_hallucinations.py      # 17 sensor + 4 cloud adversarial probes, low-res outer fault, 3:1 gearbox, real CWRU IR_014
│   ├── test_conformal_and_math.py             # Conformal invariants, DWT reconstruction <1e-6, ISO Parseval, Normal-only scaler, VFD/50-60Hz grid
│   ├── test_security_and_schemas.py           # SHA-256 tamper rejection, RCE unpickler block, weights_only=True, Pydantic v2, LRU/TTL, static hygiene
│   └── test_cwru_sampling_rate.py             # Raw .mat 48 kHz duration & BPFO/BPFI envelope peak verification
│
├── models/                                    # Saved Checkpoints, SHA-256 Manifest & Evaluation Reports
│   ├── checksums.json                         # Mandatory SHA-256 manifest covering 38 model/config artifacts
│   ├── evaluation_report.json                 # Single source of truth for all 5 models, 900 OOD trials, RUL & latencies
│   ├── rul_benchmark.json                     # 6-trajectory XJTU-SY & NASA IMS RUL metrics
│   ├── sensor_universal_multidataset.pkl      # Tier-1 Universal v3 bundle (40.9 MB, SHA-256 verified)
│   ├── sensor_gru_improved_dual.{pt,config.json,meta.pkl} # Tier-2 10-class Dual GRU (weights_only=True + config + scalers/conformal)
│   ├── grid_wavelet_gru_gate.{pt,config.json} # Pakistani Grid 4-action Wavelet-GRU Gate (weights_only=True)
│   ├── wavelet_gru_gate.{pt,config.json}      # Legacy single-channel Wavelet-GRU Gate (weights_only=True)
│   ├── sensor_conformal_{model.pt,config.pkl} # Legacy Phase 7 GRU weights (weights_only=True) + conformal config
│   ├── rl_denoiser_ppo.zip, rl_grid_ppo.zip   # SB3 PPO checkpoints (SHA-256 verified)
│   └── cloud/                                 # Cloud checkpoints (XGB binary/MC, RF MC, improved ensemble, scalers, MaxScan JSON/CSVs)
│
├── notebooks/                                 # 13 sequential exploratory/training notebooks (01_EDA through 11_MultiDataset)
├── experiments/run_unseen_data_experiments.py # Legacy unseen cross-domain experiment harness
├── CWRU_dataset/raw/                          # 10 raw CWRU 48 kHz MATLAB .mat recordings (381k–489k samples each)
└── data/                                      # Sensor (paderborn, mfpt, xjtu_sy, ims), Cloud (rcaeval, smd, nab), SQLite DB & PLC JSON
```

*(Root also contains historical planning/audit markdown reports — `MASTER_SPECIFICATION.md`, `RESEARCH_REPORT.md`, `UNSEEN_DATA_IMPROVEMENT_ROADMAP.md`, `VectoGuard_Project_Report.md`, `NB7_*.md`, `nb7_experiment.py`, `phase_a_extract.py`, and `backups/` — retained for lineage.)*

---

## 4. Datasets, Labels & Feature Engineering

### 4.1 Datasets Inventory & Loaders

| Dataset | Domain | Format & Location | Sampling Rate (`fs`) | Loader Function | License / Restriction (`NOTICE.md`) |
| :--- | :--- | :--- | :---: | :--- | :--- |
| **CWRU Bearing** | Sensor (Real) | 10 MATLAB `.mat` files (`CWRU_dataset/raw/*.mat`) | **`48,000 Hz`** *(all 10 files verified: 381k–489k samples, ~8–10.2s)* | `load_cwru_multichannel()` (`vectoguard/sensor_pipeline.py`) | Academic benchmark (attribution; no commercial license) |
| **Paderborn (KAT)** | Sensor (Real) | MATLAB `.mat` vibration + motor current (`data/sensor/paderborn/`, `Paderborn_University_Bearing_Datasets/`) | `64,000 Hz` | `scripts/train_universal_v3.py`, `dashboard/app.py` | **CC BY-NC 4.0 (Non-Commercial)** |
| **MFPT Society** | Sensor (Real) | 20 nested MATLAB `.mat` files (`data/sensor/mfpt/MFPT Fault Data Sets/`) | `48,828 Hz` & `97,656 Hz` | Recursive `.mat` parser in `vectoguard/sensor_pipeline.py` (`load_mfpt_mat_file`) | Academic/public research (no formal OSI license) |
| **XJTU-SY** | Sensor (Real, RTF) | Run-to-failure 2-axis `.csv` snapshots (`data/sensor/xjtu_sy/Data/`) | `25,600 Hz` | `scripts/train_universal_v3.py`, `scripts/benchmark_rul_ground_truth.py` | **Academic Research Only** |
| **NASA IMS** | Sensor (Real, RTF) | Multi-channel ASCII snapshots (`data/sensor/ims/archive/{1st,2nd,3rd}_test/`) | `20,000 Hz` | `scripts/train_universal_v3.py`, `scripts/benchmark_rul_ground_truth.py` | NASA Open Data / Public Domain (attribution) |
| **Pakistani Grid Overlay (`C-03`)** | Sensor (Synthetic on Real CWRU) | Generated on-the-fly (`vectoguard/grid_disturbance_sim.py`) | `48,000 Hz` (`50/60 Hz` grid param) | `generate_sequential_grid_episode()` | Internal synthetic; **real WAPDA/LESCO field data `[Missing / Not Found in Codebase]`** |
| **RCAEval RE1** | Cloud (Real Microservices) | 375 outage cases (`data/cloud/rcaeval/`) + pre-extracted `data/cloud/processed/re1_features.parquet` | 1-second telemetry bins (`5s` resampled bins in `build_case_frame`) | `build_case_frame()` (`vectoguard/cloud_features.py`) | MIT License |
| **SMD & NAB** | Cloud (Exploratory) | `data/cloud/smd/`, `data/cloud/nab/` | — | Used in early notebooks (`07_*`); not active in production `CloudBrain` | Public research benchmarks |

### 4.2 Exact Audited Label Structure & Class Imbalance

#### A. Tier-1 Universal 5-Dataset Bearing Cache (`multidataset_physics_v3_cache.npz` — 3 Classes, `n = 7,822`)
*(Ball/Roller defects are explicitly excluded from Tier-1 Universal because Paderborn, MFPT, and XJTU-SY lack ball-fault labels; Ball defects are served by Tier-2.)*

| Class | Train | Val | Cal | Held-Out Test | Total | Share |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Inner_Race`** | 1,053 | 299 | 332 | 650 | **2,334** | 29.8% |
| **`Normal`** | 886 | 251 | 267 | 667 | **2,071** | 26.5% |
| **`Outer_Race`** | 1,896 | 324 | 364 | 833 | **3,417** | 43.7% |
| **Total** | **3,835** | **874** | **963** | **2,150** | **7,822** | 100.0% |

*Per-dataset totals (and test window counts):* **MFPT** `3,687` (`996` test = `46.3%` of test set), **CWRU** `1,571` (`230` test), **Paderborn** `1,280` (`400` test), **XJTU-SY** `716` (`284` test), **NASA IMS** `568` (`240` test). **Imbalance flags:** `Outer_Race` is `1.65x` `Normal`; MFPT dominates nearly half the pooled corpus, so pooled accuracy can mask harder unseen Paderborn performance (`61.25%` uncalibrated vs `91.06%` MFPT).

#### B. Tier-2 CWRU 10-Class 48 kHz Sequences (`n = 4,166` sequences)
- **Classes (10):** `Ball_007`, `Ball_014`, `Ball_021`, `IR_007`, `IR_014`, `IR_021`, `Normal`, `OR_007`, `OR_014`, `OR_021`.
- **Counts:** 9 classes have `424–429` total sequences (`273–276` train, `35` val, `58–59` cal, `58–59` test). Only `IR_014` is ~24% shorter (`324` total: `213` train, `25` val, `43` cal, `43` test; `381,890` raw samples vs `483,903–489,125` for others). Totals: `2,682` train, `340` val, `572` cal, `572` test.

#### C. Pakistani Power-Grid 4-Action Gate (`C-03`, Held-Out Evaluation `n = 480` windows)
- **Classes (4):** `NORMAL_PASS` (`156` test), `HOLD_GRID_TRANSIENT` (`108` test), `NOTCH_AND_DENOISE` (`108` test), `CONFIRM_THREAT_EVAL` (`108` test) across 12 contiguous 40-window held-out CWRU trajectories.

#### D. Cloud RCAEval RE1 (`re1_features.parquet` — `n = 92,781` rows across `375` cases)
- **Binary (`is_anomaly`):** `46,321` Normal (`0`) vs `46,460` Anomaly (`1`) — balanced (`50.0% / 50.0%`); splits: `55,849` train (`224` cases), `14,601` val (`57` cases), `22,331` test (`94` cases; `93` valid 5-fault MaxScan cases).
- **6-Class (`fault_type`) Exact Counts (`Train / Val / Test / Total`):**
  - `Normal`: `27,912 / 7,272 / 11,137 / 46,321` (49.9%)
  - `Memory_Leak`: `8,842 / 2,364 / 3,523 / 14,729` (15.9%)
  - `CPU_Spike`: `8,463 / 2,364 / 3,222 / 14,049` (15.1%)
  - `Network_Loss`: `3,717 / 899 / 1,531 / 6,147` (6.6%)
  - `Latency_Surge`: `3,645 / 899 / 1,531 / 6,075` (6.5%)
  - `Disk_Stress`: `3,270 / 803 / 1,387 / 5,460` (5.9%)

### 4.3 Preprocessing, Feature Engineering & Split Protocol (Leakage Audit View)

1. **Tier-1 Universal Sensor Feature Stem (`extract_physics_guided_features()`, `71` dims in `vectoguard/sensor_pipeline.py`):**
   - **Windowing:** `2,048` samples (`4,096` for XJTU-SY) per window; rejects `< 256` samples or non-finite values with `ValueError`.
   - **Optional Gearbox Notch:** `notch_gear_mesh_harmonics()` projects out `1x–3x` GMF and `±1x` sidebands (`99.98%` attenuation).
   - **Block 1 — Base 26 Physics Features (`extract_universal_features`):** Log-amplitudes (`log_rms`, `log_peak`, `log_p2p`), Z-normalized time ratios (`kurtosis`, `skew`, `crest`, `impulse`, `clearance`, `shape_factor`, `zcr`, `p95/p50`, `iqr_std`), Nyquist-fractional resonance band energies, adaptive Hilbert envelope stats, shaft-order modulation ratios (`3.5x–8.0x`, `8.0x–18.0x` — zero absolute-Hz shortcuts), and bandwidth-normalized `BPFO/BPFI` harmonic comb SNRs.
   - **Block 2 — Nyquist-Fractional Spectral Kurtosis (`5` dims):** 4 bands (`[0.05–0.20, 0.20–0.40, 0.40–0.65, 0.65–0.90] * f_Nyq`, Band 0 floor `min(800 Hz, 0.12*f_Nyq)`, carrier demodulation excludes `f_lo >= 12 kHz` VFD PWM bands when mechanical bands exist) + `max_kurtosis`.
   - **Block 3 — Catalog Orders & Wavelet Packet Entropy (`7` dims):** `BSF`, `FTF`, `BSF` sideband, `log(BSF/BPFO)` + 3-level `db4` Wavelet Packet Shannon entropy, max-node ratio, high/low ratio.
   - **Block 4 — Blind Geometry (`33` dims):** 24-bin log-spaced order spectrum bank (`0.5x–15.0x` shaft orders) + 9 Real Cepstrum rahmonics & spectral entropy descriptors.
   - **Normalization (`HealthyBaselineScaler`):** Fit strictly on training `y == 'Normal'` windows (`global_median_` & `global_iqr_` verified normal-only, `log_rms = -0.2257`, clipped `[-15, 15]`). For unseen domains/assets, `SensorBrain` defaults to `use_online_calibration=True` locking a per-`(source_id, rpm_bin, ch_idx)` baseline over `N_cal = 10` windows (guarded by Safeguard `S1` `Kurtosis > 8.0` contamination detection & `SafeguardGatedEMAScaler`).
   - **Dual-Channel Pooling:** `confidence_gated_feature_pool()` combines `z1` and `z2` using salience weight $\alpha_1$ plus inverse-entropy late probability fusion (`0.55 * p_pool + 0.45 * p_late`).
2. **Tier-2 CWRU 10-Class Feature Stem (`21` dims × `SEQ_LEN = 10`):**
   - Per-window Z-normalization (`w_z`), `WINDOW_SIZE = 2048`, `STEP = 1024` (50% overlap), `SAMPLE_RATE = 48000` (dynamic at serving time).
   - 9 base features: 4 AC-detrended time stats (`crest_factor`, `kurtosis`, `skewness`, `mean_abs` with zero-std & finite guards) + 5 **Hann-windowed** FFT features (`dominant_freq`, `spectral_entropy`, `total_power`, `spectral_centroid`, `band_energy_3000_6000`).
   - Augmented via `add_time_series_features()` (per-split rolling mean/std/lag/diff on `kurtosis`, `total_power`, `spectral_entropy`) $\to$ `21` features scaled by `RobustScaler` fit strictly on `train`.
3. **Cloud Telemetry Feature Stem (`vectoguard/cloud_features.py`):**
   - `build_case_frame()` + `engineer_features()` produces `177` base features (`175` scalable + `2` indicator columns: baseline-relative ratios, multi-scale rolling stats, service interactions, causal 2-level Haar wavelet energies).
   - `add_network_latency_features()` appends `80` causal EWM / cross-metric features (`257` total dims for 6-class improved ensemble).
   - **Blind Pre-Screener (`prescreen_candidates_vectorized`):** When `inject_time is None` (default production mode), runs a causal one-sided Page/CUSUM change-point detector (`k_drift = 1.6`, `h_cusum = 4.0`) over each service's rolling baseline (`min_base = 12` bins) to shortlist anomalous candidates and estimate onset timestamps with zero future leakage.
4. **Split Methodology (Leakage Prevention):**
   - **Paderborn:** Unseen physical bearings held out (`K004`, `KA07`, `KA16`, `KI07`, `KI16`).
   - **XJTU-SY:** Unseen run-to-failure bearings held out (`Bearing1_3`, `Bearing2_4`, `Bearing3_4`).
   - **MFPT:** Unseen load regimes (`0–300 lbs`) held out.
   - **CWRU & NASA IMS:** Chronological contiguous block split (`60% / 10% / 15% / 15%`) with `2,048`-sample guard bands between splits *(note for auditors: same physical bearings appear across chronological blocks in CWRU & IMS, so CWRU/IMS scores reflect temporal holdout rather than unseen-bearing transfer)*.
   - **RCAEval RE1:** Case-grouped split (`split_cases(..., seed=42)`: `224` train / `57` val / `94` test cases; zero rows of any test outage appear in train/val).

---

## 5. Model Architecture & Training Pipeline

### 5.1 Production Model Inventory & Exact Hyperparameters

| Model & Artifact Path | Architecture / Library | Input $\to$ Output Shape | Exact Saved Hyperparameters & Decision Layers |
| :--- | :--- | :--- | :--- |
| **1. Tier-1 Universal 3-Class** (`models/sensor_universal_multidataset.pkl`) | Weighted 3-tree ensemble (`scikit-learn` `HistGradientBoostingClassifier` `0.40` + `RandomForestClassifier` `0.35` + `ExtraTreesClassifier` `0.25`) + `MulticlassProbCalibrator` + `SplitConformalClassifier` | `(B, 71)` $\to$ `(B, 3)` (`Inner_Race`, `Normal`, `Outer_Race`) | **HGB:** `max_iter=240`, `lr=0.05`, `l2=1.8`, `min_samples_leaf=15`<br>**RF:** `n_estimators=240`, `max_depth=16`, `min_samples_leaf=3`, `max_features='sqrt'`, `class_weight='balanced_subsample'`<br>**ET:** `n_estimators=240`, `max_depth=18`, `min_samples_leaf=3`, `max_features='sqrt'`, `class_weight='balanced_subsample'`<br>**Blend:** `blind_view_weight=0.0` (val-tuned), `coral={}` (disabled after val check), `ema_gamma=0.65` (dual) / `0.60` (c1)<br>**Post-Hoc Cal:** Dirichlet calibrator ($T=1.114$) fit on 5-fold bearing-grouped OOF + VAL; **Cost Threshold:** `optimal_fault_threshold = 0.80`; **Conformal:** Mondrian LAC (`n_cal=318`, top-1 guaranteed, bounded drift $\alpha_{\text{eff}} \ge 0.05$). |
| **2. Tier-2 CWRU 10-Class Dual GRU** (`models/sensor_gru_improved_dual.{pt,config.json,meta.pkl}`) | Dual independent `GRUAttentionClassifier` (DE + FE channels, `PyTorch`) with inverse-entropy late fusion ($w_c = \exp(-4 H_c)$) + `SplitConformalClassifier` + `ConformalAnomalyDetector` | `2 × (B, 10, 21)` $\to$ `(B, 10)` | `input_size=21`, `hidden_size=128`, `num_layers=2`, `bidirectional=True`, `dropout=0.3`, `num_classes=10`; attention pooling over `SEQ_LEN=10`. Trained in `scripts/retrain_dual_gru_hann.py`: `Adam(lr=1e-3)`, `ReduceLROnPlateau`, `batch_size=64`, `epochs=50`, `patience=10`, CrossEntropyLoss, multi-SNR AWGN augmentation `[Clean, 20, 15, 10, 5 dB]`, `Hann` FFT at `48,000 Hz`. |
| **3. Pakistani Grid Gate (`C-03`)** (`models/grid_wavelet_gru_gate.{pt,config.json}`) | `GridAwareWaveletGRUGate` (`PyTorch`: `DifferentiableDb4DWT1D` `levels=3`, temporal `GRU(hidden=48)`, residual skip gate head + soft-threshold shrinkage head + bypass head) + `StatefulGridDSPRingBuffer` (`50/60 Hz`) | `x: (B, T, 2048)` + `state_12d: (B, T, 12)` $\to$ `gate_probs: (B, T, 4)` + `x_denoised: (B, T, 2048)` | `state_dim=12`, `dwt_levels=3`, `hidden_size=48`, `max_tau_mult=2.5`. Differentiable `db4` DWT reconstruction error `= 7.15e-7`. Combined in `engine.py:_run_pakistani_grid_gate()` with safety rules (post-reboot high-coincidence hold & clean low-hum pass). Standalone training script `[Missing / Not Found in Codebase]` (trained in Session 5 scratch pipeline). |
| **4. Cloud Binary XGBoost** (`models/cloud/cloud_xgb_binary.pkl`) | `XGBClassifier` (`xgboost`) + `ConformalAnomalyDetector` (`cloud_conformal_config.pkl`) | `(B, 177)` $\to$ `(B, 2)` | `n_estimators=300`, `max_depth=8`, `learning_rate=0.05`, `subsample=0.8`, `colsample_bytree=0.8`, `random_state=42`. |
| **5. Cloud 6-Class Ensemble & MaxScan** (`models/cloud/cloud_improved_ensemble.pkl`) | `0.30 * XGBClassifier` + `0.70 * RandomForestClassifier` + `RobustScaler` (`ext_scaler`) + Mondrian LAC conformal + Vectorized Blind CUSUM MaxScan | `(B, 257)` $\to$ `(B, 6)` + ranked services | **XGB:** `n_estimators=400`, `max_depth=6`, `lr=0.04`, `subsample=0.8`, `colsample_bytree=0.75`<br>**RF:** `n_estimators=300`, `max_depth=16`, `min_samples_leaf=3`, `class_weight='balanced_subsample'`<br>**MaxScan Val-Tuned Defaults:** `maxscan_threshold=0.40`, `maxscan_tie_break_margin=0.04`, `z_threshold=2.0`. Standalone retraining script `[Missing / Not Found in Codebase]` (trained in NB7 / Session 5). |
| **Supporting Modules (Non-Learned / Auxiliary)** | `evaluate_iso_20816_and_harmonics()`, `RULDegradationTracker`, `rl_denoiser_ppo.zip`, `rl_grid_ppo.zip`, `wavelet_gru_gate.pt` | Waveform / `z_stem` $\to$ ISO Zone, HI%, TTC | **RUL Tracker:** Train-calibrated on XJTU `B1_1/1_2/2_1` (`D_CRIT=4.5`, `HI_GATE_PCT=85.0`, `D_GATE_MIN=0.75`, `MIN_WINDOW_LOG_GROWTH=0.10`, `MAX_DISPLAY_TTC_SEC=30 days`). **ISO 20816-3:** 4th-order `10 Hz` zero-phase HPF + Hann Parseval velocity RMS (`ai_blended_v_rms_mms` isolated separately). |

### 5.2 Safety Gates, Conformal Layer & Checkpoint Security
- **Mandatory OOD & Integrity Gates (`vectoguard/engine.py`, `vectoguard/sensor_pipeline.py`):**
  - Sensor entry rejects `< 256` samples or `NaN`/`Inf` (`SENSOR_FAULT_INVALID_DATA`).
  - Safeguard `S2` freezes both Tier-1 and Tier-2 when AC RMS `< 1e-3` (`MACHINE_IDLE`).
  - `detect_sensor_signal_ood()` detects pure single-tone sinusoids (`30/50/4000 Hz`), pure Gaussian noise (flat spectrum + Gaussian kurtosis + low coherent harmonic structure), and Tier-2 off-speed / non-CWRU signals (`OOD_ABSTAIN_INSPECT` / `OOD_UNSUPPORTED_MACHINE_OR_SIGNAL`), supplemented by a post-model high-drift/low-confidence gate (`iqr_drift > 5.5` and `max_prob < 0.65`).
  - Cloud entry rejects `< 50%` finite or all-zero dead-collector rows (`COLLECTOR_FAULT_INVALID_DATA`) and extreme z-norm OOD rows (`med|z| > 4.0` or `frac>|5| > 0.45` $\to$ `OOD_TELEMETRY_ANOMALY`).
- **Conformal Contract (`vectoguard/conformal.py`):**
  - Universal `p_value` strictly tests the null hypothesis $H_0: y = \text{Normal}$ (`pv_matrix[0, norm_idx]`), while storing `p_value_pred_class` separately.
  - `SplitConformalClassifier.predict_sets(include_top1=True)` unconditionally sets `mask[row, argmax] = True`, enforcing `predicted_class ∈ prediction_set` 100% of the time.
  - `compute_drift_adjusted_alpha()` bounds excess drift (`max_excess_drift = 3.0`, `min_alpha = 0.05`) to prevent vacuous all-class set collapse.
- **Cryptographic Model Loading (`vectoguard/security.py`):**
  - Every checkpoint load verifies SHA-256 against `models/checksums.json` (38 artifacts) and raises `SecurityError` on mismatch or missing entry.
  - All PyTorch `.pt` files are pure tensor `state_dict`s loaded strictly with `torch.load(..., weights_only=True)` (zero `weights_only=False` and zero `torch.storage._load_from_bytes` monkey-patches anywhere in `vectoguard/`).
  - All `.pkl` bundles deserialize exclusively through `RestrictedCheckpointUnpickler` (module/builtin allowlist blocking `os`, `subprocess`, `builtins.eval/exec/open/__import__`, etc.).

---

## 6. Evaluation Methodology & Observed Performance

### 6.1 Evaluation Scripts & Automated Tests
- `scripts/train_universal_v3.py`: 5-seed (`42..46`) + 1,000-sample bootstrap 95% CIs + `K004` online calibration recovery check.
- `scripts/evaluate_cloud_maxscan_blind_vs_oracle.py`: Validation grid sweep (`40` val cases) + `93`-case held-out Blind (`inject_time=None`) vs. Oracle evaluation.
- `scripts/benchmark_rul_ground_truth.py`: Causal run-to-failure evaluation across 6 unseen bearings (3 XJTU-SY + 3 NASA IMS) measuring Spearman $\rho$, MAE/RMSE (% life & minutes), and asymmetric PHM08 score.
- `scripts/generate_full_audit_evidence.py`: Unified 5-model multi-view confusion matrices, `MCC`, `Macro ROC-AUC`, `Macro PR-AUC`, `ECE`, `Brier`, `FPR/FNR`, **900-trial OOD hallucination audit**, and sequential edge/cloud latency benchmarks $\to$ `models/evaluation_report.json`.
- `pytest -v` (`tests/`): **28 / 28 tests passed in 9.24s** covering safety/hallucinations, conformal invariants, DWT reconstruction, ISO Parseval accuracy, `48 kHz` CWRU physical alignment, SHA-256 tamper rejection, RCE unpickler blocking, Pydantic v2 validation, LRU/TTL eviction, and static hygiene.

### 6.2 Observed Held-Out Test Performance (Verbatim from `models/evaluation_report.json`)

| Production Model | Test `n` | Accuracy | Macro P / R / F1 | MCC | Macro ROC-AUC | Macro PR-AUC | ECE | Brier | FPR / FNR | Latency (Mean / p95) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1a. Universal v3 (5-Seed Mean ± Std)** | `2,150` | `86.69% ± 0.54%` | `— / — / 86.54% ± 0.52%` | `0.7999 ± 0.0080` | `0.9617` *(S42)* | `0.9288` *(S42)* | **`0.0246 ± 0.0029`** | `0.1887 ± 0.0022` | `11.45% / 4.13%` *(Recall 95.87%)* | `47.01 / 51.47 ms` *(1ch)*<br>`54.30 / 58.70 ms` *(2ch)* |
| **1b. Universal v3 (Seed 42 Cost-Sens)** | `2,150` | `85.95%` *(95% CI: `84.5–87.3%`)* | `85.85 / 85.93 / 85.83%` | `0.7890` | `0.9617` | `0.9288` | **`0.0276`** | `0.1919` | `11.24% / 4.38%` | `47.01 ms` *(1ch)* |
| **2a. Tier-2 Dual GRU 10c (Clean)** | `572` | `98.25%` | `98.36 / 98.31 / 98.29%` | `0.9807` | `0.9996` | `0.9976` | **`0.0252`** | `0.0265` | `0.00% / 0.00%` | **`33.84 / 36.32 ms`** |
| **2b. Tier-2 Dual GRU 10c (10 dB AWGN)** | `572` | `99.13%` | `99.16 / 99.15 / 99.15%` | `0.9903` | `0.9996` | `0.9976` | **`0.0257`** | `0.0246` | `0.00% / 0.00%` | **`33.84 / 36.32 ms`** |
| **3. PK Grid Wavelet-GRU Gate (`C-03`)** | `480` | `100.00%` | `100 / 100 / 100%` | `1.0000` | `1.0000` | `1.0000` | **`0.0011`** | `0.0001` | `0.00% / 0.00%` *(Trans. FAR `0.00%`)* | `< 10 ms` |
| **4a. Cloud Binary XGB (RE1 Rows)** | `22,331` | `95.58%` | `95.65 / 95.59 / 95.58%` | `0.9124` | `0.9899` | `0.9915` | **`0.0189`** | `0.0705` | `2.50% / 6.32%` | `< 5 ms` |
| **4b. Cloud 6-Class Ensemble (Rows)** | `22,331` | `92.35%` | `86.73 / 83.68 / 84.97%` | `0.8885` | `0.9828` | `0.8703` | **`0.0367`** | `0.1228` | `1.69% / 6.73%` | `< 15 ms` |
| **5a. Cloud MaxScan BLIND (`inject_time=None`)** | `93 cases` | `89.25%` *(fault)*<br>**`AC@1 = 78.49%`** | `89.93 / 89.30 / 89.48%` | `0.8661` | `0.9752` | `0.9215` | `0.1350` | `0.2080` | **`AC@3 = 93.55%`** | **`752.71 / 1648.55 ms`** *(prescreen `19.4 ms`)* |
| **5b. Cloud MaxScan ORACLE (`inject_time`)** | `93 cases` | `89.25%` *(fault)*<br>`AC@1 = 82.80%` | `89.75 / 89.36 / 89.34%` | `0.8667` | `0.9773` | `0.9251` | `0.1074` | `0.1863` | `AC@3 = 95.70%` | `777.57 / 1670.55 ms` |

- **Universal v3 Per-Dataset Test Accuracy (Seed 42, Uncalibrated Offline Batch):** CWRU `99.57%` (`n=230`), NASA IMS `100.00%` (`n=240`), MFPT `91.06%` (`n=996`), XJTU-SY `83.10%` (`n=284`), Paderborn `61.25%` (`n=400`; unseen healthy `K004` recovers from `0.0%` offline to **`100.0% (25/25)`** once default online calibration locks, and `5/5` across `900 ↔ 1,500 RPM` regime switches).
- **900-Trial OOD Hallucination Audit:** **`0 / 100` (`0.00%`)** across all 9 randomized suites (Sensor T1 AWGN/50Hz/DC, Sensor T2 AWGN/50Hz/DC, Cloud high-var AWGN/all-NaN/all-zero).
- **Run-to-Failure RUL Benchmark (`models/rul_benchmark.json`, 6 Unseen Bearings):** All `6/6` trajectories emit causal TTC warnings. **XJTU-SY (3 bearings):** mean Spearman $\rho = +0.675$, MAE `24.6%` life (`31.16%`, `23.00%`, `19.66%`). **All 6 incl. multi-week flat-plateau NASA IMS:** mean $\rho = +0.446$, MAE `37.01%` life, RMSE `46.65%`, asymmetric PHM08 `2,564.8` (driven by `IMS_2nd_Bearing1_OR` MAE `84.89%`, confirming Log-Linear Theil-Sen is a warning-trend indicator, not a parametric survival model).

### 6.3 Observed Confusion Patterns & Failure Modes
1. **Universal v3:** Top errors are `Outer_Race -> Inner_Race` (`102 / 833 = 12.2%`) across unseen geometries and `Normal -> Inner_Race` (`59 / 667 = 8.8%`) driven by Paderborn `K004` without online baseline lock; worst recording slice is `XJTU Bearing1_4_Inner_Race_test` (`0.0%`).
2. **Tier-2 Dual GRU:** `9/10` clean errors and `4/5` 10 dB errors occur strictly between `Ball_007` and `Ball_021` (non-stationary rolling-element precession); strictly restricted to CWRU operating envelope (abstains on off-speed machines).
3. **Cloud 6-Class / MaxScan:** Primary confusion is `Network_Loss <-> Latency_Surge` (`432 + 307 = 739` rows; `4` Blind MaxScan cases) because packet drops cause TCP retransmission delays without socket-retransmit counters in RE1.

---

## 7. Dashboard, Live Simulation & User Interface

- **Frontend Stack:** **Streamlit `1.64.0`** + **Altair `6.3.0`** (dark theme configured in `.streamlit/config.toml`), connecting directly in-process to a cached `VectoGuardEngine` singleton (`@st.cache_resource`).
- **Workspace Navigation (`dashboard/app.py`, 7 views via `st.segmented_control`):**
  1. **`Simplified Overview` (Default Landing View):** Single track selector + 4 headline KPI cards hydrated live from `models/evaluation_report.json`, organized into 3 focused tabs:
     - **Tab 1 — Live Simulation:** Streams real held-out CWRU test waveforms (Auto-Cycle `Normal -> Inner -> Outer -> Ball` or manual fault + Clean/20 dB/10 dB AWGN) via `step_live_bearing_simulation()` (`vectoguard/presentation_catalog.py`) inside a `@st.fragment(run_every=1.0)` loop. Displays 3 status KPIs + **3 synchronized Altair charts**: (1) scrolling blue vibration waveform with red anomaly markers, (2) live `0–100%` fault-probability area trajectory with dashed `50%` alarm threshold, (3) horizontal 4-family live class-probability bar chart + collapsed live inference log.
     - **Tab 2 — Dataset & Labels:** Grouped class-distribution bar chart (`Train/Val/Cal` vs `Held-Out Test`), label glossary table, and imbalance callout.
     - **Tab 3 — Evaluation & Confusion Matrix:** Toggleable `Normalized Recall (%)` / `Raw Test Counts` Altair heatmap beside a Strengths-vs-Struggles card, with deep metrics, ablation comparisons, and live held-out inference tucked into 3 collapsed `st.expander` drawers.
  2. **`Classroom live demo`:** 6 preset dual-domain scenarios (`vectoguard/demo_streamer.py`) with 4-stage pipeline trace, blind MaxScan (`inject_time=None`), and live SHA-256 checkpoint audit manifest.
  3. **`Sensor diagnostics`:** Deep single/dual-channel analysis across CWRU, Paderborn, MFPT, XJTU-SY, and custom uploads (`.csv/.mat/.npy`), ISO 20816-3 velocity RMS, bearing kinematic presets, and grid gate controls.
  4. **`Live stream simulator`:** Full bearing lifecycle digital twin (`vectoguard/simulation.py`, Phases A–D power-preserving blend) + chronological RE1 cloud replay.
  5. **`Cloud RCA`:** Interactive multi-service MaxScan root-cause inspector.
  6. **`Unseen benchmarks`:** Live tables rendered dynamically from `models/evaluation_report.json` (zero hardcoded metrics).
  7. **`System telemetry`:** Live queue depth, `error_counters`, `cache_stats`, active alarms, and event history.

---

## 8. Tech Stack, Setup & Execution

### Core Pinned Dependencies (`requirements.txt` / `pyproject.toml`, Python `3.12`)
| Category | Exact Pinned Versions (`requirements.txt`) |
| :--- | :--- |
| **Core Math & DSP** | `numpy==2.5.3`, `scipy==1.18.1`, `PyWavelets==1.10.0`, `pandas==3.0.6`, `pyarrow==25.0.1` |
| **ML & Deep Learning** | `torch==2.15.0`, `scikit-learn==1.9.1`, `xgboost==3.4.1`, `gymnasium==1.3.0`, `stable-baselines3==2.9.0` |
| **Validation & Testing** | `pydantic==2.14.4`, `pytest==9.2.0` |
| **Dashboard & Viz** | `streamlit==1.64.0`, `altair==6.3.0`, `plotly==7.1.0` |

### Exact Execution Commands

```bash
# 1. Create environment & install pinned dependencies
python -m venv .venv
# Windows: .venv\Scripts\activate  |  Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

# 2. Run automated safety, math, security & 48 kHz verification suite (28 tests)
python -m pytest -v

# 3. Retrain models & regenerate SHA-256 manifest (optional — pre-trained checkpoints included)
python -u scripts/train_universal_v3.py              # Tier-1 Universal 3-Class (5-seed + calibration)
python -u scripts/retrain_dual_gru_hann.py           # Tier-2 CWRU 10-Class Dual GRU (48 kHz Hann)
python -u scripts/migrate_checkpoints_safe_v2.py     # Convert .pt -> weights_only=True & refresh models/checksums.json

# 4. Run full benchmarks & regenerate models/evaluation_report.json
python -u scripts/evaluate_cloud_maxscan_blind_vs_oracle.py
python -u scripts/benchmark_rul_ground_truth.py
python -u scripts/generate_full_audit_evidence.py

# 5. Launch dashboard (http://localhost:8501)
python run_demo.py
# Or directly:
python -m streamlit run dashboard/app.py --server.port 8501

# 6. Run headless industrial edge drop-folder ingestion daemon
python -m vectoguard.edge_daemon --models-dir models --inbox data/edge_inbox --source-id Motor_01
```

---

## 9. Known Limitations, Technical Debt & Audit Checklist

### Candid Limitations & Technical Debt
1. **Synthetic Grid Disturbances (`C-03`):** `grid_wavelet_gru_gate.pt` has never been tested on real field-captured Pakistani WAPDA/LESCO feeder drops or diesel ATS switchovers (`[Missing / Not Found in Codebase]`). In addition, `engine.py:_run_pakistani_grid_gate()` layers hard-coded physics overrides around the neural gate, so production `100%` accuracy reflects the hybrid rule+neural system.
2. **Missing Standalone Retraining Scripts for Two Models:** While `train_universal_v3.py` and `retrain_dual_gru_hann.py` exist in `scripts/`, standalone reproducible training scripts for `grid_wavelet_gru_gate.pt` and `cloud_improved_ensemble.pkl` / `cloud_xgb_binary.pkl` are `[Missing / Not Found in Codebase]` (originally trained in `notebooks/07_*` and Session 5 scratch scripts).
3. **Edge Latency Tightness on Tier-1 Dual-Channel:** Tier-1 Single-Channel (`47.01 ms` mean, `51.47 ms` p95) and Dual-Channel (`54.30 ms` mean, `58.70 ms` p95) sit right at the `50 ms` edge SLA on CPU; further speedup (e.g., ONNX/Treelite export or Cython/Numba DSP) is needed for guaranteed `< 50 ms` p99 on embedded ARM edge devices.
4. **Pydantic Schemas Not Yet Enforced at Engine Entry:** `vectoguard/schemas.py` (`SensorPacketSchema`, `CloudPacketSchema`) is implemented and unit-tested, but `VectoGuardEngine.process_packet()` currently uses inline NumPy/Pandas entry gates rather than automatically invoking Pydantic validation on every packet (avoiding per-tick overhead; callers must opt in via `validate_sensor_packet()` / `validate_cloud_packet()`).
5. **Cloud MaxScan Tail Latency & Case-Level ECE:** Mean Blind MaxScan latency is `752.7 ms` (`< 1,500 ms`), but p95 reaches `1,648.6 ms` (max `1,932.5 ms`) on 32-service cases; case-level 5-fault `ECE = 0.1350` is uncalibrated (unlike row-level `0.0189`/`0.0367`).
6. **Chronological Split Caveat on CWRU & IMS:** Same physical bearings span train/val/cal/test blocks in CWRU and NASA IMS (`100%` / `99.57%` reflects temporal holdout, not unseen-bearing transfer). Zero-shot Leave-One-Dataset-Out (LODO) accuracy without online calibration remains modest (`~57.6%` in historical ablations); Universal mode relies on default online calibration (`N_cal = 10` healthy windows) for unseen machines.
7. **Monolithic File Sizes & Residual Artifacts:** `vectoguard/engine.py` (`2,810` LOC), `vectoguard/sensor_pipeline.py` (`2,298` LOC), and `dashboard/app.py` (`3,190` LOC) are large monoliths; `vectoguard/engine.py.maxscan_bak`, `models/sensor_universal_multidataset.pkl.bak`, `nb7_experiment.py`, and `phase_a_extract.py` are legacy files that should be pruned.
8. **Missing Production MLOps Scaffolding:** No REST/gRPC/MQTT microservice API, no `Dockerfile`, no CI workflow (`.github/workflows/`), and no Prometheus/OpenTelemetry exporter (`[Missing / Not Found in Codebase]`).
9. **Commercial Licensing Constraint:** Paderborn (`CC BY-NC 4.0`) and XJTU-SY (academic-only) prohibit commercial redistribution of weights trained on them without separate licensing (`NOTICE.md`).

### Questions for External Reviewers (Highest-Leverage Audit Focus)
1. **Zero-Shot & Unseen-Bearing Generalization (`Paderborn` / `XJTU Bearing1_4`):** Given `XJTU Bearing1_4_Inner_Race_test` (`0%` accuracy) and uncalibrated Paderborn (`61.25%`), would replacing the 3-tree tabular ensemble with an order-spectrum 1D-CNN/ResNet or domain-adversarial representation improve zero-shot transfer without sacrificing `< 50 ms` CPU latency?
2. **Cloud MaxScan Blind Pre-Screener (`78.49%` vs `82.80%` Oracle) & `Network_Loss <-> Latency_Surge`:** Can multivariate change-point detection (e.g., cross-service Granger/lag-correlation graph or PELT) recover the remaining `-4.31 pp` Blind AC@1 gap and cut p95 latency below `1,000 ms`?
3. **RUL Prognostics Beyond Log-Linear Theil-Sen:** How should `vectoguard/rul_tracker.py` evolve to handle flat-plateau multi-week run-to-failure trajectories (such as `IMS_2nd_Bearing1_OR`, where MAE is `84.89%`) — e.g., two-stage change-point detection (onset of wear) before fitting a Bayesian/Wiener degradation process?
4. **Tier-1 Universal Latency & Modularity:** What is the cleanest decomposition of `engine.py` (`2,810` LOC) and `dashboard/app.py` (`3,190` LOC), and would exporting the `HGB+RF+ET` ensemble to ONNX Runtime / Treelite bring dual-channel Tier-1 p99 cleanly under `25 ms` on ARM edge hardware?
5. **Security & Serialization Roadmap:** Since sklearn/XGBoost pipelines still use SHA-256-verified `RestrictedCheckpointUnpickler` `.pkl` files, should they be migrated completely to native XGBoost JSON + `skops.io` / ONNX to eliminate `pickle` from the runtime entirely?
