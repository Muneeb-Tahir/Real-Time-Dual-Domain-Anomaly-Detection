"""
VectoGuard-PK Engine — Phase 9 Integration Layer (v3).

All cross-reference bugs fixed against NB7/NB8/NB9 pickle keys.
"""
from __future__ import annotations

import os
import time
import pickle
import logging
from enum import Enum
from dataclasses import dataclass, field
from typing import Optional
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd
import torch

log = logging.getLogger("vectoguard.engine")


# ====================================================================
# §10 Core Data Contracts
# ====================================================================
class Domain(Enum):
    CLOUD = "cloud"
    SENSOR = "sensor"


class Severity(Enum):
    NORMAL = "NORMAL"
    INFO = "INFO"
    WARNING = "WARNING"
    ANOMALY = "ANOMALY"
    CRITICAL = "CRITICAL"


class LifecycleState(Enum):
    INIT = "INIT"
    READY = "READY"
    RUNNING = "RUNNING"
    PAUSED = "PAUSED"
    STOPPED = "STOPPED"


@dataclass
class DataPacket:
    timestamp: float
    domain: Domain
    source_id: str
    values: object  # np.ndarray or pd.DataFrame row
    metadata: dict = field(default_factory=dict)


@dataclass
class DetectionResult:
    """§12 Unified Detection Result."""
    source_id: str
    domain: str
    timestamp: float
    score: float
    p_value: float
    is_anomaly: bool
    severity: str
    features: dict = field(default_factory=dict)
    explanation: str = ""
    processing_latency_ms: float = 0.0
    prediction_set: list = field(default_factory=list)
    predicted_class: str = ""
    is_buffering: bool = False  # True while sensor buffer warming up


@dataclass
class AnomalyEvent:
    """§13 Anomaly Event — debounced, correlated."""
    event_id: str
    timestamp_start: float
    timestamp_end: float
    source_id: str
    domain: str
    peak_score: float
    min_p_value: float
    severity: str
    n_samples: int = 1
    explanation: str = ""
    is_active: bool = True


# ====================================================================
# §17 Backpressure Controller
# ====================================================================
class BackpressureController:
    """Bounded queue with adaptive throttle/drop (§17)."""

    def __init__(self, max_size: int = 5000,
                 warning_threshold: float = 0.70,
                 critical_threshold: float = 0.90,
                 max_drop_rate: float = 0.10):
        self.max_size = max_size
        self.warning_threshold = warning_threshold
        self.critical_threshold = critical_threshold
        self.max_drop_rate = max_drop_rate
        self._queue: deque = deque(maxlen=max_size)
        self.stats = {
            'enqueued': 0, 'dropped': 0, 'processed': 0, 'mode': 'normal',
        }

    @property
    def utilization(self) -> float:
        return len(self._queue) / self.max_size if self.max_size > 0 else 0.0

    @property
    def mode(self) -> str:
        u = self.utilization
        if u >= self.critical_threshold:
            return 'critical'
        elif u >= self.warning_threshold:
            return 'degraded'
        return 'normal'

    def enqueue(self, packet: DataPacket) -> bool:
        m = self.mode
        self.stats['mode'] = m
        if m == 'critical':
            if np.random.random() < self.max_drop_rate:
                self.stats['dropped'] += 1
                return False
        self._queue.append(packet)
        self.stats['enqueued'] += 1
        return True

    def dequeue(self) -> Optional[DataPacket]:
        if len(self._queue) > 0:
            self.stats['processed'] += 1
            return self._queue.popleft()
        return None

    @property
    def depth(self) -> int:
        return len(self._queue)

    def get_stats(self) -> dict:
        return {**self.stats, 'depth': self.depth,
                'utilization': self.utilization, 'mode': self.mode}


# ====================================================================
# §15 Event Engine
# ====================================================================
class EventEngine:
    """Severity mapping + debouncing + min_persistence."""

    SEVERITY_THRESHOLDS = {
        0.001: Severity.CRITICAL,
        0.01:  Severity.ANOMALY,
        0.05:  Severity.WARNING,
        0.10:  Severity.INFO,
    }

    def __init__(self, debounce_window: float = 5.0,
                 min_persistence: int = 2, max_events: int = 1000):
        self.debounce_window = debounce_window
        self.min_persistence = min_persistence
        self.max_events = max_events
        self.active_events: dict[str, AnomalyEvent] = {}
        self._pending: dict[str, int] = {}
        self.event_history: deque[AnomalyEvent] = deque(maxlen=max_events)
        self._event_counter = 0
        self.last_transition: Optional[tuple[str, AnomalyEvent]] = None

    def classify_severity(self, p_value: float, persistence: int = 1) -> Severity:
        for threshold, severity in sorted(self.SEVERITY_THRESHOLDS.items()):
            if p_value <= threshold:
                if persistence >= 5 and severity == Severity.ANOMALY:
                    return Severity.CRITICAL
                return severity
        return Severity.NORMAL

    def process_result(self, result: DetectionResult) -> Optional[AnomalyEvent]:
        self.last_transition = None
        key = f"{result.domain}:{result.source_id}"
        # Field-Hardening Safeguard 2: Freeze persistence counters & active alarms when machine is idle/coasting
        if result.severity == "MACHINE_IDLE" or result.features.get("is_machine_idle", False):
            return None

        # Safeguard 2: Warm-Up Alarm Suppression during online baseline calibration (Ticks 1..N_cal)
        if result.severity == "CALIBRATING" or result.features.get("calibration_status") == "CALIBRATING":
            self._pending.pop(key, None)
            return None

        severity = self.classify_severity(result.p_value)
        now = result.timestamp

        if severity in (Severity.NORMAL, Severity.INFO):
            self._pending.pop(key, None)
            if key in self.active_events:
                evt = self.active_events[key]
                if now - evt.timestamp_end >= self.debounce_window:
                    self.active_events.pop(key)
                    evt.is_active = False
                    self.event_history.append(evt)
                    self.last_transition = ("RESOLVED", evt)
                    return evt
            return None

        if key not in self.active_events:
            self._pending[key] = self._pending.get(key, 0) + 1
            if self._pending[key] < self.min_persistence:
                return None
            self._pending.pop(key, None)
            self._event_counter += 1
            evt = AnomalyEvent(
                event_id=f"EVT-{self._event_counter:04d}",
                timestamp_start=now, timestamp_end=now,
                source_id=result.source_id, domain=result.domain,
                peak_score=result.score, min_p_value=result.p_value,
                severity=severity.value, explanation=result.explanation,
            )
            self.active_events[key] = evt
            self.last_transition = ("OPENED", evt)
            return evt
        else:
            evt = self.active_events[key]
            old_sev = evt.severity
            evt.timestamp_end = now
            evt.n_samples += 1
            evt.peak_score = max(evt.peak_score, result.score)
            evt.min_p_value = min(evt.min_p_value, result.p_value)
            new_sev = self.classify_severity(evt.min_p_value, evt.n_samples)
            evt.severity = new_sev.value
            evt.explanation = result.explanation
            if old_sev != Severity.CRITICAL.value and evt.severity == Severity.CRITICAL.value:
                self.last_transition = ("ESCALATED_TO_CRITICAL", evt)
            return evt

    def get_recent_events(self, n: int = 20) -> list[AnomalyEvent]:
        active = list(self.active_events.values())
        closed = list(self.event_history)[-n:]
        all_events = active + closed
        all_events.sort(key=lambda e: e.timestamp_end, reverse=True)
        return all_events[:n]


import json as _json
from vectoguard.security import (
    BoundedLRUTTLCache,
    SecurityError,
    safe_pickle_load,
    safe_torch_load_weights_only,
    verify_checkpoint_sha256,
)


# ====================================================================
# Sensor Brain
# ====================================================================
class SensorBrain:
    """
    Two-Tier Sensor Anomaly & Fault Diagnosis Brain:
      - Tier 1 (Universal Multi-Dataset 3-Class): Shared 71-feature physics stem +
        HealthyBaselineScaler + Confidence-Gated Dual-Channel Pooling (enable_dual_channel=True/False)
        + Causal EMA across CWRU, Paderborn, MFPT, XJTU-SY, and NASA IMS.
      - Tier 2 (CWRU 10-Class Severity Specialist): Per-window Z-normalized + Physical AWGN
        hardened Dual-Channel (DE+FE) GRU+Attention with inverse-entropy fusion + RL denoiser
        + Top-1-inclusive Split Conformal prediction sets.
    """
    SEQ_LEN = 10
    N_CAL = 10

    def __init__(
        self,
        models_dir: str | Path,
        max_sources: int = 500,
        cache_ttl_seconds: float = 86400.0,
    ):
        self.models_dir = Path(models_dir)
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self._loaded = False
        self.max_sources = int(max_sources)
        self.cache_ttl_seconds = float(cache_ttl_seconds)
        self.error_counters: dict[str, int] = {}
        self.model = None
        self.scaler = None
        self.le = None
        self.class_names = []
        self.normal_idx = 0
        self.conformal_aps = None
        self.conformal_aps_raw = None  # Phase 7 (raw) conformal for non-RL mode
        self.conformal_lac = None
        self.conformal_lac_raw = None
        self.anomaly_detector = None
        self.rl_model = None
        self.window_buffer: BoundedLRUTTLCache = BoundedLRUTTLCache(max_size=max_sources, ttl_seconds=cache_ttl_seconds)
        self.window_buffer_fe: BoundedLRUTTLCache = BoundedLRUTTLCache(max_size=max_sources, ttl_seconds=cache_ttl_seconds)

        # Phase 11/12 Tier-2 Improved Dual-Channel (DE+FE) Z-Norm GRU+Attention (Promoted in Task 5.1)
        self.imp_de_model = None
        self.imp_fe_model = None
        self.imp_de_scaler = None
        self.imp_fe_scaler = None
        self.imp_le = None
        self.imp_conformal_lac = None
        self.imp_conformal_lac_mondrian = None
        self.imp_conformal_aps = None
        self.imp_conformal_aps_mondrian = None
        self.imp_anomaly_detector = None
        self.wavelet_gru_gate = None
        self.grid_wavelet_gru_gate = None
        self.grid_ppo_model = None
        self.grid_ring_buffers: BoundedLRUTTLCache = BoundedLRUTTLCache(max_size=max_sources, ttl_seconds=cache_ttl_seconds)

        # Phase 11/12 Tier-1 Universal Multi-Dataset 3-Class Bundle
        self.univ_bundle = None
        self.univ_class_names = ['Inner_Race', 'Normal', 'Outer_Race']
        self.univ_ema_state: BoundedLRUTTLCache = BoundedLRUTTLCache(max_size=max_sources * 4, ttl_seconds=cache_ttl_seconds)
        self.univ_conformal_lac = None   # C-09: calibrated SplitConformalClassifier for universal 3-class
        self.univ_conformal_lac_mondrian = None  # Task 4.3: Mondrian class-conditional LAC conformal
        self.univ_conformal_aps = None
        self.univ_conformal_aps_mondrian = None

        # Safeguards 1, 2, 3 + Field-Hardening Module 1 + Phase 3 Regime-Binned (source_id, rpm_bin, ch_idx) Baselines
        self.online_cal_buffers: BoundedLRUTTLCache = BoundedLRUTTLCache(max_size=max_sources * 4, ttl_seconds=cache_ttl_seconds)
        self.online_baseline_stats: BoundedLRUTTLCache = BoundedLRUTTLCache(max_size=max_sources * 4, ttl_seconds=cache_ttl_seconds)
        self.online_initial_baseline_stats: BoundedLRUTTLCache = BoundedLRUTTLCache(max_size=max_sources * 4, ttl_seconds=cache_ttl_seconds)
        self.online_cal_status_map: BoundedLRUTTLCache = BoundedLRUTTLCache(max_size=max_sources * 4, ttl_seconds=cache_ttl_seconds)
        self.online_cal_contaminated: BoundedLRUTTLCache = BoundedLRUTTLCache(max_size=max_sources * 4, ttl_seconds=cache_ttl_seconds)
        self.online_ema_audit: BoundedLRUTTLCache = BoundedLRUTTLCache(max_size=max_sources * 4, ttl_seconds=cache_ttl_seconds)
        # Phase 3.1: Independent per-stage kinematics registry {(source_id, stage_name): dict}
        self.stage_registry: BoundedLRUTTLCache = BoundedLRUTTLCache(max_size=max_sources * 4, ttl_seconds=cache_ttl_seconds)

        from vectoguard.persistence import IndustrialPersistenceManager
        from vectoguard.rul_tracker import RULDegradationTracker

        root_dir = self.models_dir.parent
        self.persistence = IndustrialPersistenceManager(
            db_path=root_dir / "data" / "vectoguard_industrial.db",
            json_registry_path=self.models_dir / "calibrated_machines.json",
        )
        self.rul_tracker = RULDegradationTracker()
        self._last_plc_state: BoundedLRUTTLCache = BoundedLRUTTLCache(max_size=max_sources, ttl_seconds=cache_ttl_seconds)

    def _record_error(self, key: str, exc: Exception) -> None:
        self.error_counters[key] = self.error_counters.get(key, 0) + 1
        log.warning("SensorBrain[%s] handled exception (#%d): %s", key, self.error_counters[key], exc)

    def register_stage(
        self,
        source_id: str,
        stage_name: str,
        f_shaft: float | None = None,
        bearing_preset: str | None = None,
        custom_n_rollers: int | None = None,
        gear_ratio: float = 1.0,
        gear_mesh_hz: float | None = None,
        gear_tooth_count: int | None = None,
        is_baseband_demodulated: bool = False,
    ) -> None:
        """
        Phase 3.1.1: Register an independent mechanical stage/sensor location on a machine
        (e.g., Motor_DE, Motor_FE, Gearbox_In, Gearbox_Out) with its own shaft speed,
        gear ratio, bearing geometry, and optional gear-mesh frequency.
        """
        self.stage_registry[(str(source_id), str(stage_name))] = {
            'f_shaft': float(f_shaft) if f_shaft is not None else None,
            'bearing_preset': bearing_preset,
            'custom_n_rollers': int(custom_n_rollers) if custom_n_rollers is not None else None,
            'gear_ratio': float(gear_ratio) if gear_ratio is not None else 1.0,
            'gear_mesh_hz': float(gear_mesh_hz) if gear_mesh_hz is not None else None,
            'gear_tooth_count': int(gear_tooth_count) if gear_tooth_count is not None else None,
            'is_baseband_demodulated': bool(is_baseband_demodulated),
        }

    def reset_source(self, source_id: str, delete_persisted: bool = False) -> None:
        """Atomically clear all rolling buffers, EMA states, and regime-binned online calibration stats for source_id."""
        def _matches_source(sid_key: str) -> bool:
            return sid_key == source_id or sid_key.startswith(f"{source_id}::")

        for k in [k for k in list(self.window_buffer.keys()) if _matches_source(str(k))]:
            self.window_buffer.pop(k, None)
        for k in [k for k in list(self.window_buffer_fe.keys()) if _matches_source(str(k))]:
            self.window_buffer_fe.pop(k, None)
        for k in [k for k in list(self.grid_ring_buffers.keys()) if _matches_source(str(k))]:
            self.grid_ring_buffers.pop(k, None)
        self.rul_tracker.reset_source(source_id)
        for k in [k for k in list(self.univ_ema_state.keys()) if _matches_source(str(k[0]))]:
            self.univ_ema_state.pop(k, None)
        for store in (
            self.online_cal_buffers,
            self.online_baseline_stats,
            self.online_initial_baseline_stats,
            self.online_cal_status_map,
            self.online_cal_contaminated,
            self.online_ema_audit,
        ):
            for k in [k for k in list(store.keys()) if _matches_source(str(k[0]))]:
                store.pop(k, None)
        if delete_persisted:
            self.persistence.delete_baseline(source_id)

    def load(self):
        from vectoguard.sensor_pipeline import GRUAttentionClassifier

        # Phase 7 config (SHA-256 + RestrictedUnpickler + pure weights_only=True model weights)
        cfg_path = self.models_dir / 'sensor_conformal_config.pkl'
        if cfg_path.exists():
            cfg = safe_pickle_load(cfg_path, models_root=self.models_dir)
            self.le = cfg['label_encoder']
            self.scaler = cfg['scaler']
            mc = cfg['model_config']
            self.model = GRUAttentionClassifier(**mc).to(self.device)
            state_file = cfg.get('model_state_file', 'sensor_conformal_model.pt')
            state_path = self.models_dir / state_file
            if state_path.exists():
                sd = safe_torch_load_weights_only(state_path, map_location=self.device, models_root=self.models_dir)
            else:
                sd = cfg['model_state']
            self.model.load_state_dict(sd)
            self.model.eval()
            self.class_names = list(self.le.classes_)
            self.normal_idx = (self.class_names.index('Normal')
                               if 'Normal' in self.class_names else 0)
            self.conformal_aps = cfg.get('conformal_aps')
            self.conformal_lac = cfg.get('conformal_lac')
            self.anomaly_detector = cfg.get('anomaly_detector')
            log.info("SensorBrain: loaded Phase 7 config (input_size=%d, SHA-256 verified)", mc['input_size'])

        # Phase 8 RL denoiser
        rl_path = self.models_dir / 'rl_denoiser_ppo.zip'
        if rl_path.exists():
            try:
                verify_checkpoint_sha256(rl_path, models_root=self.models_dir)
                from stable_baselines3 import PPO
                self.rl_model = PPO.load(str(rl_path), device='auto')
                log.info("SensorBrain: loaded RL denoiser (SHA-256 verified)")
            except SecurityError:
                raise
            except Exception as e:
                self._record_error("load_rl_denoiser", e)

        # Bug fix #5 + #3: Load NB9 re-calibrated conformal (Trap #3)
        self.conformal_aps_raw = self.conformal_aps
        self.conformal_lac_raw = self.conformal_lac
        if self.rl_model is not None:
            rl_cfg_path = self.models_dir / 'sensor_rl_conformal_config.pkl'
            if rl_cfg_path.exists():
                rl_cfg = safe_pickle_load(rl_cfg_path, models_root=self.models_dir)
                self.conformal_aps = (rl_cfg.get('conformal_aps_recal')
                                      or rl_cfg.get('clf_aps_recal')
                                      or self.conformal_aps)
                self.conformal_lac = (rl_cfg.get('conformal_lac_recal')
                                      or rl_cfg.get('clf_lac_recal')
                                      or self.conformal_lac)
                log.info("SensorBrain: overrode conformal with NB9 re-calibrated (SHA-256 verified)")

        # Phase 11/12 Tier-2 Improved CWRU 10-Class Dual-Channel Checkpoint (weights_only=True + sibling JSON/meta)
        imp_pt_path = self.models_dir / 'sensor_gru_improved_dual.pt'
        if imp_pt_path.exists():
            try:
                imp_cfg_path = self.models_dir / 'sensor_gru_improved_dual.config.json'
                imp_meta_path = self.models_dir / 'sensor_gru_improved_dual.meta.pkl'
                verify_checkpoint_sha256(imp_cfg_path, models_root=self.models_dir)
                imp_cfg = _json.loads(imp_cfg_path.read_text(encoding='utf-8'))
                imp_tensors = safe_torch_load_weights_only(imp_pt_path, map_location=self.device, models_root=self.models_dir)
                imp_meta = safe_pickle_load(imp_meta_path, models_root=self.models_dir)

                mc_imp = imp_cfg['model_config']
                self.imp_de_model = GRUAttentionClassifier(**mc_imp).to(self.device)
                self.imp_de_model.load_state_dict(imp_tensors['de_model_state'])
                self.imp_de_model.eval()

                self.imp_fe_model = GRUAttentionClassifier(**mc_imp).to(self.device)
                self.imp_fe_model.load_state_dict(imp_tensors['fe_model_state'])
                self.imp_fe_model.eval()

                self.imp_de_scaler = imp_meta['de_scaler']
                self.imp_fe_scaler = imp_meta['fe_scaler']
                self.imp_le = imp_meta['label_encoder']
                self.imp_conformal_lac = imp_meta.get('conformal_lac')
                self.imp_conformal_lac_mondrian = imp_meta.get('conformal_lac_mondrian')
                self.imp_conformal_aps = imp_meta.get('conformal_aps')
                self.imp_conformal_aps_mondrian = imp_meta.get('conformal_aps_mondrian')
                self.imp_anomaly_detector = imp_meta.get('anomaly_detector')
                log.info("SensorBrain: loaded Improved Dual-Channel CWRU 10-Class GRU+Attention (weights_only=True)")
            except SecurityError:
                raise
            except Exception as e:
                self._record_error("load_dual_gru", e)

        # Task 5.3: Optional Task-Aware Wavelet-GRU Denoising Gate (weights_only=True + .config.json)
        wgg_path = self.models_dir / 'wavelet_gru_gate.pt'
        if wgg_path.exists():
            try:
                from vectoguard.rl_denoiser import WaveletGRUDenoisingGate
                wgg_cfg_path = self.models_dir / 'wavelet_gru_gate.config.json'
                verify_checkpoint_sha256(wgg_cfg_path, models_root=self.models_dir)
                wgg_cfg_meta = _json.loads(wgg_cfg_path.read_text(encoding='utf-8'))
                wgg_state = safe_torch_load_weights_only(wgg_path, map_location=self.device, models_root=self.models_dir)
                wgg_cfg = wgg_cfg_meta.get('gate_config', {})
                self.wavelet_gru_gate = WaveletGRUDenoisingGate(**wgg_cfg).to(self.device)
                self.wavelet_gru_gate.load_state_dict(wgg_state)
                self.wavelet_gru_gate.eval()
                log.info("SensorBrain: loaded Task-Aware Wavelet-GRU Denoising Gate (weights_only=True)")
            except SecurityError:
                raise
            except Exception as e:
                self._record_error("load_wavelet_gru_gate", e)

        # Pakistani Grid-Resilient Wavelet-GRU Gate & Retrained Grid PPO (weights_only=True + .config.json)
        gwgg_path = self.models_dir / 'grid_wavelet_gru_gate.pt'
        if gwgg_path.exists():
            try:
                from vectoguard.rl_denoiser import GridAwareWaveletGRUGate
                gwgg_cfg_path = self.models_dir / 'grid_wavelet_gru_gate.config.json'
                verify_checkpoint_sha256(gwgg_cfg_path, models_root=self.models_dir)
                gwgg_cfg_meta = _json.loads(gwgg_cfg_path.read_text(encoding='utf-8'))
                gwgg_state = safe_torch_load_weights_only(gwgg_path, map_location=self.device, models_root=self.models_dir)
                gwgg_cfg = gwgg_cfg_meta.get('gate_config', {})
                self.grid_wavelet_gru_gate = GridAwareWaveletGRUGate(**gwgg_cfg).to(self.device)
                self.grid_wavelet_gru_gate.load_state_dict(gwgg_state)
                self.grid_wavelet_gru_gate.eval()
                log.info("SensorBrain: loaded Pakistani Grid-Aware Wavelet-GRU Gate (weights_only=True)")
            except SecurityError:
                raise
            except Exception as e:
                self._record_error("load_grid_wavelet_gru_gate", e)

        gppo_path = self.models_dir / 'rl_grid_ppo.zip'
        if gppo_path.exists():
            try:
                verify_checkpoint_sha256(gppo_path, models_root=self.models_dir)
                from stable_baselines3 import PPO
                self.grid_ppo_model = PPO.load(str(gppo_path), device='auto')
                log.info("SensorBrain: loaded Retrained Grid-Aware PPO Agent (SHA-256 verified)")
            except SecurityError:
                raise
            except Exception as e:
                self._record_error("load_grid_ppo", e)

        # Phase 11/12 Tier-1 Universal Multi-Dataset 3-Class Bundle (SHA-256 + RestrictedUnpickler)
        univ_path = self.models_dir / 'sensor_universal_multidataset.pkl'
        if univ_path.exists():
            try:
                self.univ_bundle = safe_pickle_load(univ_path, models_root=self.models_dir)
                # Ensure single-threaded edge inference (avoid joblib thread-pool overhead on 1-row packets)
                for _bk in ('models_benchmark_c1', 'models_full_dual', 'models_blind_view'):
                    for _est in self.univ_bundle.get(_bk, {}).values():
                        if hasattr(_est, 'n_jobs'):
                            _est.n_jobs = 1
                if 'label_encoder' in self.univ_bundle:
                    self.univ_class_names = list(self.univ_bundle['label_encoder'].classes_)
                log.info("SensorBrain: loaded Universal Multi-Dataset 3-Class bundle (SHA-256 verified)")
                # C-09 & Task 4.3: Load calibrated conformal classifiers (promoting Mondrian LAC as default)
                if 'conformal_lac' in self.univ_bundle:
                    self.univ_conformal_lac = self.univ_bundle['conformal_lac']
                    log.info("SensorBrain: loaded universal 3-class conformal LAC (n_cal=%d)",
                             len(self.univ_conformal_lac.cal_scores_))
                if 'conformal_lac_mondrian' in self.univ_bundle:
                    self.univ_conformal_lac_mondrian = self.univ_bundle['conformal_lac_mondrian']
                    log.info("SensorBrain: loaded universal 3-class Mondrian conformal LAC")
                if 'conformal_aps' in self.univ_bundle:
                    self.univ_conformal_aps = self.univ_bundle['conformal_aps']
                if 'conformal_aps_mondrian' in self.univ_bundle:
                    self.univ_conformal_aps_mondrian = self.univ_bundle['conformal_aps_mondrian']
            except SecurityError:
                raise
            except Exception as e:
                self._record_error("load_universal_bundle", e)

        self._loaded = True

    def _scale_channel_online(
        self,
        source_id: str,
        ch_idx: int,
        x_vec: np.ndarray,
        dataset_dom: str,
        hb_scaler,
        use_online_cal: bool,
        persist_to_disk: bool = True,
        rpm_bin: int = 0,
    ) -> tuple[np.ndarray, str, int, bool]:
        """
        Safeguards 1, 2, 3 + Field-Hardening Module 1 + Phase 3.1.2 Regime-Binned Baselines:
          - Keyed independently by (source_id, rpm_bin, ch_idx) so VFD speed/load transitions
            on the same machine isolate separate healthy baselines without false alarms.
          - Checks SQLite/JSON persistent registry on boot so power-cut restarts resume
            with zero warm-up (`LOCKED_PERSISTED` or `PROVISIONAL_CONTAMINATED`).
        """
        dom_arr = np.array([dataset_dom])
        if not use_online_cal:
            z = hb_scaler.transform(x_vec[np.newaxis, :], dom_arr)
            return z, "PRETRAINED", self.N_CAL, False

        rpm_b = int(rpm_bin)
        key = (source_id, rpm_b, int(ch_idx))
        persist_sid = f"{source_id}@rpm{rpm_b}" if rpm_b > 0 else source_id
        clip_b = float(getattr(hb_scaler, 'clip_bound', 15.0))

        # 1. Check in-RAM locked baseline
        if key in self.online_baseline_stats:
            med, iqr = self.online_baseline_stats[key]
            z_val = np.clip((x_vec - med) / iqr, -clip_b, clip_b)
            st_str = self.online_cal_status_map.get(key, "LOCKED_PERSISTED")
            is_contam = self.online_cal_contaminated.get(key, False)
            return z_val[np.newaxis, :], st_str, self.N_CAL, is_contam

        # 2. Check SQLite / JSON persistent registry on boot (before starting a new calibration buffer)
        if persist_to_disk and key not in self.online_cal_buffers:
            persisted = self.persistence.load_baseline(persist_sid, ch_idx)
            if persisted is not None and len(persisted.median) == len(x_vec):
                self.online_baseline_stats[key] = (persisted.median.copy(), persisted.iqr.copy())
                self.online_initial_baseline_stats[key] = (persisted.median.copy(), persisted.iqr.copy())
                self.online_cal_status_map[key] = persisted.calibration_status
                self.online_cal_contaminated[key] = persisted.is_contaminated
                z_val = np.clip((x_vec - persisted.median) / persisted.iqr, -clip_b, clip_b)
                return (
                    z_val[np.newaxis, :],
                    persisted.calibration_status,
                    self.N_CAL,
                    persisted.is_contaminated,
                )

        buf = self.online_cal_buffers.setdefault(key, [])
        buf.append(np.asarray(x_vec, dtype=np.float64).copy())
        cal_progress = len(buf)

        # Safeguard 2: While collecting Ticks 1..N_CAL, standardize using HealthyBaselineScaler prior
        z_prior = hb_scaler.transform(x_vec[np.newaxis, :], dom_arr)

        if cal_progress >= self.N_CAL:
            arr = np.vstack(buf)
            med = np.median(arr, axis=0)
            q75, q25 = np.percentile(arr, [75, 25], axis=0)
            raw_iqr = q75 - q25
            # Safeguard 1: Scale-aware floor + global/domain training prior blend
            _, prior_iqr = hb_scaler.stats_.get(
                dataset_dom, (hb_scaler.global_median_, hb_scaler.global_iqr_)
            )
            prior_floor = 0.25 * np.asarray(prior_iqr, dtype=np.float64)
            scale_floor = np.maximum(0.05 * np.abs(med), 1e-4)
            safe_iqr = np.maximum(raw_iqr, np.maximum(prior_floor, scale_floor))

            max_kurt = float(np.max(arr[:, 4])) if arr.shape[1] > 4 else 0.0
            max_env_kurt = float(np.max(arr[:, 15])) if arr.shape[1] > 15 else 0.0
            if persist_to_disk:
                saved = self.persistence.save_baseline(
                    source_id=persist_sid,
                    ch_idx=ch_idx,
                    dataset_domain=dataset_dom,
                    median=med,
                    iqr=safe_iqr,
                    max_kurtosis=max_kurt,
                    max_env_kurtosis=max_env_kurt,
                )
                st_locked = saved.calibration_status
                is_contam = saved.is_contaminated
            else:
                is_contam = (max_kurt > 8.0) or (max_env_kurt > 10.0)
                st_locked = "PROVISIONAL_CONTAMINATED" if is_contam else "LOCKED"

            self.online_baseline_stats[key] = (med.copy(), safe_iqr.copy())
            self.online_initial_baseline_stats[key] = (med.copy(), safe_iqr.copy())
            self.online_cal_status_map[key] = st_locked
            self.online_cal_contaminated[key] = is_contam

        return z_prior, "CALIBRATING", cal_progress, False

    def _maybe_update_online_ema(
        self,
        source_id: str,
        ch_idx: int,
        x_vec: np.ndarray,
        dataset_dom: str,
        hb_scaler,
        prob_normal: float,
        is_machine_idle: bool,
        momentum: float = 0.05,
        gated: bool = True,
        rpm_bin: int = 0,
    ) -> str:
        """
        Task 4.2 + Phase 3.1.2: Safeguard-Gated Online Test-Time EMA Feature Normalization
        scoped by regime-binned key `(source_id, rpm_bin, ch_idx)`.
        """
        key = (source_id, int(rpm_bin), int(ch_idx))
        if key not in self.online_baseline_stats:
            return "CALIBRATING"

        audit = self.online_ema_audit.setdefault(
            key, {'n_updates': 0, 'n_frozen': 0, 'last_gate_status': 'INIT'}
        )
        if is_machine_idle:
            audit['n_frozen'] += 1
            audit['last_gate_status'] = 'FROZEN_S2_IDLE'
            return 'FROZEN_S2_IDLE'

        x_arr = np.asarray(x_vec, dtype=np.float64).ravel()
        med, iqr = self.online_baseline_stats[key]
        init_med, init_iqr = self.online_initial_baseline_stats.get(key, (med, iqr))

        if gated:
            is_contam = self.online_cal_contaminated.get(key, False)
            cur_kurt = float(x_arr[4]) if len(x_arr) > 4 else 0.0
            cur_env_kurt = float(x_arr[15]) if len(x_arr) > 15 else 0.0
            if is_contam or (cur_kurt > 8.0) or (cur_env_kurt > 10.0):
                audit['n_frozen'] += 1
                audit['last_gate_status'] = 'FROZEN_S1_CONTAMINATION_OR_SPALL'
                return 'FROZEN_S1_CONTAMINATION_OR_SPALL'

            if float(prob_normal) < 0.70:
                audit['n_frozen'] += 1
                audit['last_gate_status'] = f'FROZEN_LOW_HEALTHY_CONF({prob_normal:.2f})'
                return str(audit['last_gate_status'])

            check_idx = [i for i in (0, 1, 4, 6, 15, 19, 20) if i < len(x_arr)]
            deg_z = float(np.median(np.abs(x_arr[check_idx] - init_med[check_idx]) / init_iqr[check_idx]))
            if deg_z > 2.5:
                audit['n_frozen'] += 1
                audit['last_gate_status'] = f'FROZEN_DEGRADATION_DRIFT(z={deg_z:.2f})'
                return str(audit['last_gate_status'])

        m = float(momentum)
        med_new = (1.0 - m) * med + m * x_arr
        iqr_inst = 2.0 * np.abs(x_arr - med_new)
        iqr_raw_new = (1.0 - m) * iqr + m * iqr_inst
        _, prior_iqr = hb_scaler.stats_.get(
            dataset_dom, (hb_scaler.global_median_, hb_scaler.global_iqr_)
        )
        prior_floor = 0.25 * np.asarray(prior_iqr, dtype=np.float64)
        scale_floor = np.maximum(0.05 * np.abs(med_new), 1e-4)
        safe_iqr_new = np.maximum(iqr_raw_new, np.maximum(prior_floor, scale_floor))

        self.online_baseline_stats[key] = (med_new, safe_iqr_new)
        audit['n_updates'] += 1
        audit['last_gate_status'] = 'UPDATED_EMA_HEALTHY' if gated else 'UPDATED_EMA_UNGATED'
        return str(audit['last_gate_status'])

    def _run_pakistani_grid_gate(
        self,
        packet: DataPacket,
        raw_signal: np.ndarray,
        fs: float,
        f_shaft_eff: float,
    ) -> tuple[int, str, np.ndarray, np.ndarray, np.ndarray]:
        """
        Step 3, 4 & Mandatory Constraint 1 & 5:
          Executes the Pakistani Grid-Resilient Gate upstream of Safeguards S1-S4.
          Maintains a 0.5-second stateful ring-buffer (`StatefulGridDSPRingBuffer`) with
          persistent `lfilter(..., zi=...)` states for 50 Hz and 100 Hz notch filtering.
        Returns (a_gate, gate_action_name, processed_signal, a_thresh, state_12d).
        """
        from vectoguard.rl_denoiser import (
            StatefulGridDSPRingBuffer,
            compute_grid_physics_state,
            decode_hybrid_ppo_action,
            apply_subband_dwt_threshold,
        )
        from vectoguard.grid_disturbance_sim import GATE_ACTION_NAMES

        source_id = packet.source_id
        f_grid_hz = float(packet.metadata.get('f_grid_hz', 50.0))
        rb = self.grid_ring_buffers.get(source_id)
        if (
            rb is None
            or getattr(rb, 'sample_rate', 0.0) != float(fs)
            or abs(getattr(rb, 'f_grid_hz', 50.0) - f_grid_hz) > 0.1
        ):
            rb = StatefulGridDSPRingBuffer(sample_rate=float(fs), buffer_seconds=0.5, f_grid_hz=f_grid_hz)
            self.grid_ring_buffers[source_id] = rb

        prev_f_sh = packet.metadata.get('prev_f_shaft', rb.prev_f_shaft)
        ticks_reb = int(packet.metadata.get('ticks_since_reboot', rb.ticks_since_reboot))
        coinc = float(packet.metadata.get('multi_node_coincidence', 0.05))

        state_12d = compute_grid_physics_state(
            window=raw_signal,
            sample_rate=fs,
            ring_buffer=rb,
            f_shaft_hz=f_shaft_eff,
            prev_f_shaft_hz=prev_f_sh,
            ticks_since_reboot=ticks_reb,
            multi_node_coincidence=coinc,
            f_grid_hz=f_grid_hz,
        )

        gate_mode = str(packet.metadata.get('grid_gate_mode', 'wavelet_gru_gate'))
        a_gate = 0
        a_thresh = np.zeros(4, dtype=np.float32)
        processed = raw_signal.copy()

        if gate_mode == 'grid_ppo' and self.grid_ppo_model is not None:
            raw_act, _ = self.grid_ppo_model.predict(state_12d, deterministic=True)
            a_gate, a_thresh = decode_hybrid_ppo_action(raw_act, n_subbands=4)
            if a_gate == 2:
                w_notched = rb.apply_stateful_notch_50_100(raw_signal, reject_ski_slope=True)
                processed = apply_subband_dwt_threshold(w_notched, a_thresh, wavelet='db4', level=3)
            elif a_gate == 3:
                processed = apply_subband_dwt_threshold(raw_signal, a_thresh, wavelet='db4', level=3)
        elif self.grid_wavelet_gru_gate is not None:
            self.grid_wavelet_gru_gate.eval()
            with torch.no_grad():
                x_t = torch.as_tensor(raw_signal[np.newaxis, :], dtype=torch.float32, device=self.device)
                s_t = torch.as_tensor(state_12d[np.newaxis, :], dtype=torch.float32, device=self.device)
                out_g = self.grid_wavelet_gru_gate(
                    x_t, s_t, sample_rate=fs, apply_notch_when_gated=True, h_prev=rb.gru_hidden_state
                )
                rb.gru_hidden_state = out_g.get('h_next')
                a_gate = int(out_g['a_gate'].item())
                a_thresh = out_g['a_thresh'][0].detach().cpu().numpy().astype(np.float32)
                # Physics-consistency check for sudden power-influx jolt / ATS switchover right after reboot/recovery
                if (
                    a_gate != 1
                    and float(state_12d[6]) <= 0.15   # ticks_since_reboot <= 3
                    and float(state_12d[9]) >= 0.65   # multi_node_coincidence >= 0.65
                ):
                    a_gate = 1
                elif (
                    a_gate == 3
                    and float(state_12d[1] + state_12d[2]) < 0.08  # no 50/100Hz grid hum
                    and float(state_12d[3]) < 0.31                 # Gaussian normal kurtosis (< 3.7)
                    and float(state_12d[5]) < 0.05                 # no ski-slope drift
                ):
                    a_gate = 0

                if a_gate == 2:
                    # Stateful ring-buffer 50/100 Hz IIR notch + differentiable db4 DWT soft thresholding
                    w_notched = rb.apply_stateful_notch_50_100(raw_signal, reject_ski_slope=True)
                    if bool(packet.metadata.get('use_wavelet_gru_gate', False)):
                        x_n_t = torch.as_tensor(w_notched[np.newaxis, :], dtype=torch.float32, device=self.device)
                        out_n = self.grid_wavelet_gru_gate(x_n_t, s_t, sample_rate=fs, apply_notch_when_gated=False)
                        processed = out_n['x_denoised'][0].detach().cpu().numpy().astype(np.float64)
                    else:
                        processed = w_notched.astype(np.float64)
                elif a_gate == 3 and bool(packet.metadata.get('use_wavelet_gru_gate', False)):
                    processed = out_g['x_denoised'][0].detach().cpu().numpy().astype(np.float64)
                else:
                    processed = raw_signal.copy()

        rb.ticks_since_reboot = 0 if a_gate == 1 else min(rb.ticks_since_reboot + 1, 100)
        return a_gate, GATE_ACTION_NAMES.get(a_gate, 'NORMAL_PASS'), processed, a_thresh, state_12d

    def _process_universal_3class(self, packet: DataPacket, t0: float) -> DetectionResult:
        """Tier-1 Universal Multi-Dataset 3-Class inference + Industrial Modules 1–4."""
        from vectoguard.sensor_pipeline import (
            extract_universal_features, confidence_gated_feature_pool,
            detect_sensor_signal_ood, SAMPLE_RATE,
        )
        from vectoguard.kinematics import (
            estimate_shaft_freq_and_idle, resolve_bearing_spec,
            compute_rpm_bin, estimate_intra_window_rpm_slew,
        )
        from vectoguard.iso_diagnostics import evaluate_iso_20816_and_harmonics, DEFAULT_ISO_CLASS

        raw_ch1 = np.asarray(packet.values, dtype=np.float64).ravel()
        source_id = packet.source_id
        stage_name = packet.metadata.get('stage_name', None)
        ch2_stage_name = packet.metadata.get('ch2_stage_name', None)
        stage_source_id = f"{source_id}::{stage_name}" if stage_name else source_id
        reg_ch1 = self.stage_registry.get((source_id, str(stage_name)), {}) if stage_name else {}
        reg_ch2 = self.stage_registry.get((source_id, str(ch2_stage_name)), {}) if ch2_stage_name else {}

        fs = float(packet.metadata.get('sample_rate', SAMPLE_RATE))
        gear_ratio_ch1 = float(packet.metadata.get('gear_ratio', reg_ch1.get('gear_ratio', 1.0)))
        f_shaft_base = float(packet.metadata.get('f_shaft', 25.0))
        if 'f_shaft_stage' in packet.metadata and packet.metadata['f_shaft_stage'] is not None:
            f_shaft_nom = float(packet.metadata['f_shaft_stage'])
        elif reg_ch1.get('f_shaft') is not None:
            f_shaft_nom = float(reg_ch1['f_shaft'])
        else:
            f_shaft_nom = f_shaft_base / max(gear_ratio_ch1, 1e-6)

        dataset_dom = str(packet.metadata.get('dataset', 'CWRU'))
        enable_dual = bool(packet.metadata.get('enable_dual_channel', True))

        # Gear-mesh frequency (Hz) for gearbox stages (explicit or derived from tooth count * f_shaft_stage)
        gmf_ch1 = packet.metadata.get('gear_mesh_hz', reg_ch1.get('gear_mesh_hz', None))
        teeth_ch1 = packet.metadata.get('gear_tooth_count', reg_ch1.get('gear_tooth_count', None))
        if gmf_ch1 is None and teeth_ch1 is not None and int(teeth_ch1) > 0:
            gmf_ch1 = float(f_shaft_nom) * int(teeth_ch1)
        gmf_ch1 = float(gmf_ch1) if gmf_ch1 is not None else None
        is_gearbox_stage = bool(
            (abs(gear_ratio_ch1 - 1.0) > 1e-3)
            or (gmf_ch1 is not None and gmf_ch1 > 0.0)
            or str(packet.metadata.get('stage_type', '')).lower() == 'gearbox'
        )

        # Phase 2.4 & 3.1: Default use_online_calibration=True for unseen domains or non-1:1 gearbox stages
        hb_sc_check = self.univ_bundle.get('healthy_baseline_scaler_ch1', None) if self.univ_bundle else None
        is_unseen_dom = (hb_sc_check is not None) and (dataset_dom not in getattr(hb_sc_check, 'stats_', {}))
        raw_use_online = packet.metadata.get('use_online_calibration', None)
        use_online_cal = bool(is_unseen_dom or is_gearbox_stage) if raw_use_online is None else bool(raw_use_online)
        persist_cal = bool(packet.metadata.get('persist_calibration', True))
        auto_track_rpm = bool(packet.metadata.get('auto_track_rpm', False))
        vfd_mode = bool(packet.metadata.get('vfd_mode', False))
        search_tol = float(packet.metadata.get('rpm_search_tol', 0.15))
        min_speed_frac = float(packet.metadata.get('min_speed_frac', 0.20))
        max_speed_frac = float(packet.metadata.get('max_speed_frac', 1.50))
        min_running_rms = float(packet.metadata.get('min_running_rms', 1e-3))
        rpm_bin_width = float(packet.metadata.get('rpm_bin_width_hz', 3.0))
        iso_class = str(packet.metadata.get('iso_class', DEFAULT_ISO_CLASS))
        is_calibrated_accel = bool(packet.metadata.get('is_calibrated_accel', True))
        bearing_preset = packet.metadata.get('bearing_preset', reg_ch1.get('bearing_preset', None))
        custom_n_rollers = packet.metadata.get('custom_n_rollers', reg_ch1.get('custom_n_rollers', None))
        raw_ch2 = packet.metadata.get('ch2_values', None)
        ch2_baseband = bool(
            packet.metadata.get(
                'ch2_is_baseband',
                reg_ch2.get('is_baseband_demodulated', dataset_dom == 'Paderborn'),
            )
        )

        # Phase 1.1 Safety Gate: Reject short or non-finite (NaN/Inf) sensor packets immediately
        ch2_invalid = False
        if raw_ch2 is not None:
            raw_ch2_chk = np.asarray(raw_ch2, dtype=np.float64).ravel()
            if raw_ch2_chk.size > 0 and not np.all(np.isfinite(raw_ch2_chk)):
                ch2_invalid = True
        if raw_ch1.size < 256 or not np.all(np.isfinite(raw_ch1)) or ch2_invalid:
            latency = (time.perf_counter() - t0) * 1000
            return DetectionResult(
                source_id=source_id,
                domain='sensor',
                timestamp=packet.timestamp,
                score=0.0,
                p_value=1.0,
                is_anomaly=False,
                severity='SENSOR_FAULT_INVALID_DATA',
                is_buffering=False,
                features={
                    'probs': [],
                    'class_names': self.univ_class_names,
                    'fault_prob': 0.0,
                    'nc_score': 0.0,
                    'dataset': dataset_dom,
                    'invalid_reason': 'NON_FINITE_OR_SHORT_SIGNAL',
                    'n_samples': int(raw_ch1.size),
                    'ch2_invalid': ch2_invalid,
                },
                explanation=f"[{dataset_dom} | SENSOR_FAULT_INVALID_DATA] Packet rejected (size={raw_ch1.size}, finite={bool(np.all(np.isfinite(raw_ch1)))}, ch2_invalid={ch2_invalid}).",
                processing_latency_ms=latency,
                prediction_set=['SENSOR_FAULT_INVALID_DATA'],
                predicted_class='SENSOR_FAULT_INVALID_DATA',
            )

        # Field-Hardening Safeguard 2 + Phase 3.2 VFD Variable-Speed Tracking
        f_shaft_eff, is_idle, rpm_reason = estimate_shaft_freq_and_idle(
            raw_ch1,
            fs=fs,
            f_shaft_nominal=f_shaft_nom,
            auto_track_rpm=bool(auto_track_rpm or vfd_mode),
            min_running_rms=min_running_rms,
            search_tol=search_tol,
            vfd_mode=vfd_mode,
            min_speed_frac=min_speed_frac,
            max_speed_frac=max_speed_frac,
        )
        bearing_spec = resolve_bearing_spec(bearing_preset=bearing_preset, custom_n_rollers=custom_n_rollers)
        rpm_bin_ch1 = compute_rpm_bin(f_shaft_eff if not is_idle else f_shaft_nom, bin_width_hz=rpm_bin_width)

        # Mandatory Constraint 5: Execute Pakistani Grid-Resilient Gate upstream of Safeguards S1-S4
        use_grid_gate = bool(packet.metadata.get('use_grid_gate', False))
        grid_a_gate = 0
        grid_action_name = "BYPASSED"
        grid_thresh = np.zeros(4, dtype=np.float32)
        grid_state_12d = np.zeros(12, dtype=np.float32)
        if use_grid_gate and not is_idle:
            grid_a_gate, grid_action_name, raw_ch1_gated, grid_thresh, grid_state_12d = self._run_pakistani_grid_gate(
                packet, raw_ch1, fs, f_shaft_eff
            )
            if grid_a_gate == 1:
                # HOLD_GRID_TRANSIENT: freeze RUL countdown, freeze EMA baseline updates, suppress false fault alerts
                rul_st = self.rul_tracker.update(
                    source_id=source_id,
                    logical_ts=packet.timestamp,
                    z_stem=None,
                    fault_prob=0.0,
                    is_calibrating=False,
                    is_machine_idle=True,
                )
                latency = (time.perf_counter() - t0) * 1000
                return DetectionResult(
                    source_id=source_id,
                    domain='sensor',
                    timestamp=packet.timestamp,
                    score=0.0,
                    p_value=1.0,
                    is_anomaly=False,
                    severity='PROVISIONAL_GRID_TRANSIENT',
                    is_buffering=False,
                    features={
                        'probs': [0.0, 1.0, 0.0],
                        'class_names': self.univ_class_names,
                        'fault_prob': 0.0,
                        'nc_score': 0.0,
                        'grid_gate_action_id': 1,
                        'grid_gate_action': 'HOLD_GRID_TRANSIENT',
                        'grid_state_12d': grid_state_12d.tolist(),
                        'calibration_status': 'FROZEN_GRID_TRANSIENT',
                        'ema_gate_status': 'FROZEN_GRID_TRANSIENT',
                        'health_index_pct': rul_st.health_index_pct,
                        'rul_display': 'Paused (Grid Transient Hold)',
                        'trend_regime': 'PROVISIONAL_GRID_TRANSIENT',
                        'denoised': raw_ch1,
                        'rl_params': grid_thresh.tolist(),
                    },
                    explanation=f"[{dataset_dom} | PROVISIONAL_GRID_TRANSIENT] Pakistani grid transient suppressed; RUL & EMA frozen.",
                    processing_latency_ms=latency,
                    prediction_set=['Normal'],
                    predicted_class='Normal',
                )
            elif grid_a_gate in (2, 3):
                raw_ch1 = raw_ch1_gated

        if is_idle:
            rul_st = self.rul_tracker.update(
                source_id=source_id,
                logical_ts=packet.timestamp,
                z_stem=None,
                fault_prob=0.0,
                is_calibrating=False,
                is_machine_idle=True,
            )
            latency = (time.perf_counter() - t0) * 1000
            return DetectionResult(
                source_id=source_id,
                domain='sensor',
                timestamp=packet.timestamp,
                score=0.0,
                p_value=1.0,
                is_anomaly=False,
                severity='MACHINE_IDLE',
                is_buffering=False,
                features={
                    'probs': [0.0, 1.0, 0.0],
                    'class_names': self.univ_class_names,
                    'fault_prob': 0.0,
                    'nc_score': 0.0,
                    'channel_alpha_1': 1.0,
                    'enable_dual_channel': enable_dual,
                    'has_ch2': False,
                    'dataset': dataset_dom,
                    'is_machine_idle': True,
                    'rpm_status': rpm_reason,
                    'estimated_f_shaft_hz': f_shaft_eff,
                    'estimated_rpm': round(f_shaft_eff * 60.0, 1),
                    'bearing_spec_name': bearing_spec.name,
                    'bpfo_order': round(bearing_spec.bpfo_order, 2),
                    'bpfi_order': round(bearing_spec.bpfi_order, 2),
                    'calibration_status': 'MACHINE_IDLE',
                    'calibration_status_ch2': 'MACHINE_IDLE',
                    'is_calibration_contaminated': False,
                    'calibration_ticks': len(self.online_cal_buffers.get((stage_source_id, rpm_bin_ch1, 1), [])),
                    'calibration_ticks_ch2': len(self.online_cal_buffers.get((stage_source_id, rpm_bin_ch1, 2), [])),
                    'calibration_needed': self.N_CAL,
                    'v_rms_mms': 0.0,
                    'iso_zone': 'A',
                    'iso_zone_label': 'Zone A (Machine Idle)',
                    'e_1x_ratio': 0.0,
                    'e_2x_ratio': 0.0,
                    'e_3x_5x_ratio': 0.0,
                    'mechanical_cause': 'Machine Idle / Coasting',
                    'maintenance_action': 'Calibration & RUL paused while motor is stopped.',
                    'health_index_pct': rul_st.health_index_pct,
                    'degradation_index': rul_st.degradation_index,
                    'theil_sen_slope': rul_st.theil_sen_slope,
                    'ttc_seconds': rul_st.ttc_seconds,
                    'rul_display': rul_st.rul_display,
                    'trend_regime': rul_st.trend_regime,
                    'denoised': raw_ch1,
                    'rl_params': [0.0, 0.0, 0.0, 0.0],
                },
                explanation=f"[{dataset_dom} | MACHINE_IDLE] {rpm_reason}. Calibration & alarms frozen.",
                processing_latency_ms=latency,
                prediction_set=['Normal'],
                predicted_class='Normal',
            )

        # Phase 1.3 Signal-Level OOD Gate: block pure tones & pure AWGN before bearing spall inference
        is_ood_sig, ood_reason, ood_metrics = detect_sensor_signal_ood(
            raw_ch1, fs=fs, f_shaft=f_shaft_eff, mode='universal', dataset_dom=dataset_dom
        )
        if is_ood_sig:
            rul_st = self.rul_tracker.update(
                source_id=source_id,
                logical_ts=packet.timestamp,
                z_stem=None,
                fault_prob=0.0,
                is_calibrating=False,
                is_machine_idle=True,
            )
            latency = (time.perf_counter() - t0) * 1000
            return DetectionResult(
                source_id=source_id,
                domain='sensor',
                timestamp=packet.timestamp,
                score=0.0,
                p_value=1.0,
                is_anomaly=False,
                severity='OOD_ABSTAIN_INSPECT',
                is_buffering=False,
                features={
                    'probs': [],
                    'class_names': self.univ_class_names,
                    'fault_prob': 0.0,
                    'nc_score': 0.0,
                    'dataset': dataset_dom,
                    'ood_reason': ood_reason,
                    'ood_metrics': ood_metrics,
                    'health_index_pct': rul_st.health_index_pct,
                    'rul_display': 'Paused (OOD Non-Bearing Signal)',
                    'trend_regime': 'OOD_ABSTAIN_INSPECT',
                    'denoised': raw_ch1,
                },
                explanation=f"[{dataset_dom} | OOD_ABSTAIN_INSPECT] Signal rejected by physics OOD gate ({ood_reason}: {ood_metrics}).",
                processing_latency_ms=latency,
                prediction_set=['OOD_ABSTAIN_INSPECT'],
                predicted_class='OOD_ABSTAIN_INSPECT',
            )

        # Stage 1 & 2: Shared Single-Channel Stem (26 or 71 Physics-Guided features) + HealthyBaselineScaler / Online Scaler
        from vectoguard.sensor_pipeline import extract_physics_guided_features
        from vectoguard.conformal import compute_drift_adjusted_alpha

        hb_sc1 = self.univ_bundle['healthy_baseline_scaler_ch1']
        hb_sc2 = self.univ_bundle['healthy_baseline_scaler_ch2']
        dom_arr = np.array([dataset_dom])
        n_bundle_feats = len(self.univ_bundle.get('feature_names', []))
        use_physics_v2 = (n_bundle_feats == 71)

        # Phase 3.2.2: Conditional angular resampling (`track_variable_rpm`) when intra-window RPM slew exceeds threshold
        track_var_meta = packet.metadata.get('track_variable_rpm', 'auto')
        rpm_slew_thresh = float(packet.metadata.get('rpm_slew_threshold', 0.015))
        rpm_slew_val = 0.0
        if track_var_meta is True:
            track_var_ch1 = True
        elif track_var_meta is False:
            track_var_ch1 = False
        else:
            if auto_track_rpm or vfd_mode:
                rpm_slew_val = estimate_intra_window_rpm_slew(
                    raw_ch1, fs, f_shaft_eff, min_speed_frac=min_speed_frac, max_speed_frac=max_speed_frac
                )
                track_var_ch1 = bool(rpm_slew_val >= rpm_slew_thresh)
            else:
                track_var_ch1 = False

        if use_physics_v2:
            x1 = extract_physics_guided_features(
                raw_ch1, fs, f_shaft=f_shaft_eff, is_baseband_demodulated=False,
                bearing_spec=bearing_spec, track_variable_rpm=track_var_ch1,
                gear_mesh_hz=gmf_ch1,
            )
        else:
            x1 = extract_universal_features(
                raw_ch1, fs, f_shaft=f_shaft_eff, is_baseband_demodulated=False, bearing_spec=bearing_spec
            )
        z1, cal_status_ch1, cal_ticks_ch1, is_contam_ch1 = self._scale_channel_online(
            stage_source_id, 1, x1, dataset_dom, hb_sc1, use_online_cal,
            persist_to_disk=persist_cal, rpm_bin=rpm_bin_ch1,
        )

        # Phase 3.1.1: Independent per-stage kinematics (f_shaft_ch2, bearing_spec_ch2, gmf_ch2) for Channel 2
        has_ch2 = (raw_ch2 is not None) and (len(raw_ch2) >= 512)
        cal_status_ch2 = "NA"
        cal_ticks_ch2 = 0
        is_contam_ch2 = False
        f_shaft_ch2 = f_shaft_eff
        bearing_spec_ch2 = bearing_spec
        rpm_bin_ch2 = rpm_bin_ch1
        ch2_source_id = f"{source_id}::{ch2_stage_name}" if ch2_stage_name else stage_source_id
        if has_ch2:
            raw_ch2_arr = np.asarray(raw_ch2, dtype=np.float64).ravel()
            gear_ratio_ch2 = float(packet.metadata.get('ch2_gear_ratio', reg_ch2.get('gear_ratio', gear_ratio_ch1)))
            if 'ch2_f_shaft' in packet.metadata and packet.metadata['ch2_f_shaft'] is not None:
                f_shaft_ch2 = float(packet.metadata['ch2_f_shaft'])
            elif reg_ch2.get('f_shaft') is not None:
                f_shaft_ch2 = float(reg_ch2['f_shaft'])
            elif abs(gear_ratio_ch2 - gear_ratio_ch1) > 1e-3:
                f_shaft_ch2 = f_shaft_base / max(gear_ratio_ch2, 1e-6)
            else:
                f_shaft_ch2 = f_shaft_eff

            bp_ch2 = packet.metadata.get('ch2_bearing_preset', reg_ch2.get('bearing_preset', bearing_preset))
            nr_ch2 = packet.metadata.get('ch2_custom_n_rollers', reg_ch2.get('custom_n_rollers', custom_n_rollers))
            bearing_spec_ch2 = resolve_bearing_spec(bearing_preset=bp_ch2, custom_n_rollers=nr_ch2)

            gmf_ch2 = packet.metadata.get('ch2_gear_mesh_hz', reg_ch2.get('gear_mesh_hz', None))
            teeth_ch2 = packet.metadata.get('ch2_gear_tooth_count', reg_ch2.get('gear_tooth_count', None))
            if gmf_ch2 is None and teeth_ch2 is not None and int(teeth_ch2) > 0:
                gmf_ch2 = float(f_shaft_ch2) * int(teeth_ch2)
            gmf_ch2 = float(gmf_ch2) if gmf_ch2 is not None else None
            rpm_bin_ch2 = compute_rpm_bin(f_shaft_ch2, bin_width_hz=rpm_bin_width)

            if use_physics_v2:
                x2 = extract_physics_guided_features(
                    raw_ch2_arr, fs, f_shaft=f_shaft_ch2, is_baseband_demodulated=ch2_baseband,
                    bearing_spec=bearing_spec_ch2, track_variable_rpm=track_var_ch1,
                    gear_mesh_hz=gmf_ch2,
                )
            else:
                x2 = extract_universal_features(
                    raw_ch2_arr, fs, f_shaft=f_shaft_ch2, is_baseband_demodulated=ch2_baseband,
                    bearing_spec=bearing_spec_ch2,
                )
            z2, cal_status_ch2, cal_ticks_ch2, is_contam_ch2 = self._scale_channel_online(
                ch2_source_id, 2, x2, dataset_dom, hb_sc2, use_online_cal,
                persist_to_disk=persist_cal, rpm_bin=rpm_bin_ch2,
            )
        else:
            z2 = z1.copy()

        # Optional Subspace CORAL alignment if stored in bundle and enabled
        use_coral = bool(packet.metadata.get('use_coral', True))
        coral_map = self.univ_bundle.get('coral_aligners_by_domain', {})
        if use_coral and dataset_dom in coral_map and coral_map[dataset_dom] is not None:
            aligner_dom = coral_map[dataset_dom]
            z1 = aligner_dom.transform(z1)
            z2 = aligner_dom.transform(z2)

        # Stage 3: Modality-Safe Confidence-Gated Pooling
        z_pool, alpha_arr = confidence_gated_feature_pool(
            z1, z2, np.array([has_ch2]), dom_arr, enable_dual_channel=enable_dual
        )
        alpha_1 = float(alpha_arr[0])

        w_hgb, w_rf, w_et = self.univ_bundle.get('weights', (0.40, 0.35, 0.25))

        def _fast_est_proba(est, X_in: np.ndarray) -> np.ndarray:
            """Exact low-latency edge inference bypassing per-tree joblib/OpenMP thread-pool overhead on small batches."""
            if hasattr(est, 'estimators_') and isinstance(est.estimators_, list) and len(est.estimators_) > 0 and hasattr(est.estimators_[0], 'tree_'):
                X32 = np.ascontiguousarray(X_in, dtype=np.float32)
                n_est = len(est.estimators_)
                acc = None
                for tree_est in est.estimators_:
                    p_t = tree_est.tree_.predict(X32)
                    s_t = p_t.sum(axis=-1, keepdims=True)
                    p_t = np.divide(p_t, np.where(s_t > 0.0, s_t, 1.0))
                    acc = p_t.astype(np.float64) if acc is None else (acc + p_t)
                return acc / float(n_est)
            if (
                hasattr(est, '_predictors')
                and hasattr(est, '_baseline_prediction')
                and hasattr(est, '_bin_mapper')
                and X_in.shape[0] <= 8
            ):
                try:
                    X64 = np.ascontiguousarray(X_in, dtype=np.float64)
                    n_samples = X64.shape[0]
                    n_trees_per_iter = len(est._predictors[0])
                    raw = np.zeros((n_samples, n_trees_per_iter), dtype=np.float64)
                    raw += est._baseline_prediction
                    known_cat, f_idx_map = getattr(est, '_vg_cat_bitsets', (None, None))
                    if known_cat is None:
                        known_cat, f_idx_map = est._bin_mapper.make_known_categories_bitsets()
                        est._vg_cat_bitsets = (known_cat, f_idx_map)
                    for predictors_of_iter in est._predictors:
                        for k_c, pred_tree in enumerate(predictors_of_iter):
                            raw[:, k_c] += pred_tree.predict(X64, known_cat, f_idx_map, 1)
                    if n_trees_per_iter == 1:
                        p1 = 1.0 / (1.0 + np.exp(-np.clip(raw[:, 0], -50.0, 50.0)))
                        return np.column_stack([1.0 - p1, p1])
                    raw_shift = raw - np.max(raw, axis=1, keepdims=True)
                    ex = np.exp(raw_shift)
                    return ex / np.sum(ex, axis=1, keepdims=True)
                except Exception as exc:
                    self._record_error("fast_hgb_fallback", exc)
            return est.predict_proba(X_in)

        def _ens_proba_batch(m_dict, X_in: np.ndarray) -> np.ndarray:
            return (
                w_hgb * _fast_est_proba(m_dict['hgb'], X_in)
                + w_rf * _fast_est_proba(m_dict['rf'], X_in)
                + w_et * _fast_est_proba(m_dict['et'], X_in)
            )

        if not enable_dual:
            m_c1 = self.univ_bundle['models_benchmark_c1']
            probs_raw = _ens_proba_batch(m_c1, z1)[0]
        else:
            m_dual = self.univ_bundle['models_full_dual']
            if (not has_ch2) or dataset_dom in ('MFPT', 'Paderborn'):
                probs_raw = _ens_proba_batch(m_dual, z_pool)[0]
            else:
                # Single batched call for (z_pool, z1, z2) — exact same probabilities, 3x faster
                p_batch = _ens_proba_batch(m_dual, np.vstack([z_pool, z1, z2]))
                p_pool, p1, p2 = p_batch[0], p_batch[1], p_batch[2]
                K = len(p1)
                h1 = -float(np.sum(p1 * np.log(p1 + 1e-12)) / np.log(K))
                h2 = -float(np.sum(p2 * np.log(p2 + 1e-12)) / np.log(K))
                w1 = np.exp(-3.5 * h1)
                w2 = np.exp(-3.5 * h2)
                alpha_1 = float(w1 / (w1 + w2))
                p_late = (w1 * p1 + w2 * p2) / (w1 + w2)
                probs_raw = 0.55 * p_pool + 0.45 * p_late

        # Optional Multi-View Blend with Dimensionless / Blind-Order Specialist View (Task 6.2)
        if 'models_blind_view' in self.univ_bundle and 'blind_view_indices' in self.univ_bundle:
            bv_idx = self.univ_bundle['blind_view_indices']
            w_bv = float(self.univ_bundle.get('blind_view_weight', 0.30))
            X_bv = z1[:, bv_idx] if not enable_dual else z_pool[:, bv_idx]
            p_bv = _ens_proba_batch(self.univ_bundle['models_blind_view'], X_bv)[0]
            probs_raw = (1.0 - w_bv) * probs_raw + w_bv * p_bv

        # Stage 4: Causal Recording-Level EMA Smoothing (partitioned by stage, rpm_bin, and calibration state)
        gamma = float(packet.metadata.get('ema_gamma', 0.65 if enable_dual else 0.60))
        ema_bucket = "CALIBRATING" if cal_status_ch1 == "CALIBRATING" else "LOCKED"
        ema_key = (stage_source_id, rpm_bin_ch1, enable_dual, ema_bucket)
        if ema_key not in self.univ_ema_state:
            probs = probs_raw.copy()
        else:
            probs = gamma * self.univ_ema_state[ema_key] + (1.0 - gamma) * probs_raw
            probs = probs / (np.sum(probs) + 1e-12)
        self.univ_ema_state[ema_key] = probs.copy()

        # Phase 2.4: Post-hoc probability calibration (fitted on val split prior to conformal)
        prob_calibrator = self.univ_bundle.get('prob_calibrator', None)
        if prob_calibrator is not None:
            probs = prob_calibrator.transform(probs)

        c_names = self.univ_class_names
        norm_idx = c_names.index('Normal') if 'Normal' in c_names else 1
        fault_prob = 1.0 - float(probs[norm_idx])

        # Phase 2.4: Cost-sensitive decision threshold (targeting >=95% Fault Recall at <=2% FPR)
        tau_fault = self.univ_bundle.get('optimal_fault_threshold', None)
        if tau_fault is not None and packet.metadata.get('use_cost_sensitive_threshold', True):
            if fault_prob >= float(tau_fault):
                fault_probs_only = probs.copy()
                fault_probs_only[norm_idx] = -1.0
                pred_idx = int(np.argmax(fault_probs_only))
            else:
                pred_idx = norm_idx
        else:
            pred_idx = int(np.argmax(probs))
        pred_class = c_names[pred_idx]
        nc_score = 1.0 - float(np.max(probs))
        anomaly_score = max(fault_prob, nc_score)

        # C-09, Task 4.3 & Task 6.1: Mondrian class-conditional conformal with label-free drift-adjusted alpha
        base_alpha_u = float(packet.metadata.get('conformal_alpha', 0.10))
        use_adapt_alpha = bool(packet.metadata.get('use_adaptive_conformal', True))
        beta_drift_u = float(packet.metadata.get('conformal_drift_beta', 0.35))
        explicit_drift = packet.metadata.get('iqr_drift_override', None)
        drift_input = explicit_drift if explicit_drift is not None else z_pool[0, :26]
        if use_adapt_alpha:
            alpha_eff_u, iqr_drift_u = compute_drift_adjusted_alpha(
                drift_input, alpha_0=base_alpha_u, beta=beta_drift_u
            )
        else:
            _, iqr_drift_u = compute_drift_adjusted_alpha(drift_input, alpha_0=base_alpha_u, beta=beta_drift_u)
            alpha_eff_u = base_alpha_u

        active_univ_conf = self.univ_conformal_lac_mondrian or self.univ_conformal_lac
        drift_warning_u = bool(iqr_drift_u > 3.5)
        if active_univ_conf is not None:
            # Phase 1.2 Fix: p_value tests H0: y == Normal (pv_matrix[0, norm_idx])
            # so catastrophic bearing faults properly escalate to CRITICAL (p_value <= 0.01)
            pv_matrix = active_univ_conf.p_values(probs[np.newaxis, :])  # (1, K)
            p_value = float(pv_matrix[0, norm_idx])
            p_value_pred_class = float(pv_matrix[0, pred_idx])
            # C-13 & Task 6.1: Conformal prediction set with bounded drift-adjusted alpha_eff and strict top-1 guarantee
            set_mask = active_univ_conf.predict_sets(probs[np.newaxis, :], alpha=alpha_eff_u, include_top1=True)
            prediction_set = [c_names[i] for i in range(len(c_names)) if set_mask[0, i]]
            if pred_class not in prediction_set:
                prediction_set.insert(0, pred_class)
        else:
            # Fallback: heuristic p-values testing H0: y == Normal
            p_value = float(probs[norm_idx])
            p_value_pred_class = float(probs[pred_idx])
            prediction_set = [c_names[i] for i in range(len(c_names)) if probs[i] >= alpha_eff_u]
            if pred_class not in prediction_set:
                prediction_set.insert(0, pred_class)

        # Phase 1.3 Post-Model Feature-Space OOD Abstention: extreme shift + low confidence
        post_ood_abstain = (
            cal_status_ch1 != "CALIBRATING"
            and iqr_drift_u > 5.5
            and float(np.max(probs)) < 0.65
        )

        # Task 4.2: Safeguard-Gated Test-Time EMA Feature Normalization (momentum = 0.05)
        use_ema_adapt = bool(packet.metadata.get('use_ema_adaptation', True))
        ema_momentum = float(packet.metadata.get('ema_baseline_momentum', 0.05))
        ema_gated = bool(packet.metadata.get('ema_safeguard_gated', True))
        ema_gate_status = "DISABLED"
        if use_online_cal and use_ema_adapt and cal_status_ch1 != "CALIBRATING" and not post_ood_abstain:
            prob_norm_val = float(probs[norm_idx])
            ema_gate_status = self._maybe_update_online_ema(
                source_id=stage_source_id,
                ch_idx=1,
                x_vec=x1,
                dataset_dom=dataset_dom,
                hb_scaler=hb_sc1,
                prob_normal=prob_norm_val,
                is_machine_idle=False,
                momentum=ema_momentum,
                gated=ema_gated,
                rpm_bin=rpm_bin_ch1,
            )
            if has_ch2:
                self._maybe_update_online_ema(
                    source_id=ch2_source_id,
                    ch_idx=2,
                    x_vec=x2,
                    dataset_dom=dataset_dom,
                    hb_scaler=hb_sc2,
                    prob_normal=prob_norm_val,
                    is_machine_idle=False,
                    momentum=ema_momentum,
                    gated=ema_gated,
                    rpm_bin=rpm_bin_ch2,
                )

        # Safeguard 2: Suppress false warm-up alarms during Ticks 1..N_CAL
        ood_post_reason = None
        if cal_status_ch1 == "CALIBRATING":
            is_anomaly = False
            severity = "CALIBRATING"
        elif post_ood_abstain:
            is_anomaly = False
            severity = 'OOD_ABSTAIN_INSPECT'
            pred_class = 'OOD_ABSTAIN_INSPECT'
            prediction_set = ['OOD_ABSTAIN_INSPECT']
            p_value = 1.0
            ood_post_reason = f"HIGH_FEATURE_DRIFT_LOW_CONF(iqr_drift={iqr_drift_u:.2f},max_prob={float(np.max(probs)):.3f})"
        else:
            is_anomaly = pred_class != 'Normal' or p_value <= 0.05
            severity = 'NORMAL'
            if is_anomaly:
                severity = 'CRITICAL' if p_value <= 0.01 else ('WARNING' if p_value <= 0.05 else 'ANOMALY')

        # Module 3: Strict Physical ISO 20816-3 Velocity RMS & Upstream Mechanical Harmonics
        iso_rep = evaluate_iso_20816_and_harmonics(
            raw_ch1,
            fs=fs,
            f_shaft=f_shaft_eff,
            iso_class=iso_class,
            predicted_bearing_class=pred_class,
            fault_prob=fault_prob,
            z_stem=z_pool[0],
            is_calibrated_accel=is_calibrated_accel,
        )

        # Module 4: Health Index & Dual-Gated Theil-Sen RUL Tracker
        rul_st = self.rul_tracker.update(
            source_id=stage_source_id,
            logical_ts=packet.timestamp,
            z_stem=z_pool[0],
            fault_prob=fault_prob,
            is_calibrating=(cal_status_ch1 == "CALIBRATING"),
            is_machine_idle=False,
        )

        # Update PLC interlock registers on severity/ISO transitions or >=5% Health Index step (avoids per-tick fsync thrash)
        plc_state_key = (severity, iso_rep.iso_zone, int(round(rul_st.health_index_pct / 5.0)) * 5)
        if plc_state_key != self._last_plc_state.get(source_id):
            self._last_plc_state[source_id] = plc_state_key
            self.persistence.update_plc_interlock(
                source_id=source_id,
                severity=severity,
                iso_zone=iso_rep.iso_zone,
                health_index_pct=rul_st.health_index_pct,
                mechanical_cause=iso_rep.mechanical_cause,
            )

        mode_tag = "Full Dual-Channel (C=2)" if (enable_dual and has_ch2) else "Benchmark Single-Channel (C=1)"
        cal_tag = f" | Cal: {cal_status_ch1} ({cal_ticks_ch1}/{self.N_CAL})" if use_online_cal else ""
        top_str = ', '.join(f"{c_names[i]}={probs[i]:.2f}" for i in np.argsort(probs)[::-1])
        explanation = (
            f"[{dataset_dom} | {mode_tag}{cal_tag}] Predicted: {pred_class} (p={p_value:.4f}, α₁={alpha_1:.2f}). "
            f"ISO: {iso_rep.iso_zone_label} ({iso_rep.v_rms_mms:.2f} mm/s). "
            f"Cause: {iso_rep.mechanical_cause}. HI={rul_st.health_index_pct:.1f}% ({rul_st.rul_display}). "
            f"Probs: [{top_str}]."
        )

        latency = (time.perf_counter() - t0) * 1000
        is_warmup = bool(packet.metadata.get('is_warmup', False))
        return DetectionResult(
            source_id=source_id, domain='sensor',
            timestamp=packet.timestamp, score=anomaly_score,
            p_value=p_value, is_anomaly=is_anomaly,
            severity=severity,
            is_buffering=is_warmup,
            features={
                'probs': probs.tolist(),
                'class_names': c_names,
                'fault_prob': fault_prob,
                'nc_score': nc_score,
                'channel_alpha_1': alpha_1,
                'enable_dual_channel': enable_dual,
                'has_ch2': has_ch2,
                'dataset': dataset_dom,
                'is_machine_idle': False,
                'rpm_status': rpm_reason,
                'estimated_f_shaft_hz': round(f_shaft_eff, 2),
                'estimated_rpm': round(f_shaft_eff * 60.0, 1),
                'bearing_spec_name': bearing_spec.name,
                'ch2_bearing_spec_name': bearing_spec_ch2.name,
                'ch2_f_shaft_hz': round(f_shaft_ch2, 2),
                'stage_name': stage_name,
                'rpm_bin_ch1': rpm_bin_ch1,
                'rpm_bin_ch2': rpm_bin_ch2,
                'gear_mesh_hz': gmf_ch1,
                'angular_resampling_active': bool(track_var_ch1),
                'rpm_slew_detected': round(rpm_slew_val, 4),
                'bpfo_order': round(bearing_spec.bpfo_order, 2),
                'bpfi_order': round(bearing_spec.bpfi_order, 2),
                'calibration_status': cal_status_ch1,
                'calibration_status_ch2': cal_status_ch2,
                'is_calibration_contaminated': bool(is_contam_ch1 or is_contam_ch2),
                'ema_gate_status': ema_gate_status,
                'effective_alpha': round(alpha_eff_u, 4),
                'iqr_drift': round(iqr_drift_u, 4),
                'drift_warning': drift_warning_u,
                'p_value_pred_class': round(p_value_pred_class, 4),
                'ood_reason': ood_post_reason,
                'grid_gate_action_id': int(grid_a_gate),
                'grid_gate_action': grid_action_name,
                'calibration_ticks': cal_ticks_ch1,
                'calibration_ticks_ch2': cal_ticks_ch2,
                'calibration_needed': self.N_CAL,
                'v_rms_mms': iso_rep.v_rms_mms,
                'raw_v_rms_mms': iso_rep.raw_v_rms_mms,
                'ai_blended_v_rms_mms': iso_rep.ai_blended_v_rms_mms,
                'iso_zone': iso_rep.iso_zone,
                'iso_zone_label': iso_rep.iso_zone_label,
                'iso_class_name': iso_rep.iso_class_name,
                'e_1x_ratio': iso_rep.e_1x_ratio,
                'e_2x_ratio': iso_rep.e_2x_ratio,
                'e_3x_5x_ratio': iso_rep.e_3x_5x_ratio,
                'mechanical_cause': iso_rep.mechanical_cause,
                'maintenance_action': iso_rep.maintenance_action,
                'health_index_pct': rul_st.health_index_pct,
                'degradation_index': rul_st.degradation_index,
                'theil_sen_slope': rul_st.theil_sen_slope,
                'ttc_seconds': rul_st.ttc_seconds,
                'rul_display': rul_st.rul_display,
                'trend_regime': rul_st.trend_regime,
                'denoised': raw_ch1,
                'rl_params': [0.0, 0.0, 0.0, gamma],
            },
            explanation=explanation,
            processing_latency_ms=latency,
            prediction_set=prediction_set,
            predicted_class=pred_class,
        )

    def process(self, packet: DataPacket) -> DetectionResult:
        t0 = time.perf_counter()
        if not self._loaded:
            self.load()

        sensor_mode = packet.metadata.get('sensor_mode', 'cwru_10class')
        if sensor_mode == 'universal_3class' and self.univ_bundle is not None:
            return self._process_universal_3class(packet, t0)

        from vectoguard.sensor_pipeline import (
            extract_time_features, extract_frequency_features,
            add_time_series_features, detect_sensor_signal_ood,
            AUGMENTED_FEATURES, SAMPLE_RATE,
        )

        raw_signal = np.asarray(packet.values, dtype=float).ravel()
        source_id = packet.source_id
        rl_params = np.zeros(4, dtype=np.float32)
        denoised = raw_signal

        # Task 5.1: Promote Improved Dual-Channel Z-Norm GRU+Attention as default 10-class model (with rollback flag)
        use_improved = bool(packet.metadata.get('use_improved_gru', True)) and (self.imp_de_model is not None)
        enable_dual = bool(packet.metadata.get('enable_dual_channel', True))
        raw_fe = packet.metadata.get('ch2_values', None)

        # Phase 1.1 Safety Gate: Reject short or non-finite (NaN/Inf) packets before any math or buffering
        fe_invalid = False
        if raw_fe is not None:
            fe_chk = np.asarray(raw_fe, dtype=float).ravel()
            if fe_chk.size > 0 and not np.all(np.isfinite(fe_chk)):
                fe_invalid = True
        if raw_signal.size < 256 or not np.all(np.isfinite(raw_signal)) or fe_invalid:
            return DetectionResult(
                source_id=source_id, domain='sensor',
                timestamp=packet.timestamp, score=0.0, p_value=1.0,
                is_anomaly=False, severity='SENSOR_FAULT_INVALID_DATA',
                is_buffering=False,
                features={
                    'rl_params': rl_params.tolist(),
                    'probs': [],
                    'class_names': self.class_names,
                    'fault_prob': 0.0,
                    'nc_score': 0.0,
                    'invalid_reason': 'NON_FINITE_OR_SHORT_SIGNAL',
                    'n_samples': int(raw_signal.size),
                    'fe_invalid': fe_invalid,
                },
                explanation=f"[SENSOR_FAULT_INVALID_DATA] Tier-2 rejected packet (size={raw_signal.size}, finite={bool(np.all(np.isfinite(raw_signal)))}, fe_invalid={fe_invalid}).",
                processing_latency_ms=(time.perf_counter() - t0) * 1000,
                prediction_set=['SENSOR_FAULT_INVALID_DATA'],
                predicted_class='SENSOR_FAULT_INVALID_DATA',
            )

        # Phase 1.1 Safeguard S2: Minimum Running Energy Gate (MACHINE_IDLE) in Tier-2 10-class mode
        ac_std_10c = float(np.std(raw_signal - np.mean(raw_signal)))
        min_rms_10c = float(packet.metadata.get('min_running_rms', 1e-3))
        if ac_std_10c < min_rms_10c:
            return DetectionResult(
                source_id=source_id, domain='sensor',
                timestamp=packet.timestamp, score=0.0, p_value=1.0,
                is_anomaly=False, severity='MACHINE_IDLE',
                is_buffering=False,
                features={
                    'rl_params': rl_params.tolist(),
                    'denoised': raw_signal,
                    'probs': [1.0 if c == 'Normal' else 0.0 for c in self.class_names],
                    'class_names': self.class_names,
                    'fault_prob': 0.0,
                    'nc_score': 0.0,
                    'is_machine_idle': True,
                    'ac_rms': ac_std_10c,
                },
                explanation=f"[MACHINE_IDLE] Tier-2 AC RMS ({ac_std_10c:.6f}) < threshold ({min_rms_10c}). Alarms frozen.",
                processing_latency_ms=(time.perf_counter() - t0) * 1000,
                prediction_set=['Normal'],
                predicted_class='Normal',
            )

        # Phase 1.3 Tier-2 Operating-Envelope & Signal OOD Gate (CWRU-trained ~1,772 RPM envelope)
        fs_10c_env = float(packet.metadata.get('sample_rate', SAMPLE_RATE))
        f_sh_10c_env = packet.metadata.get('f_shaft', None)
        ds_10c_env = packet.metadata.get('dataset', None)
        if not bool(packet.metadata.get('bypass_ood_gate', False)):
            is_ood_10c, ood_reason_10c, ood_metrics_10c = detect_sensor_signal_ood(
                raw_signal, fs=fs_10c_env, f_shaft=f_sh_10c_env, mode='cwru_10class', dataset_dom=ds_10c_env
            )
            if is_ood_10c:
                return DetectionResult(
                    source_id=source_id, domain='sensor',
                    timestamp=packet.timestamp, score=0.0, p_value=1.0,
                    is_anomaly=False, severity='OOD_UNSUPPORTED_MACHINE_OR_SIGNAL',
                    is_buffering=False,
                    features={
                        'rl_params': rl_params.tolist(),
                        'denoised': raw_signal,
                        'probs': [],
                        'class_names': self.class_names,
                        'fault_prob': 0.0,
                        'nc_score': 0.0,
                        'ood_reason': ood_reason_10c,
                        'ood_metrics': ood_metrics_10c,
                    },
                    explanation=f"[OOD_UNSUPPORTED_MACHINE_OR_SIGNAL] Tier-2 abstained ({ood_reason_10c}: {ood_metrics_10c}).",
                    processing_latency_ms=(time.perf_counter() - t0) * 1000,
                    prediction_set=['OOD_UNSUPPORTED_MACHINE_OR_SIGNAL'],
                    predicted_class='OOD_UNSUPPORTED_MACHINE_OR_SIGNAL',
                )

        # Step 1 (Task 5.2, 5.3 & Pakistani Grid Gate): Denoising & Grid Gate stage
        use_grid_gate_10c = bool(packet.metadata.get('use_grid_gate', False))
        grid_a_gate_10c = 0
        grid_action_10c = "BYPASSED"
        use_rl = bool(packet.metadata.get('use_rl', False)) and (self.rl_model is not None)
        use_wgg = bool(packet.metadata.get('use_wavelet_gru_gate', False)) and (self.wavelet_gru_gate is not None)
        denoiser_mode = 'none'

        if use_grid_gate_10c:
            fs_10c = float(packet.metadata.get('sample_rate', 48000.0))
            f_sh_10c = float(packet.metadata.get('f_shaft', 29.5))
            grid_a_gate_10c, grid_action_10c, denoised, rl_params, grid_st_10c = self._run_pakistani_grid_gate(
                packet, raw_signal, fs_10c, f_sh_10c
            )
            denoiser_mode = f"grid_gate:{grid_action_10c}"
            if grid_a_gate_10c == 1:
                rul_st_g = self.rul_tracker.update(
                    source_id=source_id, logical_ts=packet.timestamp,
                    z_stem=None, fault_prob=0.0, is_calibrating=False, is_machine_idle=True,
                )
                return DetectionResult(
                    source_id=source_id, domain='sensor',
                    timestamp=packet.timestamp, score=0.0, p_value=1.0,
                    is_anomaly=False, severity='PROVISIONAL_GRID_TRANSIENT',
                    is_buffering=False,
                    features={
                        'rl_params': rl_params.tolist(),
                        'denoised': denoised,
                        'probs': [1.0 if c == 'Normal' else 0.0 for c in self.class_names],
                        'class_names': self.class_names,
                        'fault_prob': 0.0,
                        'nc_score': 0.0,
                        'grid_gate_action_id': 1,
                        'grid_gate_action': 'HOLD_GRID_TRANSIENT',
                        'grid_state_12d': grid_st_10c.tolist(),
                        'rul_display': 'Paused (Grid Transient Hold)',
                        'health_index_pct': rul_st_g.health_index_pct,
                        'denoiser_mode': denoiser_mode,
                    },
                    explanation="[PROVISIONAL_GRID_TRANSIENT] Pakistani grid transient suppressed; RUL & EMA frozen.",
                    processing_latency_ms=(time.perf_counter() - t0) * 1000,
                    prediction_set=['Normal'],
                    predicted_class='Normal',
                )
        elif use_wgg:
            from vectoguard.rl_denoiser import apply_wavelet_gru_gate
            denoised, wgg_info = apply_wavelet_gru_gate(raw_signal, self.wavelet_gru_gate, device=self.device)
            rl_params = np.array([
                float(np.mean(wgg_info['lambdas'])),
                float(np.min(wgg_info['gains'])),
                float(np.max(wgg_info['gains'])),
                float(np.mean(wgg_info['alpha_bypass'])),
            ], dtype=np.float32)
            denoiser_mode = 'wavelet_gru_gate'
        elif use_rl:
            from vectoguard.rl_denoiser import (
                compute_observation, action_to_params, apply_filter_pipeline,
            )
            obs = compute_observation(raw_signal)
            raw_action, _ = self.rl_model.predict(obs, deterministic=True)
            rl_params = action_to_params(raw_action)
            denoised = apply_filter_pipeline(raw_signal, rl_params)
            denoiser_mode = 'ppo_rl'

        # Step 2: Extract base features (with per-window Z-norm & dynamic sample_rate when Improved Tier-2 GRU is active)
        fs_feat_10c = int(round(float(packet.metadata.get('sample_rate', SAMPLE_RATE))))
        sig_for_feats = ((denoised - np.mean(denoised)) / (np.std(denoised) + 1e-12)) if use_improved else denoised
        feats = {**extract_time_features(sig_for_feats),
                 **extract_frequency_features(sig_for_feats, sample_rate=fs_feat_10c)}

        # Step 3: Buffer (Bug fix #4: 2x buffer for rolling feature warm-up)
        sid = source_id
        if sid not in self.window_buffer:
            self.window_buffer[sid] = deque(maxlen=self.SEQ_LEN * 2)
        self.window_buffer[sid].append(feats)

        has_fe = use_improved and enable_dual and (raw_fe is not None) and (len(raw_fe) >= 512)
        if has_fe:
            raw_fe_arr = np.asarray(raw_fe, dtype=float)
            fe_z = (raw_fe_arr - np.mean(raw_fe_arr)) / (np.std(raw_fe_arr) + 1e-12)
            feats_fe = {**extract_time_features(fe_z),
                        **extract_frequency_features(fe_z, sample_rate=fs_feat_10c)}
            if sid not in self.window_buffer_fe:
                self.window_buffer_fe[sid] = deque(maxlen=self.SEQ_LEN * 2)
            self.window_buffer_fe[sid].append(feats_fe)

        if len(self.window_buffer[sid]) < self.SEQ_LEN:
            return DetectionResult(
                source_id=source_id, domain='sensor',
                timestamp=packet.timestamp, score=0.0, p_value=1.0,
                is_anomaly=False, severity='NORMAL',
                is_buffering=True,
                features={'rl_params': rl_params.tolist(),
                          'denoised': denoised,
                          'buffered': len(self.window_buffer[sid]),
                          'needed': self.SEQ_LEN},
                explanation=f'Buffering ({len(self.window_buffer[sid])}/{self.SEQ_LEN})...',
                processing_latency_ms=(time.perf_counter() - t0) * 1000,
            )

        # Step 4: Build sequence with rolling features
        def _build_seq(buf_deque, active_scaler):
            df_b = pd.DataFrame(list(buf_deque))
            df_b['fault'] = 'inference'
            df_b, _ = add_time_series_features(df_b)
            for c in AUGMENTED_FEATURES:
                if c not in df_b.columns:
                    df_b[c] = 0.0
            df_b = df_b.iloc[-self.SEQ_LEN:]
            s = df_b[AUGMENTED_FEATURES].values.astype(np.float32)
            if active_scaler is not None:
                s = active_scaler.transform(s)
            return torch.as_tensor(s[np.newaxis], dtype=torch.float32, device=self.device)

        # Step 5: GRU+Attention (Legacy Single-DE or Improved Z-Norm Dual DE+FE)
        channel_alpha_1 = 1.0
        if use_improved:
            seq_de_t = _build_seq(self.window_buffer[sid], self.imp_de_scaler)
            self.imp_de_model.eval()
            with torch.no_grad():
                out_de = self.imp_de_model(seq_de_t)
                logits_de = out_de[0] if isinstance(out_de, tuple) else out_de
                probs_de = torch.softmax(logits_de, dim=1).cpu().numpy()[0]

            if has_fe and len(self.window_buffer_fe.get(sid, ())) >= self.SEQ_LEN:
                seq_fe_t = _build_seq(self.window_buffer_fe[sid], self.imp_fe_scaler)
                self.imp_fe_model.eval()
                with torch.no_grad():
                    out_fe = self.imp_fe_model(seq_fe_t)
                    logits_fe = out_fe[0] if isinstance(out_fe, tuple) else out_fe
                    probs_fe = torch.softmax(logits_fe, dim=1).cpu().numpy()[0]
                K = len(probs_de)
                h_de = -float(np.sum(probs_de * np.log(probs_de + 1e-12)) / np.log(K))
                h_fe = -float(np.sum(probs_fe * np.log(probs_fe + 1e-12)) / np.log(K))
                w_de = np.exp(-4.0 * h_de)
                w_fe = np.exp(-4.0 * h_fe)
                channel_alpha_1 = float(w_de / (w_de + w_fe))
                probs = (w_de * probs_de + w_fe * probs_fe) / (w_de + w_fe)
            else:
                probs = probs_de
        else:
            seq_t = _build_seq(self.window_buffer[sid], self.scaler)
            self.model.eval()
            with torch.no_grad():
                out = self.model(seq_t)
                logits = out[0] if isinstance(out, tuple) else out
                probs = torch.softmax(logits, dim=1).cpu().numpy()[0]

        if not np.all(np.isfinite(probs)):
            return DetectionResult(
                source_id=source_id, domain='sensor',
                timestamp=packet.timestamp, score=0.0, p_value=1.0,
                is_anomaly=False, severity='SENSOR_FAULT_INVALID_DATA',
                is_buffering=False,
                features={'rl_params': rl_params.tolist(), 'probs': [], 'class_names': self.class_names},
                explanation="[SENSOR_FAULT_INVALID_DATA] Non-finite model probabilities detected.",
                processing_latency_ms=(time.perf_counter() - t0) * 1000,
                prediction_set=['SENSOR_FAULT_INVALID_DATA'],
                predicted_class='SENSOR_FAULT_INVALID_DATA',
            )

        pred_idx = int(probs.argmax())
        pred_class = self.class_names[pred_idx] if self.class_names else str(pred_idx)
        fault_prob = 1.0 - float(probs[self.normal_idx])

        # Step 6: nc_score = 1 - probs.max() (matching NB8 calibration)
        nc_score = 1.0 - float(probs.max())
        anomaly_score = max(fault_prob, nc_score)

        # Step 7: Conformal p-value & prediction set (Task 5.1 calibrated conformal for Improved GRU)
        if use_improved:
            active_conf = (
                self.imp_conformal_lac_mondrian
                or self.imp_conformal_aps_mondrian
                or self.imp_conformal_aps
                or self.conformal_aps_raw
            )
            active_anom = self.imp_anomaly_detector or self.anomaly_detector
        else:
            active_conf = self.conformal_aps if use_rl else self.conformal_aps_raw
            active_anom = self.anomaly_detector

        p_value = 1.0 - nc_score  # fallback
        if active_anom is not None:
            try:
                pv = active_anom.p_values(np.array([nc_score]))
                p_value = float(pv[0])
            except Exception as exc:
                self._record_error("tier2_conformal_p_value", exc)
        if pred_class != 'Normal':
            p_value = min(p_value, max(1.0 - fault_prob, 1e-4))

        # Step 8: Conformal prediction set (Task 6.1 drift-adjusted alpha + Top-1-inclusive guarantee)
        from vectoguard.conformal import compute_drift_adjusted_alpha
        alpha_10c_base = float(packet.metadata.get('conformal_alpha', 0.10))
        use_adapt_10c = bool(packet.metadata.get('use_adaptive_conformal', True))
        beta_10c = float(packet.metadata.get('conformal_drift_beta', 0.35))
        seq_ref_arr = (seq_de_t if use_improved else seq_t).detach().cpu().numpy()[0, -1]
        explicit_drift_10c = packet.metadata.get('iqr_drift_override', None)
        drift_in_10c = explicit_drift_10c if explicit_drift_10c is not None else seq_ref_arr
        if use_adapt_10c:
            alpha_10c, iqr_drift_10c = compute_drift_adjusted_alpha(
                drift_in_10c, alpha_0=alpha_10c_base, beta=beta_10c
            )
        else:
            _, iqr_drift_10c = compute_drift_adjusted_alpha(
                drift_in_10c, alpha_0=alpha_10c_base, beta=beta_10c
            )
            alpha_10c = alpha_10c_base

        prediction_set = [pred_class]
        if active_conf is not None:
            try:
                sets = active_conf.predict_sets(probs[np.newaxis], alpha=alpha_10c, include_top1=True)
                cand_set = [self.class_names[i] for i in range(len(self.class_names))
                            if sets[0, i]]
                if cand_set:
                    prediction_set = cand_set
            except Exception as exc:
                self._record_error("tier2_conformal_prediction_set", exc)

        is_anomaly = pred_class != 'Normal' or p_value <= 0.05
        severity = 'NORMAL'
        if is_anomaly:
            severity = 'ANOMALY'
            if p_value <= 0.01:
                severity = 'CRITICAL'
            elif p_value <= 0.05:
                severity = 'WARNING'

        top3 = np.argsort(probs)[::-1][:3]
        top3_str = ', '.join(f"{self.class_names[i]}={probs[i]:.2f}" for i in top3)
        if use_improved:
            ch_str = f"Dual DE+FE (α_DE={channel_alpha_1:.2f})" if has_fe else "Z-Norm Single DE"
            explanation = (f"[{ch_str}] Predicted: {pred_class} (p={p_value:.4f}). "
                           f"Top-3: [{top3_str}]. Set: {prediction_set}.")
        else:
            explanation = (f"Predicted: {pred_class} (p={p_value:.4f}). "
                           f"Top-3: [{top3_str}]. Set: {prediction_set}. "
                           f"RL: wav_λ={rl_params[0]:.2f}, ema={rl_params[3]:.2f}")

        latency = (time.perf_counter() - t0) * 1000
        is_warmup = bool(packet.metadata.get('is_warmup', False))
        return DetectionResult(
            source_id=source_id, domain='sensor',
            timestamp=packet.timestamp, score=anomaly_score,
            p_value=p_value, is_anomaly=is_anomaly,
            severity=severity,
            is_buffering=is_warmup,
            features={
                'rl_params': rl_params.tolist(),
                'denoised': denoised,
                'probs': probs.tolist(),
                'class_names': self.class_names,
                'fault_prob': fault_prob,
                'nc_score': nc_score,
                'use_rl': use_rl,
                'use_wavelet_gru_gate': use_wgg,
                'denoiser_mode': denoiser_mode,
                'use_improved_gru': use_improved,
                'channel_alpha_1': channel_alpha_1,
                'effective_alpha': round(alpha_10c, 4),
                'iqr_drift': round(iqr_drift_10c, 4),
                'drift_warning': bool(iqr_drift_10c > 3.5),
                'grid_gate_action_id': int(grid_a_gate_10c),
                'grid_gate_action': grid_action_10c,
            },
            explanation=explanation,
            processing_latency_ms=latency,
            prediction_set=prediction_set,
            predicted_class=pred_class,
        )


# ====================================================================
# Cloud Brain
# ====================================================================
class CloudBrain:
    """
    XGBoost binary+multiclass → conformal.

    Fixed:
      - cloud_feature_cols.pkl is a dict
      - Uses apply_scaler from cloud_features (not raw transform)
      - conformal_mc.predict_sets() populates prediction_set
      - Prefers mc_lac_mondrian
    """

    def __init__(
        self,
        models_dir: str | Path,
        max_sources: int = 500,
        cache_ttl_seconds: float = 86400.0,
    ):
        self.models_root = Path(models_dir)
        self.models_dir = self.models_root / 'cloud'
        self._loaded = False
        self.max_sources = int(max_sources)
        self.cache_ttl_seconds = float(cache_ttl_seconds)
        self.error_counters: dict[str, int] = {}
        self.xgb_binary = None
        self.xgb_mc = None
        self.rf_mc = None
        self.xgb_mc_imp = None
        self.rf_mc_imp = None
        self.w_xgb = 0.30
        self.w_rf = 0.70
        self.ext_scaler = None
        self.scaler = None  # dict from fit_scaler
        self.le = None
        self.class_names = []
        self.feature_cols = []
        self.conformal_binary = None
        self.conformal_mc = None
        self.conformal_mc_imp = None
        self.maxscan_threshold = 0.40          # Phase 4.1 VAL-calibrated blind default
        self.maxscan_tie_break_margin = 0.04   # Phase 4.1 VAL-calibrated blind default
        self.case_history_buffers: BoundedLRUTTLCache = BoundedLRUTTLCache(
            max_size=max_sources, ttl_seconds=cache_ttl_seconds
        )

    def _record_error(self, key: str, exc: Exception) -> None:
        self.error_counters[key] = self.error_counters.get(key, 0) + 1
        log.warning("CloudBrain[%s] handled exception (#%d): %s", key, self.error_counters[key], exc)

    def load(self):
        cfg_path = self.models_dir / 'cloud_conformal_config.pkl'
        if cfg_path.exists():
            cfg = safe_pickle_load(cfg_path, models_root=self.models_root)
            self.conformal_binary = cfg.get('binary_detector')
            # Bug fix #6: prefer Mondrian, fallback to marginal
            self.conformal_mc = cfg.get('mc_lac_mondrian', cfg.get('mc_lac'))
            self.class_names = cfg.get('class_names', [])
            if 'scaler' in cfg:
                self.scaler = cfg['scaler']

        for name, attr in [('cloud_xgb_binary.pkl', 'xgb_binary'),
                           ('cloud_xgb_multiclass.pkl', 'xgb_mc'),
                           ('cloud_rf_multiclass.pkl', 'rf_mc')]:
            p = self.models_dir / name
            if p.exists():
                m = safe_pickle_load(p, models_root=self.models_root)
                if hasattr(m, 'n_jobs'):
                    m.n_jobs = 1
                setattr(self, attr, m)

        # Task 1.1: Load verified improved 6-class cloud ensemble (0.30 XGB + 0.70 RF + causal EWM features)
        imp_path = self.models_dir / 'cloud_improved_ensemble.pkl'
        if imp_path.exists():
            try:
                imp_bundle = safe_pickle_load(imp_path, models_root=self.models_root)
                self.xgb_mc_imp = imp_bundle.get('xgb_mc_imp')
                self.rf_mc_imp = imp_bundle.get('rf_mc_imp')
                if self.xgb_mc_imp is not None and hasattr(self.xgb_mc_imp, 'n_jobs'):
                    self.xgb_mc_imp.n_jobs = 1
                if self.rf_mc_imp is not None and hasattr(self.rf_mc_imp, 'n_jobs'):
                    self.rf_mc_imp.n_jobs = 1
                self.w_xgb = float(imp_bundle.get('w_xgb', 0.30))
                self.w_rf = float(imp_bundle.get('w_rf', 0.70))
                self.ext_scaler = imp_bundle.get('ext_scaler')
                self.conformal_mc_imp = imp_bundle.get(
                    'mc_lac_mondrian', imp_bundle.get('mc_lac', self.conformal_mc)
                )
                if not self.class_names and 'class_names' in imp_bundle:
                    self.class_names = list(imp_bundle['class_names'])
                log.info(
                    "CloudBrain: loaded improved 6-class ensemble (%.2f XGB + %.2f RF + EWM features, SHA-256 verified)",
                    self.w_xgb, self.w_rf,
                )
            except SecurityError:
                raise
            except Exception as e:
                self._record_error("load_cloud_improved_ensemble", e)

        fc_path = self.models_dir / 'cloud_feature_cols.pkl'
        if fc_path.exists():
            fc_data = safe_pickle_load(fc_path, models_root=self.models_root)
            if isinstance(fc_data, dict):
                self.feature_cols = (fc_data.get('scalable_cols', [])
                                     + fc_data.get('indicator_cols', []))
            elif isinstance(fc_data, list):
                self.feature_cols = fc_data

        if self.scaler is None:
            sc_path = self.models_dir / 'cloud_scaler.pkl'
            if sc_path.exists():
                self.scaler = safe_pickle_load(sc_path, models_root=self.models_root)

        le_path = self.models_dir / 'cloud_label_encoder.pkl'
        if le_path.exists():
            self.le = safe_pickle_load(le_path, models_root=self.models_root)
            self.class_names = list(self.le.classes_)

        self._loaded = True

    def _predict_mc_ensemble(
        self,
        df_context: "pd.DataFrame",
        base_features_last: "np.ndarray",
        is_confirmed_anomaly: bool = False,
    ) -> tuple["np.ndarray", list[str]]:
        """
        Task 1.1: Predict 6-class fault probabilities using the verified improved ensemble
        (0.30 XGBoost + 0.70 Random Forest + causal EWM features), with fallback to base models.
        """
        from vectoguard.cloud_features import add_network_latency_features

        mc_probs = np.array([])
        conf_predictor = self.conformal_mc_imp or self.conformal_mc

        if (
            self.xgb_mc_imp is not None
            and self.rf_mc_imp is not None
            and self.ext_scaler is not None
            and self.scaler is not None
            and isinstance(df_context, pd.DataFrame)
            and len(df_context) > 0
        ):
            try:
                X_ext_all, _ = add_network_latency_features(df_context, fit_stats=self.ext_scaler)
                X_plus_last = np.hstack([base_features_last, X_ext_all[-1:]])
                p_imp = (
                    self.w_xgb * self.xgb_mc_imp.predict_proba(X_plus_last)[0]
                    + self.w_rf * self.rf_mc_imp.predict_proba(X_plus_last)[0]
                )
                if self.xgb_mc is not None and self.rf_mc is not None:
                    p_base = (
                        self.w_xgb * self.xgb_mc.predict_proba(base_features_last)[0]
                        + self.w_rf * self.rf_mc.predict_proba(base_features_last)[0]
                    )
                    if len(df_context) == 1:
                        mc_probs = 0.50 * p_imp + 0.50 * p_base
                    else:
                        mc_probs = 0.60 * p_imp + 0.40 * p_base
                else:
                    mc_probs = p_imp

                if is_confirmed_anomaly and 'Normal' in self.class_names and len(mc_probs) > 0:
                    norm_idx = self.class_names.index('Normal')
                    mc_probs = mc_probs.copy()
                    mc_probs[norm_idx] = 0.0
                    s_prob = float(np.sum(mc_probs))
                    if s_prob > 1e-8:
                        mc_probs = mc_probs / s_prob
            except Exception as e:
                log.warning(f"CloudBrain improved ensemble error, falling back: {e}")

        if len(mc_probs) == 0 and self.xgb_mc is not None:
            if self.rf_mc is not None:
                mc_probs = (
                    self.w_xgb * self.xgb_mc.predict_proba(base_features_last)[0]
                    + self.w_rf * self.rf_mc.predict_proba(base_features_last)[0]
                )
            else:
                mc_probs = self.xgb_mc.predict_proba(base_features_last)[0]
            conf_predictor = self.conformal_mc

        prediction_set = []
        if len(mc_probs) > 0:
            pred_idx = int(mc_probs.argmax())
            pred_class = (
                self.class_names[pred_idx]
                if pred_idx < len(self.class_names) else str(pred_idx)
            )
            prediction_set = [pred_class]
            if conf_predictor is not None:
                try:
                    sets = conf_predictor.predict_sets(
                        mc_probs[np.newaxis], alpha=0.05, include_top1=True
                    )
                    cand_set = [
                        self.class_names[i]
                        for i in range(len(self.class_names))
                        if sets[0, i]
                    ]
                    if cand_set:
                        prediction_set = cand_set
                except Exception as exc:
                    self._record_error("cloud_mc_conformal_set", exc)
        return mc_probs, prediction_set

    def process(self, packet: DataPacket) -> DetectionResult:
        """Process cloud DataPacket. packet.values is a pd.DataFrame (1 or more rows)."""
        t0 = time.perf_counter()
        if not self._loaded:
            self.load()

        source_id = packet.source_id

        # Bug fix #2: Use apply_scaler from cloud_features
        from vectoguard.cloud_features import apply_scaler, META_COLS
        df_in = packet.values
        if isinstance(df_in, pd.Series):
            df_in = df_in.to_frame().T
        elif isinstance(df_in, np.ndarray):
            if len(self.feature_cols) > 0 and len(df_in.flatten()) == len(self.feature_cols):
                df_in = pd.DataFrame([df_in.flatten()], columns=self.feature_cols)
            else:
                df_in = pd.DataFrame([df_in.flatten()])

        df_row = df_in if len(df_in) == 1 else df_in.iloc[[-1]]

        # Phase 1.1 Collector Integrity Gate: Reject 100% NaN / >50% non-finite / 100% constant-zero dead rows
        check_cols = (
            [c for c in self.feature_cols if c in df_row.columns]
            if len(self.feature_cols) > 0
            else [c for c in df_row.columns if c not in META_COLS]
        )
        if len(check_cols) == 0:
            check_cols = [c for c in df_row.columns if c not in META_COLS]
        raw_vals = df_row[check_cols].apply(pd.to_numeric, errors='coerce').values.astype(float) if len(check_cols) > 0 else np.array([], dtype=float)
        finite_mask = np.isfinite(raw_vals)
        finite_frac = float(np.mean(finite_mask)) if raw_vals.size > 0 else 0.0
        is_all_zero = bool(finite_frac > 0.0 and np.all(np.abs(raw_vals[finite_mask]) < 1e-12))
        if raw_vals.size == 0 or finite_frac < 0.50 or is_all_zero:
            reason_c = "ALL_ZEROS_DEAD_COLLECTOR" if is_all_zero else f"NON_FINITE_TELEMETRY(finite_frac={finite_frac:.2f})"
            return DetectionResult(
                source_id=source_id, domain='cloud',
                timestamp=packet.timestamp, score=0.0,
                p_value=1.0, is_anomaly=False,
                severity='COLLECTOR_FAULT_INVALID_DATA',
                features={
                    'binary_score': 0.0,
                    'predicted_class': 'COLLECTOR_FAULT_INVALID_DATA',
                    'mc_probs': [],
                    'class_names': self.class_names,
                    'invalid_reason': reason_c,
                    'finite_frac': round(finite_frac, 4),
                },
                explanation=f"[COLLECTOR_FAULT_INVALID_DATA] Cloud telemetry rejected ({reason_c}).",
                processing_latency_ms=(time.perf_counter() - t0) * 1000,
                predicted_class='COLLECTOR_FAULT_INVALID_DATA',
                prediction_set=['COLLECTOR_FAULT_INVALID_DATA'],
            )

        if self.scaler is not None:
            try:
                features = apply_scaler(df_row, self.scaler)
            except Exception as e:
                log.warning(f"CloudBrain: apply_scaler error: {e}")
                feat_cols = [c for c in df_row.columns if c not in META_COLS]
                features = df_row[feat_cols].values.astype(float)
        else:
            feat_cols = [c for c in df_row.columns if c not in META_COLS]
            features = df_row[feat_cols].values.astype(float)

        if len(features.shape) == 1:
            features = features.reshape(1, -1)

        # Phase 1.3 Cloud Feature-Space OOD Abstention Gate (calibrated against RE1 max med|z|=1.81, frac>5=0.316)
        abs_z = np.abs(features)
        med_abs_z = float(np.nanmedian(abs_z)) if abs_z.size > 0 else 0.0
        frac_gt_5 = float(np.mean(abs_z > 5.0)) if abs_z.size > 0 else 0.0
        if (not np.isfinite(med_abs_z)) or med_abs_z > 4.0 or frac_gt_5 > 0.45:
            return DetectionResult(
                source_id=source_id, domain='cloud',
                timestamp=packet.timestamp, score=0.0,
                p_value=1.0, is_anomaly=False,
                severity='OOD_TELEMETRY_ANOMALY',
                features={
                    'binary_score': 0.0,
                    'predicted_class': 'OOD_TELEMETRY_ANOMALY',
                    'mc_probs': [],
                    'class_names': self.class_names,
                    'ood_reason': 'EXTREME_TELEMETRY_Z_NORM',
                    'med_abs_z': round(med_abs_z, 4) if np.isfinite(med_abs_z) else None,
                    'frac_gt_5': round(frac_gt_5, 4),
                },
                explanation=f"[OOD_TELEMETRY_ANOMALY] CloudBrain abstained (med|z|={med_abs_z:.2f}, frac>|5|={frac_gt_5:.2f}).",
                processing_latency_ms=(time.perf_counter() - t0) * 1000,
                predicted_class='OOD_TELEMETRY_ANOMALY',
                prediction_set=['OOD_TELEMETRY_ANOMALY'],
            )

        # Accumulate per-source causal history for EWM features ONLY after integrity & OOD gates pass
        if len(df_in) == 1:
            hist = self.case_history_buffers.setdefault(source_id, [])
            hist.append(df_in)
            if len(hist) > 150:
                hist.pop(0)
            df_context = pd.concat(hist, ignore_index=True) if len(hist) > 1 else df_in
        else:
            df_context = df_in

        # Binary prediction
        score = 0.0
        if self.xgb_binary is not None:
            try:
                prob = self.xgb_binary.predict_proba(features)[0]
                score = float(prob[1]) if len(prob) > 1 else float(prob[0])
            except Exception as e:
                log.warning(f"CloudBrain binary predict error: {e}")

        # Conformal p-value
        p_value = 1.0 - score
        if self.conformal_binary is not None:
            try:
                pv = self.conformal_binary.p_values(np.array([score]))
                p_value = float(pv[0])
            except Exception as exc:
                self._record_error("cloud_binary_conformal_p_value", exc)

        is_anomaly = p_value <= 0.05

        # Multiclass prediction + conformal set via Improved Cloud Ensemble (0.30 XGB + 0.70 RF + EWM)
        pred_class = "unknown"
        mc_probs, prediction_set = self._predict_mc_ensemble(
            df_context=df_context,
            base_features_last=features,
            is_confirmed_anomaly=bool(is_anomaly or score >= 0.50),
        )
        if len(mc_probs) > 0:
            pred_idx = int(mc_probs.argmax())
            pred_class = (
                self.class_names[pred_idx]
                if pred_idx < len(self.class_names) else str(pred_idx)
            )
        severity = 'NORMAL'
        if is_anomaly:
            severity = 'ANOMALY'
            if p_value <= 0.01:
                severity = 'CRITICAL'

        explanation = f"Binary score={score:.3f}, p={p_value:.4f}. Class: {pred_class}"
        if len(mc_probs) > 0:
            top3 = np.argsort(mc_probs)[::-1][:3]
            top3_str = ', '.join(
                f"{self.class_names[i] if i < len(self.class_names) else i}={mc_probs[i]:.2f}"
                for i in top3)
            explanation += f". Top-3: [{top3_str}]. Set: {prediction_set}"

        latency = (time.perf_counter() - t0) * 1000
        return DetectionResult(
            source_id=source_id, domain='cloud',
            timestamp=packet.timestamp, score=score,
            p_value=p_value, is_anomaly=is_anomaly,
            severity=severity,
            features={'binary_score': score, 'predicted_class': pred_class,
                      'mc_probs': mc_probs.tolist() if len(mc_probs) > 0 else [],
                      'class_names': self.class_names,
                      'ensemble_weights': {'xgb': self.w_xgb, 'rf': self.w_rf}},
            explanation=explanation,
            processing_latency_ms=latency,
            predicted_class=pred_class,
            prediction_set=prediction_set,
        )

    # ------------------------------------------------------------------
    # C-11 / Session 5 Task 1: MaxScan with Vectorized Pre-screening,
    # Causal Onset Tie-Breaking & Improved 6-Class Ensemble
    # ------------------------------------------------------------------
    def process_maxscan(
        self,
        raw_metrics_df: "pd.DataFrame",
        inject_time: int | None = None,
        case_name: str = "live_case",
        system_name: str = "unknown",
        fault_label: str = "unknown",
        candidate_services: "list[str] | None" = None,
        threshold: float | None = None,
        source_id: str = "maxscan",
        timestamp: float = 0.0,
        z_threshold: float = 2.0,
        tie_break_margin: float | None = None,
    ) -> "DetectionResult":
        """
        Root-cause-agnostic MaxScan prediction (Phase 4.1 Blind Production Mode + Oracle Eval Mode):
          - `inject_time` defaults to `None` (true blind rolling-window CUSUM change-point mode;
            zero future/oracle outage timing leakage in production!).
          - When `inject_time` is explicitly passed (benchmark/oracle comparison only), uses
            oracle injection timestamp strictly for ablation logging.
        """
        import time as _time
        t0 = _time.perf_counter()
        if not self._loaded:
            self.load()

        # Use validation-calibrated defaults if caller did not override
        eff_threshold = float(threshold) if threshold is not None else float(getattr(self, 'maxscan_threshold', 0.50))
        eff_tie_margin = float(tie_break_margin) if tie_break_margin is not None else float(getattr(self, 'maxscan_tie_break_margin', 0.08))
        is_blind_mode = (inject_time is None)

        from vectoguard.cloud_features import (
            build_case_frame, engineer_features, apply_scaler,
            prescreen_candidates_vectorized, META_COLS,
        )

        # Step 1: Discover candidate services
        if candidate_services is None:
            candidate_services = sorted(
                {c[:-4] for c in raw_metrics_df.columns if c.endswith('_cpu')}
            )
        if not candidate_services:
            log.warning("MaxScan: no candidate services found")
            return self._empty_result(source_id, timestamp)

        n_screened = len(candidate_services)

        # Step 2 (Task 1.2): Vectorized candidate pre-screening (< 1.5s)
        shortlisted_services, max_z_svc, onset_svc, prescreen_sec = prescreen_candidates_vectorized(
            raw_df=raw_metrics_df,
            candidate_services=candidate_services,
            inject_time=inject_time,
            z_threshold=z_threshold,
            fallback_top_k=5,
        )
        prescreen_latency_ms = prescreen_sec * 1000.0

        # Step 2b (Pakistani Grid / Cloud Rack UPS Blink Gate):
        # Compute temporal self-baseline coincidence: fraction of candidate services exhibiting simultaneous
        # multi-metric spikes (> 4.0 MAD above their pre-injection baseline) within the same 2-row window.
        n_z_gt_2 = sum(1 for s in candidate_services if max_z_svc.get(s, 0.0) > z_threshold)
        multi_node_coincidence = float(n_z_gt_2) / float(max(n_screened, 1))
        enable_blink_gate = bool(getattr(raw_metrics_df, 'attrs', {}).get('enable_grid_blink_gate', False))
        if enable_blink_gate:
            cpu_cols = [f"{s}_cpu" for s in candidate_services if f"{s}_cpu" in raw_metrics_df.columns]
            lat_cols = [f"{s}_latency" for s in candidate_services if f"{s}_latency" in raw_metrics_df.columns]
            check_cols = cpu_cols if len(cpu_cols) >= len(lat_cols) else lat_cols
            if len(check_cols) >= 4 and len(raw_metrics_df) >= 10:
                M_raw = (
                    raw_metrics_df[check_cols]
                    .apply(pd.to_numeric, errors='coerce')
                    .fillna(0.0)
                    .values.astype(float)
                )
                n_base_r = min(24, max(4, len(M_raw) // 3))
                med_b = np.median(M_raw[:n_base_r], axis=0)
                mad_b = np.median(np.abs(M_raw[:n_base_r] - med_b), axis=0) + 1e-3
                denom_b = np.maximum(mad_b * 4.0, np.abs(med_b) * 0.4 + 0.5)
                Z_self = np.abs(M_raw[n_base_r:] - med_b) / denom_b
                if len(Z_self) > 0:
                    # Maximum fraction of services spiking (> 3.0x denom) in the same single tick
                    frac_per_tick = np.mean(Z_self > 3.0, axis=1)
                    # A rack UPS blink spikes >= 75% of services simultaneously for a brief 1-4 tick window
                    peak_tick_coinc = float(np.max(frac_per_tick))
                    sustained_coinc = float(np.mean(frac_per_tick > 0.75))
                    if peak_tick_coinc >= 0.75 and sustained_coinc <= 0.35:
                        multi_node_coincidence = peak_tick_coinc
                        peak_z_per_col = np.max(Z_self, axis=0)
                        for col_i, col_name in enumerate(check_cols):
                            svc_n = col_name.rsplit('_', 1)[0]
                            max_z_svc[svc_n] = max(float(max_z_svc.get(svc_n, 0.0)), float(peak_z_per_col[col_i]))
                        n_z_gt_2 = sum(1 for s in candidate_services if max_z_svc.get(s, 0.0) > z_threshold)

        if enable_blink_gate and multi_node_coincidence >= 0.75:
            latency = (_time.perf_counter() - t0) * 1000.0
            return DetectionResult(
                source_id=source_id,
                domain='cloud',
                timestamp=timestamp,
                score=float(max(max_z_svc.values(), default=0.0)),
                p_value=1.0,
                is_anomaly=False,
                severity='PROVISIONAL_GRID_TRANSIENT',
                features={
                    'binary_score': 0.0,
                    'predicted_class': 'INFRASTRUCTURE_POWER_BLINK',
                    'maxscan_top_service': 'INFRASTRUCTURE_POWER_BLINK',
                    'suspected_root_cause': 'INFRASTRUCTURE_POWER_BLINK',
                    'root_cause_status': 'INFRASTRUCTURE_POWER_BLINK',
                    'multi_node_coincidence': round(multi_node_coincidence, 4),
                    'maxscan_n_screened': n_screened,
                    'prescreen_latency_ms': round(prescreen_latency_ms, 3),
                    'maxscan_all_service_z': {s: round(float(max_z_svc.get(s, 0.0)), 3) for s in candidate_services},
                },
                explanation=(
                    f"MaxScan [INFRASTRUCTURE_POWER_BLINK]: {n_z_gt_2}/{n_screened} "
                    f"({multi_node_coincidence*100:.1f}%) services spiked simultaneously (>= 75% rack UPS/switch blink threshold). "
                    f"Suppressed false single-service root-cause blame."
                ),
                processing_latency_ms=latency,
                predicted_class='INFRASTRUCTURE_POWER_BLINK',
                prediction_set=['INFRASTRUCTURE_POWER_BLINK'],
            )

        # Step 3: Build features and score shortlisted candidates
        proba_per_svc: dict[str, float] = {}
        svc_features: dict[str, "np.ndarray"] = {}
        svc_eng_dfs: dict[str, "pd.DataFrame"] = {}

        for svc in shortlisted_services:
            try:
                case_df = build_case_frame(
                    raw_metrics_df, inject_time, svc, fault_label,
                    f"{case_name}||{svc}", system_name,
                )
                eng_df = engineer_features(case_df)
                svc_eng_dfs[svc] = eng_df

                last_row = eng_df.iloc[[-1]]
                if self.scaler is not None:
                    feats = apply_scaler(last_row, self.scaler)
                else:
                    feat_cols = [c for c in last_row.columns if c not in META_COLS]
                    feats = last_row[feat_cols].values.astype(float)

                if len(feats.shape) == 1:
                    feats = feats.reshape(1, -1)
                svc_features[svc] = feats

                if self.xgb_binary is not None:
                    prob = self.xgb_binary.predict_proba(feats)[0]
                    score = float(prob[1]) if len(prob) > 1 else float(prob[0])
                else:
                    score = 0.0
                proba_per_svc[svc] = score
            except Exception as e:
                log.debug(f"MaxScan: skipping {svc}: {e}")
                continue

        if not proba_per_svc:
            log.warning("MaxScan: all shortlisted candidates failed")
            return self._empty_result(source_id, timestamp)

        # Step 4 (Task 1.3): Causal onset tie-breaking within validated `eff_tie_margin` of max probability
        top_prob_svc = max(proba_per_svc, key=proba_per_svc.get)
        max_prob = float(proba_per_svc[top_prob_svc])

        tie_band = [s for s in proba_per_svc if proba_per_svc[s] >= (max_prob - eff_tie_margin)]
        outside_band = [s for s in proba_per_svc if proba_per_svc[s] < (max_prob - eff_tie_margin)]

        def _onset_tie_key(s: str):
            on_t = onset_svc.get(s, float('inf'))
            on_bucket = round(on_t / 15.0) if np.isfinite(on_t) else float('inf')
            return (on_bucket, -round(max_z_svc.get(s, 0.0), 1), -proba_per_svc[s])

        tie_band_ranked = sorted(tie_band, key=_onset_tie_key)
        outside_band_ranked = sorted(outside_band, key=proba_per_svc.get, reverse=True)
        ranked_svcs = tie_band_ranked + outside_band_ranked

        top_svc = ranked_svcs[0]
        selected_score = float(proba_per_svc[top_svc])
        binary_pred = 1 if max_prob >= eff_threshold else 0

        # Distinguish suspected vs confirmed root cause (Task 1.3)
        if len(tie_band) == 1:
            rc_status = "CONFIRMED_ROOT_CAUSE"
        elif top_svc == top_prob_svc and np.isfinite(onset_svc.get(top_svc, float('inf'))):
            rc_status = "CONFIRMED_ROOT_CAUSE"
        else:
            rc_status = "SUSPECTED_ROOT_CAUSE_ONSET_TIEBREAK"

        # Step 5 (Task 1.1): Improved 6-class ensemble prediction on selected service
        pred_class = "unknown"
        mc_probs = np.array([])
        prediction_set = []
        p_value = 1.0 - max_prob

        if self.conformal_binary is not None:
            try:
                pv = self.conformal_binary.p_values(np.array([max_prob]))
                p_value = float(pv[0])
            except Exception as exc:
                self._record_error("cloud_maxscan_conformal_p_value", exc)

        if top_svc in svc_eng_dfs and top_svc in svc_features:
            if len(tie_band_ranked) >= 2:
                w_sum = 0.0
                pooled_probs = None
                for rank_i, s_cand in enumerate(tie_band_ranked[:2]):
                    if s_cand not in svc_eng_dfs or s_cand not in svc_features:
                        continue
                    p_cand, _ = self._predict_mc_ensemble(
                        df_context=svc_eng_dfs[s_cand],
                        base_features_last=svc_features[s_cand],
                        is_confirmed_anomaly=bool(binary_pred == 1 or p_value <= 0.05),
                    )
                    if len(p_cand) > 0:
                        w_c = (0.70 if rank_i == 0 else 0.30) * max(float(max_z_svc.get(s_cand, 1.0)), 1.0)
                        pooled_probs = (w_c * p_cand) if pooled_probs is None else (pooled_probs + w_c * p_cand)
                        w_sum += w_c
                if pooled_probs is not None and w_sum > 0:
                    mc_probs = pooled_probs / w_sum
                    conf_predictor = self.conformal_mc_imp or self.conformal_mc
                    if conf_predictor is not None:
                        try:
                            sets = conf_predictor.predict_sets(
                                mc_probs[np.newaxis], alpha=0.05, include_top1=True
                            )
                            prediction_set = [
                                self.class_names[i]
                                for i in range(len(self.class_names))
                                if sets[0, i]
                            ]
                        except Exception as exc:
                            self._record_error("cloud_maxscan_conformal_set", exc)
            if len(mc_probs) == 0:
                mc_probs, prediction_set = self._predict_mc_ensemble(
                    df_context=svc_eng_dfs[top_svc],
                    base_features_last=svc_features[top_svc],
                    is_confirmed_anomaly=bool(binary_pred == 1 or p_value <= 0.05),
                )
            if len(mc_probs) > 0:
                pred_idx = int(mc_probs.argmax())
                pred_class = (
                    self.class_names[pred_idx]
                    if pred_idx < len(self.class_names) else str(pred_idx)
                )
                if not prediction_set:
                    prediction_set = [pred_class]

        is_anomaly = p_value <= 0.05
        severity = 'NORMAL'
        if is_anomaly:
            severity = 'ANOMALY'
            if p_value <= 0.01:
                severity = 'CRITICAL'

        top3_str = ', '.join(
            f"{s}={proba_per_svc[s]:.3f}(onset={onset_svc.get(s, float('inf')):.0f})"
            if np.isfinite(onset_svc.get(s, float('inf')))
            else f"{s}={proba_per_svc[s]:.3f}(onset=inf)"
            for s in ranked_svcs[:3]
        )

        explanation = (
            f"MaxScan: top_service={top_svc} [{rc_status}] (score={selected_score:.3f}, max={max_prob:.3f}), "
            f"p={p_value:.4f}, class={pred_class}. "
            f"Ranked: [{top3_str}]. "
            f"Pre-screened {len(proba_per_svc)}/{n_screened} candidates in {prescreen_latency_ms:.1f}ms."
        )

        latency = (_time.perf_counter() - t0) * 1000.0
        return DetectionResult(
            source_id=source_id, domain='cloud',
            timestamp=timestamp, score=max_prob,
            p_value=p_value, is_anomaly=is_anomaly,
            severity=severity,
            features={
                'binary_score': max_prob,
                'selected_service_score': selected_score,
                'predicted_class': pred_class,
                'mc_probs': mc_probs.tolist() if len(mc_probs) > 0 else [],
                'class_names': self.class_names,
                'maxscan_top_service': top_svc,
                'suspected_root_cause': top_svc,
                'top_prob_service': top_prob_svc,
                'root_cause_status': rc_status,
                'maxscan_ranked_services': ranked_svcs,
                'maxscan_scores': {s: round(v, 4) for s, v in proba_per_svc.items()},
                'maxscan_onset_timestamps': {
                    s: (float(onset_svc[s]) if np.isfinite(onset_svc.get(s, float('inf'))) else None)
                    for s in proba_per_svc
                },
                'maxscan_max_abs_z': {s: round(float(max_z_svc.get(s, 0.0)), 3) for s in proba_per_svc},
                'maxscan_all_service_z': {s: round(float(max_z_svc.get(s, 0.0)), 3) for s in candidate_services},
                'maxscan_n_screened': n_screened,
                'maxscan_n_candidates': len(proba_per_svc),
                'multi_node_coincidence': round(multi_node_coincidence, 4),
                'prescreen_latency_ms': round(prescreen_latency_ms, 3),
                'blind_mode': is_blind_mode,
                'effective_threshold': eff_threshold,
                'effective_tie_break_margin': eff_tie_margin,
            },
            explanation=explanation,
            processing_latency_ms=latency,
            predicted_class=pred_class,
            prediction_set=prediction_set,
        )

    def _empty_result(self, source_id: str, timestamp: float) -> "DetectionResult":
        """Return a neutral result when MaxScan can't run."""
        return DetectionResult(
            source_id=source_id, domain='cloud',
            timestamp=timestamp, score=0.0,
            p_value=1.0, is_anomaly=False,
            severity='NORMAL',
            features={'binary_score': 0.0, 'predicted_class': 'unknown'},
            explanation="MaxScan: no candidates available",
            processing_latency_ms=0.0,
            predicted_class='unknown',
            prediction_set=[],
        )


# ====================================================================
# §11 Domain Router
# ====================================================================
DOMAIN_REGISTRY: dict[Domain, type] = {
    Domain.SENSOR: SensorBrain,
    Domain.CLOUD: CloudBrain,
}


class DomainRouter:
    def __init__(self, models_dir: str | Path):
        self.models_dir = Path(models_dir)
        self._brains: dict[Domain, object] = {}

    def get_brain(self, domain: Domain):
        if domain not in self._brains:
            brain_cls = DOMAIN_REGISTRY.get(domain)
            if brain_cls is None:
                raise ValueError(f"Unsupported domain: {domain}")
            self._brains[domain] = brain_cls(self.models_dir)
        return self._brains[domain]

    def route(self, packet: DataPacket) -> DetectionResult:
        return self.get_brain(packet.domain).process(packet)


# ====================================================================
# VectoGuard Engine
# ====================================================================
class VectoGuardEngine:
    def __init__(self, models_dir: str | Path, max_queue: int = 5000):
        self.models_dir = Path(models_dir)
        self.state = LifecycleState.INIT
        self.router = DomainRouter(models_dir)
        self.backpressure = BackpressureController(max_size=max_queue)
        self.events = EventEngine()
        self.results_history: deque[DetectionResult] = deque(maxlen=1000)
        self._start_time = None
        from vectoguard.persistence import AlertDispatcher, IndustrialPersistenceManager
        root_dir = self.models_dir.parent
        self.persistence = IndustrialPersistenceManager(
            db_path=root_dir / "data" / "vectoguard_industrial.db",
            json_registry_path=self.models_dir / "calibrated_machines.json",
        )
        self.alert_dispatcher = AlertDispatcher(persistence=self.persistence, cooldown_seconds=60.0)

    def initialize(self):
        for domain in DOMAIN_REGISTRY:
            self.router.get_brain(domain).load()
        self.state = LifecycleState.READY

    def start(self):
        self.state = LifecycleState.RUNNING
        self._start_time = time.time()

    def pause(self):
        self.state = LifecycleState.PAUSED

    def resume(self):
        self.state = LifecycleState.RUNNING

    def stop(self):
        self.state = LifecycleState.STOPPED

    def reset_source(self, source_id: str, delete_persisted: bool = False) -> None:
        """Clear per-source stream buffers, EMA states, and active/pending events.
        Only deletes persisted SQLite/JSON baseline if `delete_persisted=True`."""
        sb = self.router._brains.get(Domain.SENSOR)
        if sb is not None and hasattr(sb, "reset_source"):
            sb.reset_source(source_id, delete_persisted=delete_persisted)
        cb = self.router._brains.get(Domain.CLOUD)
        if cb is not None and hasattr(cb, "case_history_buffers"):
            cb.case_history_buffers.pop(source_id, None)
        for dom_str in ("sensor", "cloud"):
            key = f"{dom_str}:{source_id}"
            self.events.active_events.pop(key, None)
            self.events._pending.pop(key, None)

    def recalibrate_source(self, source_id: str) -> None:
        """Explicit operator action: delete locked baseline from SQLite/JSON and restart 10-tick calibration."""
        self.reset_source(source_id, delete_persisted=True)

    def register_stage(
        self,
        source_id: str,
        stage_name: str,
        f_shaft: float | None = None,
        bearing_preset: str | None = None,
        custom_n_rollers: int | None = None,
        gear_ratio: float = 1.0,
        gear_mesh_hz: float | None = None,
        gear_tooth_count: int | None = None,
        is_baseband_demodulated: bool = False,
    ) -> None:
        """Phase 3.1.1: Register an independent mechanical stage on SensorBrain."""
        sb = self.router.get_brain(Domain.SENSOR)
        sb.register_stage(
            source_id=source_id,
            stage_name=stage_name,
            f_shaft=f_shaft,
            bearing_preset=bearing_preset,
            custom_n_rollers=custom_n_rollers,
            gear_ratio=gear_ratio,
            gear_mesh_hz=gear_mesh_hz,
            gear_tooth_count=gear_tooth_count,
            is_baseband_demodulated=is_baseband_demodulated,
        )

    def process_packet(self, packet: DataPacket) -> Optional[DetectionResult]:
        if self.state != LifecycleState.RUNNING:
            return None
        if not self.backpressure.enqueue(packet):
            return None
        pkt = self.backpressure.dequeue()
        if pkt is None:
            return None
        result = self.router.route(pkt)

        # Bug fix #1: Skip history/event logging for buffering results
        if result.is_buffering:
            return result

        self.results_history.append(result)
        self.events.process_result(result)
        if self.events.last_transition is not None:
            trans_type, evt = self.events.last_transition
            self.alert_dispatcher.notify_transition(
                transition=trans_type,
                event_id=evt.event_id,
                source_id=evt.source_id,
                domain=evt.domain,
                severity=evt.severity,
                logical_ts=result.timestamp,
                peak_score=evt.peak_score,
                min_p_value=evt.min_p_value,
                mechanical_cause=str(result.features.get("mechanical_cause", "")),
                maintenance_action=str(result.features.get("maintenance_action", "")),
            )
        return result

    def get_status(self) -> dict:
        error_counters: dict[str, int] = {}
        cache_stats: dict[str, dict] = {}
        sb = self.router._brains.get(Domain.SENSOR)
        if sb is not None:
            for k, v in getattr(sb, "error_counters", {}).items():
                error_counters[f"sensor.{k}"] = int(v)
            cache_stats["sensor"] = {
                "window_buffer": sb.window_buffer.stats(),
                "online_baseline_stats": sb.online_baseline_stats.stats(),
                "univ_ema_state": sb.univ_ema_state.stats(),
                "grid_ring_buffers": sb.grid_ring_buffers.stats(),
            }
        cb = self.router._brains.get(Domain.CLOUD)
        if cb is not None:
            for k, v in getattr(cb, "error_counters", {}).items():
                error_counters[f"cloud.{k}"] = int(v)
            cache_stats["cloud"] = {
                "case_history_buffers": cb.case_history_buffers.stats(),
            }
        return {
            'state': self.state.value,
            'uptime_s': time.time() - self._start_time if self._start_time else 0,
            'backpressure': self.backpressure.get_stats(),
            'active_events': len(self.events.active_events),
            'total_events': self.events._event_counter,
            'results_buffered': len(self.results_history),
            'error_counters': error_counters,
            'cache_stats': cache_stats,
        }
