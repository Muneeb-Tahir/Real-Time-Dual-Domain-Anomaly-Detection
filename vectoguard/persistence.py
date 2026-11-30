"""
VectoGuard-PK Modules 1 & 5: Power-Outage-Safe Calibration Registry, SQLite WAL Audit Store,
and State-Transition Cooldown Alert Dispatcher.

Includes Field-Hardening Safeguards 1 & 5:
  - SQLite WAL mode (`PRAGMA journal_mode=WAL;`) so edge_daemon.py and dashboard/app.py
    can read/write concurrently without locking during load-shedding power drops.
  - Atomic JSON writes via `.tmp` file + `os.fsync()` + `os.replace()`.
  - Persists contaminated boot calibrations (`Kurtosis > 8.0` or `EnvKurtosis > 10.0`) as
    `PROVISIONAL_CONTAMINATED` rather than `LOCKED_PERSISTED`, surviving reboots without
    re-running warm-up while keeping the contamination warning banner active.
  - Triggers AlertDispatcher strictly on EventEngine state transitions (`OPENED`,
    `ESCALATED_TO_CRITICAL`, `RESOLVED`) with a per-asset cooldown timer.
"""
from __future__ import annotations

import json
import logging
import os
import sqlite3
import time
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional
import numpy as np

log = logging.getLogger("vectoguard.persistence")


def _atomic_write_json(target_path: Path, payload: dict) -> None:
    """Safeguard 1: Write JSON to a temporary file, fsync, and atomically replace target_path."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_suffix(target_path.suffix + ".tmp")
    raw_bytes = json.dumps(payload, indent=2).encode("utf-8")
    with open(tmp_path, "wb") as f:
        f.write(raw_bytes)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, target_path)


@dataclass
class PersistedBaseline:
    source_id: str
    ch_idx: int
    dataset_domain: str
    median: np.ndarray
    iqr: np.ndarray
    calibration_status: str  # "LOCKED_PERSISTED" or "PROVISIONAL_CONTAMINATED"
    is_contaminated: bool
    max_kurtosis: float
    max_env_kurtosis: float
    locked_at_iso: str


class IndustrialPersistenceManager:
    """
    Manages SQLite WAL database (`data/vectoguard_industrial.db`) and atomic JSON snapshots
    (`models/calibrated_machines.json` & `data/plc_interlock_registers.json`).
    """

    KURTOSIS_LIMIT = 8.0
    ENV_KURTOSIS_LIMIT = 10.0

    def __init__(
        self,
        db_path: str | Path,
        json_registry_path: str | Path,
        plc_registers_path: Optional[str | Path] = None,
    ):
        self.db_path = Path(db_path)
        self.json_registry_path = Path(json_registry_path)
        self.plc_registers_path = (
            Path(plc_registers_path)
            if plc_registers_path is not None
            else self.db_path.parent / "plc_interlock_registers.json"
        )
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        # Safeguard 1: Enable WAL mode for concurrent daemon + dashboard access
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        return conn

    def _init_db(self) -> None:
        try:
            with self._connect() as conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS machine_baselines (
                        source_id TEXT NOT NULL,
                        ch_idx INTEGER NOT NULL,
                        dataset_domain TEXT NOT NULL,
                        median_json TEXT NOT NULL,
                        iqr_json TEXT NOT NULL,
                        calibration_status TEXT NOT NULL,
                        is_contaminated INTEGER NOT NULL,
                        max_kurtosis REAL NOT NULL,
                        max_env_kurtosis REAL NOT NULL,
                        locked_at_iso TEXT NOT NULL,
                        PRIMARY KEY (source_id, ch_idx)
                    );
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS alarm_audit_log (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        logged_at_iso TEXT NOT NULL,
                        logical_ts REAL NOT NULL,
                        event_id TEXT NOT NULL,
                        transition TEXT NOT NULL,
                        source_id TEXT NOT NULL,
                        domain TEXT NOT NULL,
                        severity TEXT NOT NULL,
                        peak_score REAL NOT NULL,
                        min_p_value REAL NOT NULL,
                        mechanical_cause TEXT,
                        maintenance_action TEXT
                    );
                    """
                )
        except Exception as e:
            log.warning("IndustrialPersistenceManager._init_db warning: %s", e)

    def save_baseline(
        self,
        source_id: str,
        ch_idx: int,
        dataset_domain: str,
        median: np.ndarray,
        iqr: np.ndarray,
        max_kurtosis: float = 0.0,
        max_env_kurtosis: float = 0.0,
    ) -> PersistedBaseline:
        """
        Persist a 10-tick baseline to SQLite WAL + atomic JSON.
        If `max_kurtosis > 8.0` or `max_env_kurtosis > 10.0`, marks state as `PROVISIONAL_CONTAMINATED`.
        """
        is_contam = (float(max_kurtosis) > self.KURTOSIS_LIMIT) or (
            float(max_env_kurtosis) > self.ENV_KURTOSIS_LIMIT
        )
        cal_status = "PROVISIONAL_CONTAMINATED" if is_contam else "LOCKED_PERSISTED"
        now_iso = datetime.now(timezone.utc).isoformat()
        med_list = [round(float(x), 8) for x in np.asarray(median, dtype=np.float64).ravel()]
        iqr_list = [round(float(x), 8) for x in np.asarray(iqr, dtype=np.float64).ravel()]

        try:
            with self._connect() as conn:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO machine_baselines (
                        source_id, ch_idx, dataset_domain, median_json, iqr_json,
                        calibration_status, is_contaminated, max_kurtosis, max_env_kurtosis, locked_at_iso
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                    """,
                    (
                        source_id,
                        int(ch_idx),
                        str(dataset_domain),
                        json.dumps(med_list),
                        json.dumps(iqr_list),
                        cal_status,
                        1 if is_contam else 0,
                        float(max_kurtosis),
                        float(max_env_kurtosis),
                        now_iso,
                    ),
                )
        except Exception as e:
            log.warning("save_baseline SQLite write failed: %s", e)

        # Atomic JSON mirror update
        try:
            existing = {}
            if self.json_registry_path.exists():
                with open(self.json_registry_path, "r", encoding="utf-8") as f:
                    existing = json.load(f)
            key_str = f"{source_id}::ch{int(ch_idx)}"
            existing[key_str] = {
                "source_id": source_id,
                "ch_idx": int(ch_idx),
                "dataset_domain": str(dataset_domain),
                "median": med_list,
                "iqr": iqr_list,
                "calibration_status": cal_status,
                "is_contaminated": bool(is_contam),
                "max_kurtosis": round(float(max_kurtosis), 3),
                "max_env_kurtosis": round(float(max_env_kurtosis), 3),
                "locked_at_iso": now_iso,
            }
            _atomic_write_json(self.json_registry_path, existing)
        except Exception as e:
            log.warning("save_baseline JSON mirror failed: %s", e)

        return PersistedBaseline(
            source_id=source_id,
            ch_idx=int(ch_idx),
            dataset_domain=str(dataset_domain),
            median=np.array(med_list, dtype=np.float64),
            iqr=np.array(iqr_list, dtype=np.float64),
            calibration_status=cal_status,
            is_contaminated=bool(is_contam),
            max_kurtosis=float(max_kurtosis),
            max_env_kurtosis=float(max_env_kurtosis),
            locked_at_iso=now_iso,
        )

    def load_baseline(self, source_id: str, ch_idx: int) -> Optional[PersistedBaseline]:
        """Load a previously locked baseline from SQLite (or JSON fallback) on boot."""
        try:
            with self._connect() as conn:
                cur = conn.execute(
                    """
                    SELECT dataset_domain, median_json, iqr_json, calibration_status,
                           is_contaminated, max_kurtosis, max_env_kurtosis, locked_at_iso
                    FROM machine_baselines
                    WHERE source_id = ? AND ch_idx = ?;
                    """,
                    (source_id, int(ch_idx)),
                )
                row = cur.fetchone()
                if row is not None:
                    return PersistedBaseline(
                        source_id=source_id,
                        ch_idx=int(ch_idx),
                        dataset_domain=str(row[0]),
                        median=np.array(json.loads(row[1]), dtype=np.float64),
                        iqr=np.array(json.loads(row[2]), dtype=np.float64),
                        calibration_status=str(row[3]),
                        is_contaminated=bool(row[4]),
                        max_kurtosis=float(row[5]),
                        max_env_kurtosis=float(row[6]),
                        locked_at_iso=str(row[7]),
                    )
        except Exception as e:
            log.warning("load_baseline SQLite read failed: %s", e)

        # Fallback to JSON mirror
        try:
            if self.json_registry_path.exists():
                with open(self.json_registry_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                rec = data.get(f"{source_id}::ch{int(ch_idx)}")
                if rec:
                    return PersistedBaseline(
                        source_id=source_id,
                        ch_idx=int(ch_idx),
                        dataset_domain=str(rec["dataset_domain"]),
                        median=np.array(rec["median"], dtype=np.float64),
                        iqr=np.array(rec["iqr"], dtype=np.float64),
                        calibration_status=str(rec["calibration_status"]),
                        is_contaminated=bool(rec["is_contaminated"]),
                        max_kurtosis=float(rec.get("max_kurtosis", 0.0)),
                        max_env_kurtosis=float(rec.get("max_env_kurtosis", 0.0)),
                        locked_at_iso=str(rec.get("locked_at_iso", "")),
                    )
        except Exception as exc:
            log.warning("load_baseline JSON fallback error for %s ch%d: %s", source_id, ch_idx, exc)
        return None

    def delete_baseline(self, source_id: str) -> None:
        """Explicit operator action: clear persisted baseline(s) including all RPM regimes and stages for source_id."""
        try:
            with self._connect() as conn:
                conn.execute(
                    "DELETE FROM machine_baselines WHERE source_id = ? OR source_id LIKE ? OR source_id LIKE ?;",
                    (source_id, f"{source_id}@rpm%", f"{source_id}::%"),
                )
        except Exception as e:
            log.warning("delete_baseline SQLite error: %s", e)

        try:
            if self.json_registry_path.exists():
                with open(self.json_registry_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                to_del = [
                    k for k in list(data.keys())
                    if k.startswith(f"{source_id}::") or k.startswith(f"{source_id}@rpm")
                ]
                if to_del:
                    for k in to_del:
                        data.pop(k, None)
                    _atomic_write_json(self.json_registry_path, data)
        except Exception as e:
            log.warning("delete_baseline JSON mirror error: %s", e)

    def log_alarm_transition(
        self,
        logical_ts: float,
        event_id: str,
        transition: str,
        source_id: str,
        domain: str,
        severity: str,
        peak_score: float,
        min_p_value: float,
        mechanical_cause: str = "",
        maintenance_action: str = "",
    ) -> None:
        now_iso = datetime.now(timezone.utc).isoformat()
        try:
            with self._connect() as conn:
                conn.execute(
                    """
                    INSERT INTO alarm_audit_log (
                        logged_at_iso, logical_ts, event_id, transition, source_id, domain,
                        severity, peak_score, min_p_value, mechanical_cause, maintenance_action
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                    """,
                    (
                        now_iso,
                        float(logical_ts),
                        str(event_id),
                        str(transition),
                        str(source_id),
                        str(domain),
                        str(severity),
                        float(peak_score),
                        float(min_p_value),
                        str(mechanical_cause),
                        str(maintenance_action),
                    ),
                )
        except Exception as e:
            log.warning("log_alarm_transition error: %s", e)

    def update_plc_interlock(
        self,
        source_id: str,
        severity: str,
        iso_zone: str,
        health_index_pct: float,
        mechanical_cause: str,
    ) -> None:
        """Write Modbus/PLC coil registers atomically."""
        try:
            regs = {}
            if self.plc_registers_path.exists():
                with open(self.plc_registers_path, "r", encoding="utf-8") as f:
                    regs = json.load(f)
            regs[source_id] = {
                "updated_at_iso": datetime.now(timezone.utc).isoformat(),
                "coil_warning_amber": severity in ("WARNING", "ANOMALY", "CRITICAL") or iso_zone in ("C", "D"),
                "coil_critical_trip_red": severity == "CRITICAL" or iso_zone == "D",
                "register_health_index_pct": round(float(health_index_pct), 1),
                "register_iso_zone": iso_zone,
                "mechanical_cause": mechanical_cause,
            }
            _atomic_write_json(self.plc_registers_path, regs)
        except Exception as exc:
            log.warning("update_plc_interlock error for %s: %s", source_id, exc)


class AlertDispatcher:
    """
    Safeguard 5: Fires external alerts strictly on EventEngine state transitions
    (`OPENED`, `ESCALATED_TO_CRITICAL`, `RESOLVED`) with per-asset cooldown.
    """

    def __init__(
        self,
        persistence: IndustrialPersistenceManager,
        cooldown_seconds: float = 60.0,
        webhook_url: Optional[str] = None,
    ):
        self.persistence = persistence
        self.cooldown_seconds = float(cooldown_seconds)
        self.webhook_url = webhook_url or os.environ.get("VECTOGUARD_WEBHOOK_URL")
        self._last_sent_ts: dict[tuple[str, str], float] = {}
        self.dispatch_history: list[dict] = []

    def notify_transition(
        self,
        transition: str,
        event_id: str,
        source_id: str,
        domain: str,
        severity: str,
        logical_ts: float,
        peak_score: float,
        min_p_value: float,
        mechanical_cause: str = "",
        maintenance_action: str = "",
    ) -> bool:
        """
        Record state transition to SQLite audit log and dispatch webhook if outside cooldown window.
        """
        self.persistence.log_alarm_transition(
            logical_ts=logical_ts,
            event_id=event_id,
            transition=transition,
            source_id=source_id,
            domain=domain,
            severity=severity,
            peak_score=peak_score,
            min_p_value=min_p_value,
            mechanical_cause=mechanical_cause,
            maintenance_action=maintenance_action,
        )

        cd_key = (source_id, transition)
        last_t = self._last_sent_ts.get(cd_key, -1e9)
        if (logical_ts - last_t) < self.cooldown_seconds and transition != "RESOLVED":
            return False

        self._last_sent_ts[cd_key] = float(logical_ts)
        msg_record = {
            "timestamp_s": round(float(logical_ts), 2),
            "event_id": event_id,
            "transition": transition,
            "source_id": source_id,
            "severity": severity,
            "mechanical_cause": mechanical_cause,
            "maintenance_action": maintenance_action,
        }
        self.dispatch_history.append(msg_record)

        if self.webhook_url:
            try:
                body = json.dumps(msg_record).encode("utf-8")
                req = urllib.request.Request(
                    self.webhook_url,
                    data=body,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                urllib.request.urlopen(req, timeout=2.0)
            except Exception as e:
                log.warning("Webhook dispatch failed: %s", e)
        return True

