"""
VectoGuard-PK Module 5: Headless Industrial Edge DAQ Ingestion Daemon.

Includes Field-Hardening Safeguard 5:
  - Ignores `.tmp` / `.part` / `._` suffixes and verifies non-zero stable byte size
    across a 50ms stability window before reading any incoming `.csv`, `.npy`, or `.mat`
    waveform burst from `data/live_inbox`, preventing truncated mid-flush DAQ read errors.

Usage:
    python -m vectoguard.edge_daemon --inbox data/live_inbox --source-id Spindle_01 --fs 25600
"""
from __future__ import annotations

import argparse
import logging
import shutil
import time
from pathlib import Path
from typing import Optional

from vectoguard.engine import DataPacket, Domain, VectoGuardEngine
from vectoguard.iso_diagnostics import DEFAULT_ISO_CLASS
from vectoguard.simulation import parse_uploaded_waveform

log = logging.getLogger("vectoguard.edge_daemon")

VALID_SUFFIXES = {".csv", ".npy", ".mat"}
IGNORE_SUFFIXES = {".tmp", ".part", ".partial", ".swp", ".lock"}


def is_file_stable_and_ready(file_path: Path, stability_wait_s: float = 0.05) -> bool:
    """
    Field-Hardening Safeguard 5:
      1. Reject temporary/partial filenames or hidden files.
      2. Confirm file exists, has size > 0, and byte size is unchanged after `stability_wait_s`.
    """
    name_low = file_path.name.lower()
    if name_low.startswith((".", "~", "_")):
        return False
    for bad_sfx in IGNORE_SUFFIXES:
        if name_low.endswith(bad_sfx):
            return False
    if file_path.suffix.lower() not in VALID_SUFFIXES:
        return False

    try:
        if not file_path.is_file():
            return False
        size_1 = file_path.stat().st_size
        if size_1 <= 0:
            return False
        time.sleep(max(0.01, float(stability_wait_s)))
        if not file_path.exists():
            return False
        size_2 = file_path.stat().st_size
        return size_1 == size_2 and size_2 > 0
    except OSError:
        return False


class EdgeIngestionDaemon:
    """Headless industrial edge collector feeding VectoGuardEngine from a DAQ spool folder."""

    def __init__(
        self,
        engine: VectoGuardEngine,
        inbox_dir: str | Path,
        source_id: str = "Mill_Motor_01",
        dataset_domain: str = "CWRU",
        fs: float = 25600.0,
        f_shaft: float = 24.7,
        win_size: int = 4096,
        bearing_preset: str = "6205_6206_8_9_ball",
        iso_class: str = DEFAULT_ISO_CLASS,
        auto_track_rpm: bool = True,
    ):
        self.engine = engine
        self.inbox_dir = Path(inbox_dir)
        self.processed_dir = self.inbox_dir / "processed"
        self.failed_dir = self.inbox_dir / "failed"
        self.inbox_dir.mkdir(parents=True, exist_ok=True)
        self.processed_dir.mkdir(parents=True, exist_ok=True)
        self.failed_dir.mkdir(parents=True, exist_ok=True)

        self.source_id = source_id
        self.dataset_domain = dataset_domain
        self.fs = float(fs)
        self.f_shaft = float(f_shaft)
        self.win_size = int(win_size)
        self.bearing_preset = bearing_preset
        self.iso_class = iso_class
        self.auto_track_rpm = bool(auto_track_rpm)
        self.tick_idx = 0

    def process_single_file(self, file_path: Path) -> list:
        """Safely ingest one stable DAQ burst file and process up to 4 windows through VectoGuardEngine."""
        if not is_file_stable_and_ready(file_path):
            return []

        results = []
        try:
            raw_bytes = file_path.read_bytes()
            ch1, ch2 = parse_uploaded_waveform(raw_bytes, file_path.name)
            n_total = len(ch1)
            if n_total < 512:
                raise ValueError(f"Burst too short ({n_total} samples)")

            w_len = min(self.win_size, n_total)
            n_wins = min(4, max(1, n_total // w_len))
            for i in range(n_wins):
                self.tick_idx += 1
                logical_ts = float(self.tick_idx) * (float(w_len) / self.fs)
                s = i * w_len
                w1 = ch1[s : s + w_len]
                w2 = ch2[s : s + w_len] if (ch2 is not None and len(ch2) >= s + w_len) else None
                pkt = DataPacket(
                    timestamp=logical_ts,
                    domain=Domain.SENSOR,
                    source_id=self.source_id,
                    values=w1,
                    metadata={
                        "tick": self.tick_idx,
                        "tick_idx": self.tick_idx,
                        "sensor_mode": "universal_3class",
                        "enable_dual_channel": True,
                        "use_online_calibration": True,
                        "persist_calibration": True,
                        "auto_track_rpm": self.auto_track_rpm,
                        "bearing_preset": self.bearing_preset,
                        "iso_class": self.iso_class,
                        "ch2_values": w2,
                        "ch2_is_baseband": False,
                        "dataset": self.dataset_domain,
                        "sample_rate": self.fs,
                        "f_shaft": self.f_shaft,
                    },
                )
                res = self.engine.process_packet(pkt)
                if res is not None:
                    results.append(res)

            dest = self.processed_dir / file_path.name
            shutil.move(str(file_path), str(dest))
        except Exception as e:
            log.warning("EdgeIngestionDaemon failed processing %s: %s", file_path.name, e)
            try:
                if file_path.exists():
                    shutil.move(str(file_path), str(self.failed_dir / file_path.name))
            except Exception as move_exc:
                log.warning("EdgeIngestionDaemon failed moving %s to failed_dir: %s", file_path.name, move_exc)
        return results

    def scan_once(self) -> list:
        """Scan inbox directory once and process all stable burst files in chronological order."""
        all_results = []
        for fp in sorted(self.inbox_dir.iterdir()):
            if fp.is_file():
                all_results.extend(self.process_single_file(fp))
        return all_results


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    parser = argparse.ArgumentParser(description="VectoGuard-PK Industrial Edge Ingestion Daemon")
    parser.add_argument("--models-dir", default="models", help="Path to models directory")
    parser.add_argument("--inbox", default="data/live_inbox", help="Directory to watch for DAQ bursts")
    parser.add_argument("--source-id", default="Mill_Motor_01", help="Machine asset ID")
    parser.add_argument("--fs", type=float, default=25600.0, help="Sampling rate in Hz")
    parser.add_argument("--f-shaft", type=float, default=24.7, help="Nominal shaft frequency in Hz")
    parser.add_argument("--poll-sec", type=float, default=1.0, help="Folder poll interval in seconds")
    args = parser.parse_args()

    eng = VectoGuardEngine(args.models_dir)
    eng.initialize()
    eng.start()
    daemon = EdgeIngestionDaemon(
        engine=eng,
        inbox_dir=args.inbox,
        source_id=args.source_id,
        fs=args.fs,
        f_shaft=args.f_shaft,
    )
    log.info("EdgeIngestionDaemon started watching %s for asset %s", args.inbox, args.source_id)
    try:
        while True:
            res_list = daemon.scan_once()
            for r in res_list:
                log.info(
                    "[%s] sev=%s | pred=%s | HI=%.1f%% (%s) | ISO=%s | %s",
                    r.source_id,
                    r.severity,
                    r.predicted_class,
                    r.features.get("health_index_pct", 100.0),
                    r.features.get("rul_display", ""),
                    r.features.get("iso_zone_label", ""),
                    r.features.get("mechanical_cause", ""),
                )
            time.sleep(max(0.2, args.poll_sec))
    except KeyboardInterrupt:
        log.info("EdgeIngestionDaemon stopped.")


if __name__ == "__main__":
    main()

