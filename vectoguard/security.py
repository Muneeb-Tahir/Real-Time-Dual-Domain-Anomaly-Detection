"""
VectoGuard-PK Security & Runtime Resource-Bound Hardening Module (Phase 5).

Provides:
  1. SHA-256 cryptographic integrity verification for ALL model checkpoints (`models/checksums.json`)
     raising hard `SecurityError` on missing manifest, missing entry, or hash mismatch.
  2. Strict `torch.load(..., weights_only=True)` loader (`safe_torch_load_weights_only`).
  3. Restricted allowlist unpickler (`RestrictedCheckpointUnpickler` + `safe_pickle_load`)
     blocking arbitrary code execution (`os`, `subprocess`, `builtins.eval/exec/open/__import__`, etc.).
  4. `BoundedLRUTTLCache`: thread-safe LRU + TTL bounded dictionary preventing unbounded memory
     growth in long-running industrial edge and cloud daemons.
"""
from __future__ import annotations

import hashlib
import json
import logging
import pickle
import threading
import time
from collections import OrderedDict
from collections.abc import Iterator, MutableMapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import torch

log = logging.getLogger("vectoguard.security")


class SecurityError(RuntimeError):
    """Raised when a model artifact fails SHA-256 verification or restricted unpickling."""


# ---------------------------------------------------------------------------
# 1. SHA-256 Manifest Verification
# ---------------------------------------------------------------------------
DEFAULT_MANIFEST_NAME = "checksums.json"

_CHECKPOINT_EXTS = (".pt", ".pth", ".pkl", ".zip", ".onnx", ".safetensors")


def compute_sha256(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute lowercase hexadecimal SHA-256 digest of a file."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Checkpoint file not found: {p}")
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while True:
            buf = f.read(chunk_size)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest().lower()


def _resolve_manifest_and_key(
    path: Path,
    manifest_path: Optional[str | Path] = None,
    models_root: Optional[str | Path] = None,
) -> tuple[Path, str]:
    p = path.resolve()
    if manifest_path is not None:
        mp = Path(manifest_path).resolve()
        root = Path(models_root).resolve() if models_root is not None else mp.parent
    else:
        # Walk up up to 3 levels looking for checksums.json (handles models/ and models/cloud/)
        mp = None
        root = None
        if models_root is not None:
            cand_root = Path(models_root).resolve()
            cand_mp = cand_root / DEFAULT_MANIFEST_NAME
            if cand_mp.exists():
                mp, root = cand_mp, cand_root
        if mp is None:
            for parent in [p.parent, p.parent.parent, p.parent.parent.parent]:
                cand = parent / DEFAULT_MANIFEST_NAME
                if cand.exists():
                    mp, root = cand, parent
                    break
        if mp is None:
            root = Path(models_root).resolve() if models_root is not None else p.parent
            mp = root / DEFAULT_MANIFEST_NAME

    try:
        rel_key = p.relative_to(root).as_posix()
    except ValueError:
        rel_key = p.name
    return mp, rel_key


def load_checksum_manifest(manifest_path: str | Path) -> dict[str, str]:
    """Load SHA-256 manifest from JSON file."""
    mp = Path(manifest_path)
    if not mp.is_file():
        raise SecurityError(
            f"Missing SHA-256 integrity manifest: {mp}. Refusing to load unverified checkpoint."
        )
    try:
        raw = json.loads(mp.read_text(encoding="utf-8"))
    except Exception as exc:
        raise SecurityError(f"Corrupt SHA-256 manifest at {mp}: {exc}") from exc

    files_map = raw.get("files", raw) if isinstance(raw, dict) else {}
    if not isinstance(files_map, dict):
        raise SecurityError(f"Invalid SHA-256 manifest format in {mp}")
    return {str(k).replace("\\", "/"): str(v).strip().lower() for k, v in files_map.items()}


def verify_checkpoint_sha256(
    path: str | Path,
    manifest_path: Optional[str | Path] = None,
    models_root: Optional[str | Path] = None,
) -> str:
    """
    Verify a checkpoint's SHA-256 digest against `checksums.json`.
    Raises `SecurityError` on missing manifest, missing key, or digest mismatch.
    """
    p = Path(path).resolve()
    if not p.is_file():
        raise FileNotFoundError(f"Checkpoint file does not exist: {p}")

    mp, rel_key = _resolve_manifest_and_key(p, manifest_path=manifest_path, models_root=models_root)
    manifest = load_checksum_manifest(mp)

    expected = manifest.get(rel_key)
    if expected is None:
        # Also check basename if file sits directly in manifest root
        expected = manifest.get(p.name) if p.parent == mp.parent else None
    if expected is None:
        raise SecurityError(
            f"Unregistered checkpoint '{rel_key}' not present in SHA-256 manifest {mp}. "
            f"Refusing to deserialize untrusted artifact."
        )

    actual = compute_sha256(p)
    if actual != expected:
        raise SecurityError(
            f"SHA-256 INTEGRITY FAILURE for '{rel_key}': expected={expected[:16]}..., "
            f"actual={actual[:16]}.... Possible tampering or corruption; load aborted."
        )
    return actual


def generate_checksum_manifest(
    models_dir: str | Path,
    manifest_path: Optional[str | Path] = None,
    include_config_json: bool = True,
) -> dict[str, str]:
    """Scan models_dir recursively and write deterministic SHA-256 manifest."""
    root = Path(models_dir).resolve()
    mp = Path(manifest_path).resolve() if manifest_path is not None else (root / DEFAULT_MANIFEST_NAME)
    entries: dict[str, str] = {}
    for fp in sorted(root.rglob("*")):
        if not fp.is_file():
            continue
        if fp.resolve() == mp:
            continue
        name_l = fp.name.lower()
        if name_l.endswith(".bak"):
            continue
        is_ckpt = any(name_l.endswith(ext) for ext in _CHECKPOINT_EXTS)
        is_cfg = include_config_json and name_l.endswith(".config.json")
        if is_ckpt or is_cfg:
            rel = fp.resolve().relative_to(root).as_posix()
            entries[rel] = compute_sha256(fp)

    payload = {
        "schema_version": "1.0",
        "algorithm": "sha256",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_files": len(entries),
        "files": entries,
    }
    mp.write_text(json.dumps(payload, indent=2, sort_keys=False), encoding="utf-8")
    log.info("Wrote SHA-256 manifest (%d artifacts) to %s", len(entries), mp)
    return entries


# ---------------------------------------------------------------------------
# 2. Safe PyTorch Loader (strict weights_only=True)
# ---------------------------------------------------------------------------
def safe_torch_load_weights_only(
    path: str | Path,
    map_location: Any = "cpu",
    manifest_path: Optional[str | Path] = None,
    models_root: Optional[str | Path] = None,
) -> Any:
    """
    Verify SHA-256 digest and load pure PyTorch tensor checkpoint with `weights_only=True`.
    Never allows arbitrary pickle execution.
    """
    verify_checkpoint_sha256(path, manifest_path=manifest_path, models_root=models_root)
    return torch.load(str(path), map_location=map_location, weights_only=True)


# ---------------------------------------------------------------------------
# 3. Restricted Allowlist Unpickler (for sklearn/XGBoost/conformal bundles)
# ---------------------------------------------------------------------------
_ALLOWED_MODULE_PREFIXES = (
    "numpy",
    "scipy",
    "sklearn",
    "xgboost",
    "lightgbm",
    "vectoguard",
    "collections",
    "copyreg",
    "copy_reg",
    "_codecs",
    "codecs",
    "datetime",
    "pathlib",
    "fractions",
    "decimal",
    "numbers",
    "functools",
    "operator",
    "re",
    "typing",
    "joblib",
    "pandas",
)

_ALLOWED_BUILTINS = frozenset({
    "dict",
    "list",
    "tuple",
    "set",
    "frozenset",
    "slice",
    "complex",
    "bytes",
    "bytearray",
    "str",
    "int",
    "float",
    "bool",
    "object",
    "range",
    "type",
})

_BLOCKED_MODULES = frozenset({
    "os",
    "posix",
    "nt",
    "sys",
    "subprocess",
    "shutil",
    "socket",
    "http",
    "urllib",
    "ctypes",
    "importlib",
    "runpy",
    "webbrowser",
    "pty",
    "commands",
    "popen2",
    "eval",
    "exec",
})


class RestrictedCheckpointUnpickler(pickle.Unpickler):
    """
    Strict allowlist Unpickler for SHA-256-verified scikit-learn / XGBoost / VectoGuard bundles.
    Blocks arbitrary OS/command execution globals even if a manifest key were compromised.
    """

    def find_class(self, module: str, name: str) -> Any:
        # Legacy __main__ remap for HealthyBaselineScaler / MulticlassProbCalibrator / SplitConformalClassifier
        if module == "__main__":
            if name == "HealthyBaselineScaler":
                from vectoguard.sensor_pipeline import HealthyBaselineScaler
                return HealthyBaselineScaler
            if name == "MulticlassProbCalibrator":
                from vectoguard.conformal import MulticlassProbCalibrator
                return MulticlassProbCalibrator
            if name == "SplitConformalClassifier":
                from vectoguard.conformal import SplitConformalClassifier
                return SplitConformalClassifier
            if name == "ConformalAnomalyDetector":
                from vectoguard.conformal import ConformalAnomalyDetector
                return ConformalAnomalyDetector
            raise SecurityError(f"Blocked untrusted __main__ class in pickle: __main__.{name}")

        top_mod = module.split(".", 1)[0]
        if top_mod in _BLOCKED_MODULES:
            raise SecurityError(f"Blocked dangerous module in pickle: {module}.{name}")

        if module == "builtins":
            if name not in _ALLOWED_BUILTINS:
                raise SecurityError(f"Blocked dangerous builtin in pickle: builtins.{name}")
            return super().find_class(module, name)

        if any(module == p or module.startswith(p + ".") for p in _ALLOWED_MODULE_PREFIXES):
            # Explicitly block dangerous callables even inside otherwise allowed stdlib helpers
            if module == "functools" and name not in ("partial",):
                raise SecurityError(f"Blocked functools symbol in pickle: {module}.{name}")
            if module == "operator" and name not in ("attrgetter", "itemgetter", "methodcaller"):
                raise SecurityError(f"Blocked operator symbol in pickle: {module}.{name}")
            return super().find_class(module, name)

        raise SecurityError(f"Blocked non-allowlisted class in pickle: {module}.{name}")


def safe_pickle_load(
    path: str | Path,
    manifest_path: Optional[str | Path] = None,
    models_root: Optional[str | Path] = None,
) -> Any:
    """
    Verify SHA-256 digest and deserialize via `RestrictedCheckpointUnpickler`.
    Raises `SecurityError` on hash mismatch, missing entry, or non-allowlisted class.
    """
    verify_checkpoint_sha256(path, manifest_path=manifest_path, models_root=models_root)
    with open(path, "rb") as f:
        return RestrictedCheckpointUnpickler(f).load()


# ---------------------------------------------------------------------------
# 4. Bounded LRU + TTL Cache (Prevents Long-Running Server Memory Leaks)
# ---------------------------------------------------------------------------
class BoundedLRUTTLCache(MutableMapping):
    """
    Thread-safe bounded LRU cache with per-entry TTL expiration.
    Drop-in replacement for unbounded `dict` stores indexed by `source_id` / `(source_id, rpm_bin, ch_idx)`.
    """

    def __init__(self, max_size: int = 500, ttl_seconds: Optional[float] = 86400.0):
        if max_size < 1:
            raise ValueError("max_size must be >= 1")
        self.max_size = int(max_size)
        self.ttl_seconds = float(ttl_seconds) if ttl_seconds is not None else None
        self._data: OrderedDict[Any, tuple[float, Any]] = OrderedDict()
        self._lock = threading.RLock()
        self.evictions: int = 0
        self.expirations: int = 0

    def _is_expired(self, ts: float, now: float) -> bool:
        return (self.ttl_seconds is not None) and ((now - ts) > self.ttl_seconds)

    def _purge_expired_locked(self, now: Optional[float] = None) -> None:
        if self.ttl_seconds is None:
            return
        t_now = time.monotonic() if now is None else now
        expired_keys = [k for k, (ts, _) in self._data.items() if (t_now - ts) > self.ttl_seconds]
        for k in expired_keys:
            self._data.pop(k, None)
            self.expirations += 1

    def __getitem__(self, key: Any) -> Any:
        with self._lock:
            now = time.monotonic()
            item = self._data.get(key)
            if item is None:
                raise KeyError(key)
            ts, val = item
            if self._is_expired(ts, now):
                del self._data[key]
                self.expirations += 1
                raise KeyError(key)
            self._data.move_to_end(key)
            self._data[key] = (now, val)
            return val

    def __setitem__(self, key: Any, value: Any) -> None:
        with self._lock:
            now = time.monotonic()
            if key in self._data:
                self._data.move_to_end(key)
                self._data[key] = (now, value)
                return
            self._purge_expired_locked(now)
            while len(self._data) >= self.max_size:
                self._data.popitem(last=False)
                self.evictions += 1
            self._data[key] = (now, value)

    def __delitem__(self, key: Any) -> None:
        with self._lock:
            del self._data[key]

    def __contains__(self, key: object) -> bool:
        with self._lock:
            item = self._data.get(key)
            if item is None:
                return False
            ts, _ = item
            if self._is_expired(ts, time.monotonic()):
                del self._data[key]
                self.expirations += 1
                return False
            return True

    def __iter__(self) -> Iterator[Any]:
        with self._lock:
            self._purge_expired_locked()
            return iter(list(self._data.keys()))

    def __len__(self) -> int:
        with self._lock:
            self._purge_expired_locked()
            return len(self._data)

    def pop(self, key: Any, *default: Any) -> Any:
        with self._lock:
            if key in self._data:
                _, val = self._data.pop(key)
                return val
            if default:
                return default[0]
            raise KeyError(key)

    def clear(self) -> None:
        with self._lock:
            self._data.clear()

    def stats(self) -> dict[str, Any]:
        with self._lock:
            self._purge_expired_locked()
            return {
                "size": len(self._data),
                "max_size": self.max_size,
                "ttl_seconds": self.ttl_seconds,
                "evictions": self.evictions,
                "expirations": self.expirations,
            }
