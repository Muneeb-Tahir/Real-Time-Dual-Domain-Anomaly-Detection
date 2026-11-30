"""
Automated security, cryptographic integrity, Pydantic v2 schema, bounded LRU/TTL cache,
and static code-quality verification tests.
"""
import io
import pickle
import re
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from pydantic import ValidationError

from vectoguard.schemas import CloudPacketSchema, SensorPacketSchema
from vectoguard.security import (
    BoundedLRUTTLCache,
    RestrictedCheckpointUnpickler,
    SecurityError,
    safe_pickle_load,
    safe_torch_load_weights_only,
)


def test_sha256_tamper_rejected_for_pt_and_pkl(project_root):
    with tempfile.TemporaryDirectory() as tmpd:
        tmp = Path(tmpd)
        shutil.copy2(project_root / "models" / "checksums.json", tmp / "checksums.json")
        shutil.copy2(project_root / "models" / "wavelet_gru_gate.pt", tmp / "wavelet_gru_gate.pt")
        shutil.copy2(project_root / "models" / "sensor_rl_conformal_config.pkl", tmp / "sensor_rl_conformal_config.pkl")

        # Tamper 1 byte in .pt
        raw_pt = bytearray((tmp / "wavelet_gru_gate.pt").read_bytes())
        raw_pt[-1] ^= 0xFF
        (tmp / "wavelet_gru_gate.pt").write_bytes(bytes(raw_pt))
        with pytest.raises(SecurityError):
            safe_torch_load_weights_only(tmp / "wavelet_gru_gate.pt", models_root=tmp)

        # Tamper 1 byte in .pkl
        raw_pkl = bytearray((tmp / "sensor_rl_conformal_config.pkl").read_bytes())
        raw_pkl[-1] ^= 0xFF
        (tmp / "sensor_rl_conformal_config.pkl").write_bytes(bytes(raw_pkl))
        with pytest.raises(SecurityError):
            safe_pickle_load(tmp / "sensor_rl_conformal_config.pkl", models_root=tmp)

        # Unregistered artifact
        (tmp / "unregistered.pkl").write_bytes(pickle.dumps({"x": 1}))
        with pytest.raises(SecurityError):
            safe_pickle_load(tmp / "unregistered.pkl", models_root=tmp)


def test_restricted_unpickler_blocks_rce_payload():
    class _Evil:
        def __reduce__(self):
            import os
            return (os.system, ("echo pwned",))

    payload = pickle.dumps(_Evil())
    with pytest.raises(SecurityError):
        RestrictedCheckpointUnpickler(io.BytesIO(payload)).load()


def test_all_primary_pt_models_load_with_weights_only_true(project_root):
    for rel in [
        "sensor_gru_improved_dual.pt",
        "wavelet_gru_gate.pt",
        "grid_wavelet_gru_gate.pt",
        "sensor_conformal_model.pt",
    ]:
        p = project_root / "models" / rel
        if p.exists():
            obj = safe_torch_load_weights_only(p, map_location="cpu", models_root=project_root / "models")
            assert isinstance(obj, dict) and len(obj) > 0


def test_pydantic_v2_schemas_reject_invalid_packets():
    valid_sig = np.sin(np.linspace(0, 10, 512))
    ok = SensorPacketSchema(source_id="m1", timestamp=1.0, values=valid_sig, sample_rate=48000.0, physical_unit="m/s^2")
    assert np.allclose(ok.values_in_g(), valid_sig / 9.80665)

    for bad in [
        dict(source_id="m", timestamp=1.0, values=np.full(512, np.nan), sample_rate=48000.0),
        dict(source_id="m", timestamp=1.0, values=np.ones(64), sample_rate=48000.0),
        dict(source_id="m", timestamp=1.0, values=np.ones(512), sample_rate=-10.0),
        dict(source_id="m", timestamp=1.0, values=np.ones(512), sample_rate=48000.0, physical_unit="amps"),
    ]:
        with pytest.raises(ValidationError):
            SensorPacketSchema(**bad)

    for bad_cloud in [
        dict(source_id="s", timestamp=1.0, values=pd.DataFrame({"cpu": [np.nan], "mem": [np.nan]})),
        dict(source_id="s", timestamp=1.0, values=pd.DataFrame({"cpu": [0.0], "mem": [0.0]})),
    ]:
        with pytest.raises(ValidationError):
            CloudPacketSchema(**bad_cloud)


def test_bounded_lru_ttl_cache_eviction_and_expiry():
    c = BoundedLRUTTLCache(max_size=10, ttl_seconds=0.20)
    for i in range(25):
        c[f"k{i}"] = i
    assert len(c) == 10
    assert c.evictions == 15
    assert "k24" in c and "k0" not in c
    time.sleep(0.25)
    assert len(c) == 0
    assert c.expirations >= 10


def test_static_security_and_exception_hygiene(project_root):
    for fp in sorted((project_root / "vectoguard").glob("*.py")):
        txt = fp.read_text(encoding="utf-8")
        assert "weights_only=False" not in txt, f"Found weights_only=False in {fp.name}"
        assert "_load_from_bytes" not in txt, f"Found torch.storage._load_from_bytes patch in {fp.name}"
        if fp.name != "security.py":
            assert "pickle.load(" not in txt, f"Found unverified pickle.load in {fp.name}"
        assert not re.search(r"except\s+[^:\n]+:\s*\n\s*pass\b", txt), f"Found silent except:pass in {fp.name}"

    bat_txt = (project_root / "run_classroom_demo.bat").read_text(encoding="utf-8")
    assert "legion" not in bat_txt.lower()
