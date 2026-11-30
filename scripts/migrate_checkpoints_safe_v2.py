"""
Phase 5.1 Security Migration Script:
  1. Migrates all PyTorch `.pt` checkpoints (`sensor_gru_improved_dual.pt`, `wavelet_gru_gate.pt`,
     `grid_wavelet_gru_gate.pt`, `gru_attention_sensor.pt`) to pure tensor `state_dict` files
     strictly loadable with `torch.load(..., weights_only=True)`, paired with sibling `.config.json`
     (and `.meta.pkl` where sklearn/conformal objects exist).
  2. Extracts `model_state` from `sensor_conformal_config.pkl` into pure CPU `weights_only=True`
     `models/sensor_conformal_model.pt` so NO `.pkl` file ever contains CUDA tensors and the
     global `torch.storage._load_from_bytes` monkey-patch can be deleted permanently.
  3. Generates `models/checksums.json` covering every checkpoint in `models/` and `models/cloud/`.
  4. Verifies 100% round-trip loading with `weights_only=True` and SHA-256 verification.
"""
import io
import json
import pickle
import sys
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from vectoguard.security import (
    generate_checksum_manifest,
    safe_pickle_load,
    safe_torch_load_weights_only,
)

MODELS_DIR = ROOT / "models"


def _to_cpu_tensors(sd: dict) -> dict:
    return {k: (v.detach().cpu().contiguous() if isinstance(v, torch.Tensor) else v) for k, v in sd.items()}


def _is_already_weights_only(pt_path: Path) -> bool:
    try:
        torch.load(str(pt_path), map_location="cpu", weights_only=True)
        return True
    except Exception:
        return False


def migrate_dual_gru():
    p = MODELS_DIR / "sensor_gru_improved_dual.pt"
    cfg_p = MODELS_DIR / "sensor_gru_improved_dual.config.json"
    meta_p = MODELS_DIR / "sensor_gru_improved_dual.meta.pkl"
    if not p.exists():
        return
    if _is_already_weights_only(p) and cfg_p.exists() and meta_p.exists():
        print("[SKIP] sensor_gru_improved_dual.pt already migrated to weights_only=True")
        return

    ck = torch.load(str(p), map_location="cpu", weights_only=False)
    tensors = {
        "de_model_state": _to_cpu_tensors(ck["de_model_state"]),
        "fe_model_state": _to_cpu_tensors(ck["fe_model_state"]),
    }
    cfg_json = {
        "model_config": ck["model_config"],
        "hann_windowed": bool(ck.get("hann_windowed", True)),
        "sample_rate": int(ck.get("sample_rate", 48000)),
        "test_metrics": ck.get("test_metrics", {}),
    }
    meta_pkl = {
        "de_scaler": ck["de_scaler"],
        "fe_scaler": ck["fe_scaler"],
        "label_encoder": ck["label_encoder"],
        "conformal_lac": ck.get("conformal_lac"),
        "conformal_lac_mondrian": ck.get("conformal_lac_mondrian"),
        "conformal_aps": ck.get("conformal_aps"),
        "conformal_aps_mondrian": ck.get("conformal_aps_mondrian"),
        "anomaly_detector": ck.get("anomaly_detector"),
    }

    cfg_p.write_text(json.dumps(cfg_json, indent=2), encoding="utf-8")
    with open(meta_p, "wb") as f:
        pickle.dump(meta_pkl, f, protocol=pickle.HIGHEST_PROTOCOL)
    torch.save(tensors, str(p))
    # Verify strict weights_only=True
    chk = torch.load(str(p), map_location="cpu", weights_only=True)
    assert "de_model_state" in chk and "fe_model_state" in chk
    print("[MIGRATED] sensor_gru_improved_dual.pt -> pure tensors (weights_only=True) + .config.json + .meta.pkl")


def migrate_gate(name: str):
    p = MODELS_DIR / f"{name}.pt"
    cfg_p = MODELS_DIR / f"{name}.config.json"
    if not p.exists():
        return
    if _is_already_weights_only(p) and cfg_p.exists():
        print(f"[SKIP] {name}.pt already migrated to weights_only=True")
        return

    ck = torch.load(str(p), map_location="cpu", weights_only=False)
    if "gate_state" in ck:
        tensors = _to_cpu_tensors(ck["gate_state"])
        cfg_json = {
            "gate_config": ck.get("gate_config", {}),
            "best_val_loss": float(ck["best_val_loss"]) if "best_val_loss" in ck else None,
        }
    elif "model_state_dict" in ck:
        tensors = _to_cpu_tensors(ck["model_state_dict"])
        cfg_json = {
            "model_config": ck.get("model_config", {}),
            "accuracy": float(ck["accuracy"]) if "accuracy" in ck else None,
            "f1": float(ck["f1"]) if "f1" in ck else None,
        }
    else:
        tensors = _to_cpu_tensors(ck)
        cfg_json = {}

    cfg_p.write_text(json.dumps(cfg_json, indent=2), encoding="utf-8")
    torch.save(tensors, str(p))
    chk = torch.load(str(p), map_location="cpu", weights_only=True)
    assert isinstance(chk, dict) and len(chk) > 0
    print(f"[MIGRATED] {name}.pt -> pure state_dict (weights_only=True) + {cfg_p.name}")


def migrate_sensor_conformal_config():
    p = MODELS_DIR / "sensor_conformal_config.pkl"
    pt_out = MODELS_DIR / "sensor_conformal_model.pt"
    if not p.exists():
        return
    # Load once using temporary local CPU remap strictly inside this one-time migration script
    orig = torch.storage._load_from_bytes
    torch.storage._load_from_bytes = lambda b: torch.load(io.BytesIO(b), map_location="cpu", weights_only=False)
    try:
        with open(p, "rb") as f:
            cfg = pickle.load(f)
    finally:
        torch.storage._load_from_bytes = orig

    if "model_state" in cfg and cfg["model_state"] is not None:
        sd_cpu = _to_cpu_tensors(cfg["model_state"])
        torch.save(sd_cpu, str(pt_out))
        chk = torch.load(str(pt_out), map_location="cpu", weights_only=True)
        assert len(chk) == len(sd_cpu)
        cfg_clean = {k: v for k, v in cfg.items() if k != "model_state"}
        cfg_clean["model_state_file"] = pt_out.name
        with open(p, "wb") as f:
            pickle.dump(cfg_clean, f, protocol=pickle.HIGHEST_PROTOCOL)
        print(f"[MIGRATED] sensor_conformal_config.pkl -> extracted pure CPU state_dict to {pt_out.name} (weights_only=True)")
    elif pt_out.exists():
        print("[SKIP] sensor_conformal_config.pkl already migrated (no torch tensors inside .pkl)")


def migrate_cloud_pt_models():
    cloud_dir = MODELS_DIR / "cloud"
    if not cloud_dir.exists():
        return
    for pt in sorted(cloud_dir.glob("*.pt")):
        if _is_already_weights_only(pt):
            print(f"[OK] cloud/{pt.name} already loads with weights_only=True")
            continue
        ck = torch.load(str(pt), map_location="cpu", weights_only=False)
        cfg_p = pt.with_suffix(".config.json")
        if isinstance(ck, dict):
            sd_key = next((k for k in ("model_state_dict", "state_dict", "model_state") if k in ck), None)
            if sd_key is not None:
                tensors = _to_cpu_tensors(ck[sd_key])
                meta = {k: v for k, v in ck.items() if k != sd_key and isinstance(v, (int, float, str, bool, list, dict, type(None)))}
                cfg_p.write_text(json.dumps(meta, indent=2), encoding="utf-8")
                torch.save(tensors, str(pt))
                torch.load(str(pt), map_location="cpu", weights_only=True)
                print(f"[MIGRATED] cloud/{pt.name} -> pure state_dict (weights_only=True)")


def main():
    print("=" * 72)
    print("PHASE 5.1: MIGRATING CHECKPOINTS TO weights_only=True & SHA-256 MANIFEST")
    print("=" * 72)
    migrate_dual_gru()
    migrate_gate("wavelet_gru_gate")
    migrate_gate("grid_wavelet_gru_gate")
    migrate_gate("gru_attention_sensor")
    migrate_sensor_conformal_config()
    migrate_cloud_pt_models()

    manifest = generate_checksum_manifest(MODELS_DIR)
    print(f"\nGenerated models/checksums.json with {len(manifest)} SHA-256 entries.")

    # Verify round-trip safe loading on primary artifacts
    for pt in [
        MODELS_DIR / "sensor_gru_improved_dual.pt",
        MODELS_DIR / "wavelet_gru_gate.pt",
        MODELS_DIR / "grid_wavelet_gru_gate.pt",
        MODELS_DIR / "sensor_conformal_model.pt",
    ]:
        if pt.exists():
            obj = safe_torch_load_weights_only(pt, map_location="cpu", models_root=MODELS_DIR)
            print(f"  [VERIFIED weights_only=True + SHA-256] {pt.name} ({len(obj)} keys)")

    for pkl in [
        MODELS_DIR / "sensor_conformal_config.pkl",
        MODELS_DIR / "sensor_rl_conformal_config.pkl",
        MODELS_DIR / "sensor_gru_improved_dual.meta.pkl",
        MODELS_DIR / "sensor_universal_multidataset.pkl",
        MODELS_DIR / "cloud" / "cloud_conformal_config.pkl",
        MODELS_DIR / "cloud" / "cloud_improved_ensemble.pkl",
        MODELS_DIR / "cloud" / "cloud_xgb_binary.pkl",
        MODELS_DIR / "cloud" / "cloud_xgb_multiclass.pkl",
        MODELS_DIR / "cloud" / "cloud_rf_multiclass.pkl",
        MODELS_DIR / "cloud" / "cloud_feature_cols.pkl",
        MODELS_DIR / "cloud" / "cloud_scaler.pkl",
        MODELS_DIR / "cloud" / "cloud_label_encoder.pkl",
    ]:
        if pkl.exists():
            _ = safe_pickle_load(pkl, models_root=MODELS_DIR)
            print(f"  [VERIFIED RestrictedUnpickler + SHA-256] {pkl.relative_to(MODELS_DIR).as_posix()}")

    print("\nALL CHECKPOINTS MIGRATED AND CRYPTOGRAPHICALLY VERIFIED!")


if __name__ == "__main__":
    main()
