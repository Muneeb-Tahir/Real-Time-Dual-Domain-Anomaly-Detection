"""
VectoGuard-PK Global Reproducibility Utility (Phase 5.3).

Deterministically seeds Python `random`, NumPy, PyTorch CPU/CUDA RNGs, and cuDNN/Torch
deterministic algorithms so all training, calibration, and audit runs are reproducible.
"""
from __future__ import annotations

import os
import random
import numpy as np
import torch


def seed_everything(seed: int = 42, deterministic_torch: bool = True) -> dict:
    """Lock all stochastic sources to a fixed integer seed."""
    s = int(seed)
    os.environ["PYTHONHASHSEED"] = str(s)
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(s)
        torch.cuda.manual_seed_all(s)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    if deterministic_torch and hasattr(torch, "use_deterministic_algorithms"):
        torch.use_deterministic_algorithms(True, warn_only=True)
    return {
        "seed": s,
        "deterministic_torch": bool(deterministic_torch),
        "cuda_available": bool(torch.cuda.is_available()),
    }
