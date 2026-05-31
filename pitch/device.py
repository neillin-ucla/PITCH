"""Device selection and reproducibility helpers shared across PITCH pipelines.

All torch work (MLP training, Captum Integrated Gradients) goes through
``pick_device`` so a single ``--device`` flag controls CPU vs. Apple MPS vs.
CUDA.  The default ``auto`` prefers a GPU when one is present and silently
falls back to CPU, so the same script runs unchanged on a laptop or a
GPU box.
"""
from __future__ import annotations

import os
import random

import numpy as np
import torch


def pick_device(pref: str = "auto") -> torch.device:
    """Resolve a device preference string into a ``torch.device``.

    Parameters
    ----------
    pref : {"auto", "cpu", "mps", "cuda"}
        ``auto`` (default) prefers MPS (Apple Silicon) then CUDA, else CPU.
        Any explicit value is honoured when that backend is available, and
        falls back to CPU otherwise.
    """
    pref = (pref or "auto").lower()
    if pref == "cpu":
        return torch.device("cpu")
    if pref in ("mps", "auto") and torch.backends.mps.is_available():
        return torch.device("mps")
    if pref in ("cuda", "auto") and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def set_seed(seed: int = 42) -> None:
    """Seed Python, NumPy and torch RNGs for reproducible runs."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def describe_device(device: torch.device) -> str:
    """Human-readable one-liner for logging which backend is in use."""
    if device.type == "mps":
        return "Apple MPS (GPU)"
    if device.type == "cuda":
        name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CUDA"
        return f"CUDA ({name})"
    return "CPU"
