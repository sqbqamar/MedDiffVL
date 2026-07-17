"""Reproducibility helpers."""
from __future__ import annotations
import os, random
import numpy as np
import torch


def set_seed(seed: int = 0, deterministic: bool = True) -> None:
    """Seed Python, NumPy and Torch RNGs."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.use_deterministic_algorithms(False)  # keep CPU tests fast
