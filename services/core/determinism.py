"""Process-wide determinism helpers (M3-2 / D2).

Call ``enable_deterministic_mode()`` once at worker/API startup so torch / numpy /
OpenCV / hash seed stay fixed across twin runs of the same bytes.
"""
from __future__ import annotations

import os
import random
from typing import Optional

_ENABLED = False


def enable_deterministic_mode(seed: int = 0) -> None:
    """Pin RNG + thread counts. Safe to call repeatedly."""
    global _ENABLED
    os.environ.setdefault("PYTHONHASHSEED", str(seed))
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except Exception:
        pass
    try:
        import cv2

        cv2.setNumThreads(1)
        if hasattr(cv2, "setUseOptimized"):
            cv2.setUseOptimized(True)
    except Exception:
        pass
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except TypeError:
            try:
                torch.use_deterministic_algorithms(True)
            except Exception:
                pass
    except Exception:
        pass
    _ENABLED = True


def is_deterministic() -> bool:
    return _ENABLED


def sort_tool_results(results: list, key: str = "tool") -> list:
    """Stable order so thread-completion order cannot affect fusion."""
    return sorted(results, key=lambda r: getattr(r, key, "") or "")
