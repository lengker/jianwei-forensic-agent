"""Confidence-weighted ensemble localization mask across gated image operators.

Combines pixel-level probability maps from `trufor`, `fasnet`, and `mvssnet`
weighted by `(gate_weight * reliability_score)` and applies Method 1.6 BAA
border attenuation + adaptive alpha overlay visualization.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import cv2
import numpy as np

from schemas.forensic_result import ToolResult
from services.core.gates import decide as gate_decide
from services.core.logging import get_logger
from services.core.utils import imread
from services.image_forensics.mask_processor import attenuate_border, save_mask_artifacts

logger = get_logger(__name__)

LOCALISER_TOOLS = ("trufor", "fasnet", "mvssnet")


def build_ensemble_localization(
    results: Sequence[ToolResult],
    image_rgb: Optional[np.ndarray],
    artifact_dir: Path,
    stem: str = "ensemble",
) -> Dict[str, Any]:
    """Fuse masks from gated native localisers and persist ensemble artifacts."""
    if image_rgb is None or image_rgb.size == 0:
        return {}
    h, w = int(image_rgb.shape[0]), int(image_rgb.shape[1])

    acc = np.zeros((h, w), dtype=np.float32)
    total_w = 0.0
    used_tools: List[str] = []

    for r in results:
        if r.tool not in LOCALISER_TOOLS:
            continue
        if (r.status or "ok").lower() not in ("ok", "") or r.backend != "native":
            continue
        gd = gate_decide(r.tool)
        if not gd.passed or gd.weight <= 0:
            continue
        if not r.mask_uri:
            continue

        raw_p = str(r.mask_uri).replace("artifact://", "")
        cand = Path(raw_p)
        if not cand.is_absolute() or not cand.exists():
            cand = Path(artifact_dir) / Path(raw_p).name
        if not cand.exists():
            continue

        m_gray = imread(cand, cv2.IMREAD_GRAYSCALE)
        if m_gray is None or m_gray.size == 0:
            continue
        m_f = m_gray.astype(np.float32) / 255.0
        if m_f.shape[:2] != (h, w):
            m_f = cv2.resize(m_f, (w, h), interpolation=cv2.INTER_LINEAR)

        w_i = float(gd.weight) * max(0.1, float(r.reliability_score))
        acc += w_i * m_f
        total_w += w_i
        used_tools.append(r.tool)

    if total_w <= 0.0 or len(used_tools) < 2:
        return {}

    fused_mask = np.clip(acc / total_w, 0.0, 1.0)
    fused_mask, _ = attenuate_border(fused_mask)
    rgb01 = image_rgb.astype(np.float32) / 255.0 if float(image_rgb.max()) > 1.5 else image_rgb.astype(np.float32)
    uris = save_mask_artifacts(fused_mask, Path(artifact_dir), stem, image=rgb01)
    return {
        "tools": used_tools,
        "area_ratio": round(float((fused_mask >= 0.5).mean()), 6),
        "peak": round(float(fused_mask.max()), 6),
        **uris,
    }
