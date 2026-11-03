"""Mask post-processing, fusion and artifact persistence."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from services.core.logging import get_logger
from services.core.utils import artifact_uri, imwrite

logger = get_logger(__name__)


def to_uint8(mask: np.ndarray) -> np.ndarray:
    arr = np.asarray(mask, dtype=np.float32)
    if arr.max() <= 1.0 + 1e-6:
        arr = arr * 255.0
    return np.clip(arr, 0, 255).astype(np.uint8)


def binarize(mask: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    arr = np.asarray(mask, dtype=np.float32)
    if arr.max() <= 1.0 + 1e-6:
        arr = arr * 255.0
    return (arr >= threshold * 255.0).astype(np.uint8)


def fuse_masks(masks: List[np.ndarray], weights: Optional[List[float]] = None) -> np.ndarray:
    """Weighted-average fusion of masks of identical shape."""
    if not masks:
        return np.zeros((0, 0), dtype=np.float32)
    shape = masks[0].shape
    weights = weights or [1.0] * len(masks)
    acc = np.zeros(shape, dtype=np.float64)
    total = 0.0
    for mask, weight in zip(masks, weights):
        arr = np.asarray(mask, dtype=np.float32)
        if arr.shape != shape:
            resized = _resize_nearest(arr, shape)
        else:
            resized = arr
        if resized.max() > 1.0 + 1e-6:
            resized = resized / 255.0
        acc += resized * float(weight)
        total += float(weight)
    return (acc / max(total, 1e-9)).astype(np.float32)


def _resize_nearest(arr: np.ndarray, shape: Tuple[int, int]) -> np.ndarray:
    import cv2

    return cv2.resize(arr, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)


#: Localisation maps carry a convolution-border bias: measured on clean inputs
#: the outermost 3 px averaged 5–15× the interior anomaly score, which paints a
#: bright frame around every heat-map (and can push a clean image over the
#: "suspicious" threshold). The band is treated as unreliable rather than as
#: evidence; the raw mask is still saved for analysis.
BORDER_MARGIN_PX = 16


def attenuate_border(
    mask: np.ndarray, margin: int = BORDER_MARGIN_PX
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Zero the outer ``margin`` px of a localisation map.

    Returns ``(attenuated_mask, info)`` where ``info`` records how much of the
    map's total score lived in that band, so the report can say the band was
    ignored instead of silently hiding pixels.
    """
    arr = np.asarray(mask, dtype=np.float32)
    if arr.size == 0:
        return arr, {"border_margin_px": 0, "border_score_share": 0.0}
    if arr.max() > 1.0 + 1e-6:
        arr = arr / 255.0
    margin = max(0, int(margin))
    h, w = arr.shape[:2]
    if margin * 2 >= min(h, w):
        margin = max(0, min(h, w) // 8)
    if margin == 0:
        return arr, {"border_margin_px": 0, "border_score_share": 0.0}

    total = float(arr.sum()) or 1e-9
    band = np.zeros_like(arr, dtype=bool)
    band[:margin, :] = band[-margin:, :] = True
    band[:, :margin] = band[:, -margin:] = True
    share = float(arr[band].sum()) / total

    out = arr.copy()
    out[band] = 0.0
    return out, {"border_margin_px": margin, "border_score_share": round(share, 4)}


def mask_statistics(mask: np.ndarray, threshold: float = 0.5) -> Dict[str, float]:
    arr = np.asarray(mask, dtype=np.float32)
    if arr.size == 0:
        return {
            "coverage": 0.0,
            "centroid_x": 0.0,
            "centroid_y": 0.0,
            "component_count": 0,
            "largest_component_ratio": 0.0,
            "edge_ratio": 0.0,
        }
    if arr.max() > 1.0 + 1e-6:
        arr = arr / 255.0
    binary = arr >= threshold
    total = float(binary.size)
    coverage = float(binary.sum()) / total

    ys, xs = np.nonzero(binary)
    if xs.size:
        cx = float(xs.mean()) / max(1, arr.shape[1])
        cy = float(ys.mean()) / max(1, arr.shape[0])
    else:
        cx = cy = 0.0

    component_count = 0
    largest_ratio = 0.0
    try:
        import cv2

        num, labels, stats, _ = cv2.connectedComponentsWithStats(
            binary.astype(np.uint8), connectivity=8
        )
        component_count = max(0, num - 1)
        if component_count > 0:
            largest = int(stats[1:, cv2.CC_STAT_AREA].max())
            largest_ratio = largest / max(1.0, float(binary.sum()))
    except Exception:
        pass

    edge_ratio = 0.0
    try:
        import cv2

        edges = cv2.Canny((arr * 255).astype(np.uint8), 50, 150)
        edge_ratio = float((edges > 0).sum()) / total
    except Exception:
        pass

    return {
        "coverage": round(coverage, 6),
        "centroid_x": round(cx, 4),
        "centroid_y": round(cy, 4),
        "component_count": component_count,
        "largest_component_ratio": round(largest_ratio, 4),
        "edge_ratio": round(edge_ratio, 6),
    }


def apply_mask_overlay(
    image: np.ndarray, mask: np.ndarray, alpha: float = 0.55, color: Tuple[int, int, int] = (255, 0, 0)
) -> np.ndarray:
    """Blend a colour overlay of the mask onto an RGB image."""
    import cv2

    arr = np.asarray(mask, dtype=np.float32)
    if arr.max() > 1.0 + 1e-6:
        arr = arr / 255.0
    if arr.shape[:2] != image.shape[:2]:
        arr = cv2.resize(arr, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_LINEAR)
    heat = cv2.applyColorMap((arr * 255).astype(np.uint8), cv2.COLORMAP_JET)
    heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
    mask3 = np.repeat(arr[:, :, None], 3, axis=2)
    overlay = (image.astype(np.float32) * (1 - alpha * mask3) + heat.astype(np.float32) * (alpha * mask3))
    return np.clip(overlay, 0, 255).astype(np.uint8)


def _artifact_uri(path: Path) -> str:
    """Public URI of an artefact, preserving the job-id directory segment."""
    return artifact_uri(path)


def blend_overlay(image: np.ndarray, mask: np.ndarray, max_alpha: float = 0.62) -> np.ndarray:
    """Blend a JET heat-map over the original pixels.

    A bare heat-map is a blue field: the reader cannot tell what the photo shows,
    let alone whether the flagged region lines up with a face, a text overlay or
    a seam. The overlay keeps the original visible and tints only where the map
    responds, with alpha following the score so calm areas stay clean.
    """
    import cv2

    src = np.asarray(image)
    if src.dtype != np.uint8:
        src = np.clip(src * 255.0 if src.max() <= 1.0 + 1e-6 else src, 0, 255).astype(np.uint8)
    if src.ndim == 2:
        src = cv2.cvtColor(src, cv2.COLOR_GRAY2BGR)
    arr = np.asarray(mask, dtype=np.float32)
    if arr.max() > 1.0 + 1e-6:
        arr = arr / 255.0
    arr = np.clip(arr, 0.0, 1.0)
    if arr.shape[:2] != src.shape[:2]:
        arr = cv2.resize(arr, (src.shape[1], src.shape[0]), interpolation=cv2.INTER_LINEAR)
    heat = cv2.applyColorMap((arr * 255).astype(np.uint8), cv2.COLORMAP_JET)
    alpha = (arr * max_alpha)[..., None]
    blended = src.astype(np.float32) * (1.0 - alpha) + heat.astype(np.float32) * alpha
    return np.clip(blended, 0, 255).astype(np.uint8)


def save_mask_artifacts(
    mask: Optional[np.ndarray],
    out_dir: Path,
    stem: str,
    image: Optional[np.ndarray] = None,
) -> Dict[str, str]:
    """Persist ``<stem>_mask.png``, ``_heatmap.png`` and (if ``image`` given) ``_overlay.png``."""
    import cv2

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    artifacts: Dict[str, str] = {}
    if mask is None or np.asarray(mask).size == 0:
        return artifacts

    arr = np.asarray(mask, dtype=np.float32)
    if arr.max() > 1.0 + 1e-6:
        arr = arr / 255.0
    if arr.ndim == 3:
        arr = arr[:, :, 0]

    mask_path = out_dir / f"{stem}_mask.png"
    imwrite(mask_path, (arr * 255).astype(np.uint8))
    artifacts["mask_uri"] = _artifact_uri(mask_path)

    heat = cv2.applyColorMap((arr * 255).astype(np.uint8), cv2.COLORMAP_JET)
    heat_path = out_dir / f"{stem}_heatmap.png"
    imwrite(heat_path, heat)
    artifacts["heatmap_uri"] = _artifact_uri(heat_path)

    if image is not None:
        overlay_path = out_dir / f"{stem}_overlay.png"
        try:
            imwrite(overlay_path, blend_overlay(image, arr))
            artifacts["overlay_uri"] = _artifact_uri(overlay_path)
        except Exception:  # pragma: no cover - overlay is cosmetic
            pass

    return artifacts


def overlay_from_mask(
    image: np.ndarray, mask: np.ndarray, out_dir: Path, stem: str
) -> str:
    """Save an overlay image and return its uri."""
    import cv2

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    overlay = apply_mask_overlay(image, mask)
    path = out_dir / f"{stem}_overlay.png"
    imwrite(path, cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
    return _artifact_uri(path)
