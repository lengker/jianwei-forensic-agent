"""Face alignment (similarity transform onto the arcface template)."""

from __future__ import annotations

from typing import Optional

import numpy as np

from services.core.logging import get_logger
from services.face.detector import Face
from services.face.landmark import ARCFACE_TEMPLATE, estimate_landmarks

logger = get_logger(__name__)


def align_face(
    image: np.ndarray,
    landmarks: np.ndarray,
    size: int = 112,
    mode: str = "arcface",
) -> np.ndarray:
    """Align a face onto the canonical template.

    Parameters
    ----------
    image : RGB uint8 image.
    landmarks : (5, 2) array of landmark positions in image coordinates.
    size : output size in pixels (112 or 224 are the common choices).
    mode : ``arcface`` (5-point) or ``similarity`` (scale/translate only).
    """
    import cv2

    template = ARCFACE_TEMPLATE.copy()
    if mode == "arcface":
        scale = size / 112.0
        template = template * scale
    else:
        template = template - template.mean(axis=0)
        template = template * (size / 112.0) + size / 2.0

    src = np.asarray(landmarks, dtype=np.float32)
    dst = template.astype(np.float32)

    try:
        matrix, _ = cv2.estimateAffinePartial2D(src, dst, method=cv2.LMEDS)
    except Exception as exc:
        logger.debug("affine estimation failed: %s", exc)
        matrix = None
    if matrix is None:
        # Fall back to a simple resize of the face box.
        return _resize_crop(image, landmarks, size)

    aligned = cv2.warpAffine(
        image,
        matrix,
        (size, size),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return aligned


def align_detected_face(image: np.ndarray, face: Face, size: int = 112) -> np.ndarray:
    """Convenience wrapper: detect landmarks then align."""
    landmarks = estimate_landmarks(image, face)
    return align_face(image, landmarks, size)


def _resize_crop(image: np.ndarray, landmarks: np.ndarray, size: int) -> np.ndarray:
    """Fallback alignment using the landmark bounding box."""
    import cv2

    x1, y1 = landmarks.min(axis=0)
    x2, y2 = landmarks.max(axis=0)
    margin = 0.25 * max(x2 - x1, y2 - y1)
    x1 = max(0, int(x1 - margin))
    y1 = max(0, int(y1 - margin))
    x2 = min(image.shape[1], int(x2 + margin))
    y2 = min(image.shape[0], int(y2 + margin))
    if x2 <= x1 or y2 <= y1:
        return np.zeros((size, size, 3), dtype=np.uint8)
    return cv2.resize(image[y1:y2, x1:x2], (size, size), interpolation=cv2.INTER_LINEAR)


def face_roi(image: np.ndarray, face: Face, scale: float = 1.3) -> np.ndarray:
    """Crop an enlarged region around a detected face."""
    import cv2

    x, y, w, h = face.box
    cx, cy = face.center
    half_w = int(w * scale / 2)
    half_h = int(h * scale / 2)
    x1 = max(0, int(cx - half_w))
    y1 = max(0, int(cy - half_h))
    x2 = min(image.shape[1], int(cx + half_w))
    y2 = min(image.shape[0], int(cy + half_h))
    if x2 <= x1 or y2 <= y1:
        return np.zeros((1, 1, 3), dtype=np.uint8)
    return image[y1:y2, x1:x2]
