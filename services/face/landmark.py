"""Facial landmark estimation."""

from __future__ import annotations

from typing import Any, List, Optional

import numpy as np

from services.core.logging import get_logger
from services.face.detector import Face

logger = get_logger(__name__)

# The 5-point arcface template used by InsightFace.
ARCFACE_TEMPLATE = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)


def estimate_landmarks(image: np.ndarray, face: Face) -> np.ndarray:
    """Estimate the five facial landmarks of a detected face.

    When the detector already provided landmarks they are returned directly.
    Otherwise a geometric approximation based on the face box is used, which is
    accurate enough for alignment and for the rPPG ROI.
    """
    if face.landmarks is not None and len(face.landmarks) >= 5:
        return np.asarray(face.landmarks, dtype=np.float32)[:5]

    x, y, w, h = face.box
    template = ARCFACE_TEMPLATE / 112.0  # normalise to a unit square

    landmarks = np.empty((5, 2), dtype=np.float32)
    landmarks[:, 0] = x + template[:, 0] * w
    landmarks[:, 1] = y + template[:, 1] * h
    return landmarks


def landmarks_from_alignment(
    image: np.ndarray,
    face: Face,
    size: int = 112,
) -> np.ndarray:
    """Same as :func:`estimate_landmarks` but returns coordinates in the
    aligned output frame."""
    landmarks = estimate_landmarks(image, face)
    return landmarks * (size / 112.0)


def iou(a: Face, b: Face) -> float:
    """Intersection over union of two face boxes."""
    ax1, ay1, ax2, ay2 = a.x, a.y, a.x + a.w, a.y + a.h
    bx1, by1, bx2, by2 = b.x, b.y, b.x + b.w, b.y + b.h
    ix = max(0, min(ax2, bx2) - max(ax1, bx1))
    iy = max(0, min(ay2, by2) - max(ay1, by1))
    intersection = ix * iy
    union = a.area + b.area - intersection
    return float(intersection / union) if union else 0.0


def detect_with_landmarks(image: np.ndarray, detector=None) -> List[Face]:
    """Detect faces and attach the estimated landmarks."""
    from services.face.detector import build_face_detector

    detector = detector or build_face_detector()
    faces = detector.detect(image)
    for face in faces:
        if face.landmarks is None:
            face.landmarks = estimate_landmarks(image, face)
    return faces
