"""Per-frame face appearance statistics used for deepfake heuristics."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from services.core.logging import get_logger

logger = get_logger(__name__)


def crop_faces(
    images: List[np.ndarray],
    detector=None,
    tracker=None,
    min_score: float = 0.4,
) -> List[Tuple[np.ndarray, Any]]:
    """Detect and crop the dominant face from each frame.

    Returns a list of ``(crop, face)`` tuples, one per frame that contained a
    face.
    """
    from services.face.detector import build_face_detector

    detector = detector or build_face_detector()
    crops: List[Tuple[np.ndarray, Any]] = []
    for image in images:
        faces = detector.detect(image)
        if not faces:
            continue
        if tracker is not None:
            faces = tracker.update(faces)
        face = max(faces, key=lambda f: f.area)
        if face.score < min_score:
            continue
        x, y, w, h = face.box
        crop = image[max(0, y): y + h, max(0, x): x + w]
        if crop.size == 0:
            continue
        crops.append((crop, face))
    return crops


def texture_statistics(crop: np.ndarray) -> Dict[str, float]:
    """High-frequency texture descriptors of a face crop."""
    import cv2

    gray = crop.astype(np.float32).mean(axis=2) if crop.ndim == 3 else crop.astype(np.float32)
    lap = cv2.Laplacian(gray, cv2.CV_32F)
    grad_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    magnitude = np.sqrt(grad_x**2 + grad_y**2)
    spectrum = np.abs(np.fft.fft2(gray))
    total = spectrum.sum() + 1e-12
    high = spectrum[spectrum > np.percentile(spectrum, 75)].sum()
    return {
        "laplacian_var": float(lap.var()),
        "gradient_mean": float(magnitude.mean()),
        "gradient_std": float(magnitude.std()),
        "texture_std": float(gray.std()),
        "high_freq_ratio": float(high / total),
        "spectral_flatness": float(
            np.exp(np.mean(np.log(spectrum + 1e-12))) / (np.mean(spectrum) + 1e-12)
        ),
    }


def frame_texture_stats(images: List[np.ndarray]) -> Dict[str, Any]:
    """Aggregate texture statistics over the frames of a video."""
    if not images:
        return {}

    stats: List[Dict[str, float]] = []
    for image in images:
        stats.append(texture_statistics(image))

    keys = list(stats[0].keys())
    arrays = {k: np.asarray([s[k] for s in stats], dtype=np.float64) for k in keys}

    texture_std = arrays["texture_std"]
    laplacian = arrays["laplacian_var"]
    mean_texture_std = float(texture_std.mean())

    # Local anomaly: how much does a frame deviate from the video's own norm?
    z = (laplacian - laplacian.mean()) / (laplacian.std() + 1e-9)
    local_anomaly = float(np.clip(np.abs(z) / 3.0, 0, 1).mean())

    return {
        "frame_count": len(images),
        "mean_texture_std": round(mean_texture_std, 6),
        "std_texture_std": round(float(texture_std.std()), 6),
        "mean_laplacian_var": round(float(laplacian.mean()), 6),
        "mean_high_freq_ratio": round(float(arrays["high_freq_ratio"].mean()), 6),
        "mean_spectral_flatness": round(float(arrays["spectral_flatness"].mean()), 6),
        "local_anomaly": round(local_anomaly, 6),
        "per_frame": stats,
    }


def frame_risk_profile(
    scores: List[float], times: List[float], step: float = 0.5
) -> List[Dict[str, float]]:
    """Convert a per-frame score list into a bucketed risk timeline."""
    if not scores:
        return []
    buckets: Dict[float, List[float]] = {}
    for t, s in zip(times, scores):
        key = round(t / step) * step
        buckets.setdefault(key, []).append(s)
    return [
        {
            "time": round(key, 3),
            "score": round(float(np.mean(vals)), 4),
            "peak": round(float(np.max(vals)), 4),
            "samples": len(vals),
        }
        for key, vals in sorted(buckets.items())
    ]
