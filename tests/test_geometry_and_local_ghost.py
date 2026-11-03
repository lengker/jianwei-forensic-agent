"""F-1 / F-3 unit checks for geometry cues and local ghost anomaly maps."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from services.image_forensics.geometry_cues import (
    combined_geometry_score,
    ghost_anomaly_map,
    mask_anomaly_iou,
    sobel_periodogram_score,
)


def _synthetic_jpeg_like(h: int = 256, w: int = 256, period: int = 8) -> np.ndarray:
    """Gray field with a faint period-8 grid (stand-in for JPEG blockiness)."""
    yy, xx = np.mgrid[0:h, 0:w]
    base = 120 + 20 * np.sin(xx / 17.0) * np.cos(yy / 13.0)
    grid = (((xx % period) == 0) | ((yy % period) == 0)).astype(np.float32) * 18.0
    noise = np.random.RandomState(0).randn(h, w) * 2.0
    return np.clip(base + grid + noise, 0, 255).astype(np.float32)


def test_sobel_periodogram_runs():
    gray = _synthetic_jpeg_like()
    out = sobel_periodogram_score(gray)
    assert "geometry_score" in out
    assert 0.0 <= out["geometry_score"] <= 1.0


def test_combined_geometry_score_keys():
    out = combined_geometry_score(_synthetic_jpeg_like())
    assert "resample_score" in out
    assert out["resample_axis"] == "bas"


def test_ghost_anomaly_map_highlights_outlier_block():
    block = np.zeros((16, 16), dtype=np.float32)
    block[4:8, 4:8] = 10.0  # far from modal 0
    anomaly, stats = ghost_anomaly_map(block, sweep_len=15)
    assert anomaly.shape == (16, 16)
    assert stats["anomaly_peak"] > 0.5
    assert stats["anomaly_area"] > 0.0
    assert stats["local_inconsistency"] > 0.0


def test_mask_anomaly_iou_overlap():
    anomaly = np.zeros((32, 32), dtype=np.float32)
    anomaly[8:24, 8:24] = 1.0
    mask = np.zeros((32, 32), dtype=np.float32)
    mask[10:22, 10:22] = 1.0
    iou = mask_anomaly_iou(anomaly, mask, anomaly_thr=0.5, mask_thr=0.5)
    assert iou > 0.3


def test_compression_emits_local_stats(tmp_path: Path):
    from services.core.registry import get_adapter

    adapter = get_adapter("compression")
    assert adapter is not None
    rgb = np.random.RandomState(1).randint(0, 255, (192, 192, 3), dtype=np.uint8)
    # Bake a mild JPEG so ghost has something to chew on.
    import cv2

    from services.core.utils import imread, imwrite

    src = tmp_path / "q50.jpg"
    imwrite(src, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 50])
    bgr = imread(src, cv2.IMREAD_COLOR)
    assert bgr is not None
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    result = adapter.run(
        {"image": rgb, "source_path": str(src), "artifact_dir": tmp_path / "art", "stem": "compression"}
    )
    assert result.role == "conditioning"
    assert "local_inconsistency" in (result.metrics or {})
    assert "anomaly_area" in (result.metrics or {})
    assert (tmp_path / "art" / "compression_ghost_anomaly.npy").exists()
