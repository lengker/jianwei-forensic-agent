"""Unit tests for physical pseudo-pixel AI forensics (zero false positives on crisp pixel art)."""
from __future__ import annotations

import cv2
import numpy as np

from services.image_forensics.stylized_aigc import pseudo_pixel_physics


def _make_crisp_pixel_art(block: int = 6, grid_n: int = 96, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    palette = rng.integers(0, 255, size=(24, 3), dtype=np.uint8)
    grid = palette[rng.integers(0, 24, size=(grid_n, grid_n))]
    for _ in range(30):
        x0, y0 = rng.integers(0, grid_n - 16, size=2)
        grid[y0 : y0 + 14, x0 : x0 + 14] = palette[rng.integers(0, 24)]
    return np.repeat(np.repeat(grid, block, axis=0), block, axis=1)


def test_crisp_genuine_pixel_art_never_triggers_png_or_jpeg():
    for blk in (4, 6, 8):
        img = _make_crisp_pixel_art(block=blk, seed=blk)
        out_png = pseudo_pixel_physics(img)
        assert out_png["detected"] is False
        assert out_png["blur_edge"] < 0.15

        _, buf = cv2.imencode(
            ".jpg",
            cv2.cvtColor(img, cv2.COLOR_RGB2BGR),
            [int(cv2.IMWRITE_JPEG_QUALITY), 80],
        )
        img_q80 = cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        out_q80 = pseudo_pixel_physics(img_q80)
        assert out_q80["detected"] is False


def test_diffused_pseudo_pixel_art_is_detected():
    # Simulate diffusion-rendered pseudo-pixel art: anisotropic (7x6) grid + Gaussian edge blur
    rng = np.random.default_rng(42)
    palette = rng.integers(20, 240, size=(20, 3), dtype=np.uint8)
    grid = palette[rng.integers(0, 20, size=(80, 80))]
    for _ in range(40):
        x0, y0 = rng.integers(0, 64, size=2)
        grid[y0 : y0 + 12, x0 : x0 + 12] = palette[rng.integers(0, 20)]
    aniso = np.repeat(np.repeat(grid, 6, axis=0), 7, axis=1)
    # VAE/diffusion multi-pixel edge blur + subtle micro-gradient noise inside blocks
    blurred = cv2.GaussianBlur(aniso, (5, 5), sigmaX=1.35)
    noise = rng.normal(0, 2.2, size=blurred.shape)
    pseudo_ai = np.clip(blurred.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    out = pseudo_pixel_physics(pseudo_ai)
    assert out["detected"] is True
    assert out["score"] >= 0.55
    assert out["blur_edge"] >= 0.45


def test_natural_camera_texture_never_triggers():
    rng = np.random.default_rng(99)
    h, w = 512, 512
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    smooth = 128.0 + 40.0 * np.sin(xx / 43.0) * np.cos(yy / 51.0)
    natural = np.clip(np.stack([smooth, smooth * 0.95, smooth * 1.05], axis=-1) + rng.normal(0, 6.0, (h, w, 3)), 0, 255).astype(np.uint8)
    out = pseudo_pixel_physics(natural)
    assert out["detected"] is False
    assert out["score"] == 0.0
