"""CAT-Net JPEG-domain tensor builder (no GPU / no full weights required)."""
from __future__ import annotations

import numpy as np

from services.image_forensics._catnet_preprocess import (
    build_catnet_inputs,
    jpegio_available,
    jpeglib_available,
)


def test_build_catnet_inputs_shapes():
    rng = np.random.default_rng(0)
    img = rng.integers(0, 255, size=(120, 160, 3), dtype=np.uint8)
    image_t, qtable, meta = build_catnet_inputs(img, input_size=256, jpeg_quality=70)
    # Native-res path: 8-aligned canvas, not forced square pad.
    assert image_t.shape[0] == 1 and image_t.shape[1] == 3 + 21
    assert image_t.shape[2] % 8 == 0 and image_t.shape[3] % 8 == 0
    assert qtable.shape == (1, 1, 8, 8)
    assert "jpegio" in meta
    # Prefer true JPEG coeffs (jpegio / jpeglib); else block-DCT fallback.
    if meta.get("jpegio") or meta.get("jpeglib"):
        assert meta.get("fallback") is None
    elif not jpegio_available() and not jpeglib_available():
        assert meta.get("fallback") == "block_dct_y"
