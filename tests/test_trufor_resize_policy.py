"""Unit tests for TruFor resize_policy helpers (no GPU / no weights)."""

from __future__ import annotations

import numpy as np
import pytest

from services.image_forensics.trufor_adapter import (
    prepare_trufor_input,
    restore_trufor_map,
)


def test_none_policy_is_bit_exact_no_pad():
    rgb = np.zeros((100, 130, 3), dtype=np.uint8)
    out, meta = prepare_trufor_input(rgb, "none")
    assert meta["policy"] == "none"
    assert meta["orig_hw"] == [100, 130]
    assert meta["scale"] == 1.0
    assert meta["pad"] == [0, 0, 0, 0]
    assert meta["input_hw"] == [100, 130]
    assert out.shape == (100, 130, 3)
    assert float(out.max()) <= 1.0 + 1e-6


def test_short_side_512_upscales_thumbnail():
    rgb = np.full((256, 320, 3), 40, dtype=np.uint8)
    out, meta = prepare_trufor_input(rgb, "short_side_512")
    assert meta["scale"] == pytest.approx(2.0)
    assert min(meta["scaled_hw"]) == 512
    assert meta["input_hw"][0] % 32 == 0
    assert meta["input_hw"][1] % 32 == 0
    assert out.shape[0] == meta["input_hw"][0]


def test_short_side_512_downscales_large():
    rgb = np.zeros((1024, 768, 3), dtype=np.uint8)
    out, meta = prepare_trufor_input(rgb, "short_side_512")
    assert min(meta["scaled_hw"]) == 512
    assert meta["scale"] == pytest.approx(512 / 768)
    assert out.shape[0] % 32 == 0


def test_min_side_512_only_upscales():
    large = np.zeros((800, 600, 3), dtype=np.uint8)
    _, meta_l = prepare_trufor_input(large, "min_side_512")
    assert meta_l["scale"] == 1.0  # already ≥512

    small = np.zeros((200, 300, 3), dtype=np.uint8)
    _, meta_s = prepare_trufor_input(small, "min_side_512")
    assert meta_s["scale"] == pytest.approx(512 / 200)
    assert min(meta_s["scaled_hw"]) == 512


def test_restore_map_roundtrip():
    rgb = np.zeros((200, 300, 3), dtype=np.uint8)
    _, meta = prepare_trufor_input(rgb, "short_side_512")
    ih, iw = meta["input_hw"]
    # Synthetic map: 1.0 inside the unpadded region, 0 on pad.
    amap = np.zeros((ih, iw), dtype=np.float32)
    sh, sw = meta["scaled_hw"]
    amap[:sh, :sw] = 1.0
    restored = restore_trufor_map(amap, meta)
    assert restored.shape == (200, 300)
    assert float(restored.mean()) == pytest.approx(1.0, abs=1e-3)


def test_unknown_policy_raises():
    with pytest.raises(ValueError, match="unknown resize_policy"):
        prepare_trufor_input(np.zeros((64, 64, 3), dtype=np.uint8), "magic")


def test_native_grid8_pads_without_scaling():
    # 250×250 → pad to 256×256 (multiple of 8), scale stays 1.
    rgb = np.zeros((250, 250, 3), dtype=np.uint8)
    out, meta = prepare_trufor_input(rgb, "native_grid8")
    assert meta["scale"] == 1.0
    assert meta["align"] == 8
    assert out.shape[0] % 8 == 0 and out.shape[1] % 8 == 0
    assert meta["input_hw"] == [256, 256]
    assert meta["orig_hw"] == [250, 250]
