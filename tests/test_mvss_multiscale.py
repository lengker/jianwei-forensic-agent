"""MVSS multi-scale helpers (no GPU)."""

from __future__ import annotations

import numpy as np

from services.image_forensics.mvss_adapter import MVSSNetAdapter


def test_fuse_scale_masks_max_and_mean():
    a = np.array([[0.1, 0.9], [0.2, 0.3]], dtype=np.float32)
    b = np.array([[0.5, 0.2], [0.8, 0.1]], dtype=np.float32)
    mx = MVSSNetAdapter._fuse_scale_masks([a, b], how="max")
    mn = MVSSNetAdapter._fuse_scale_masks([a, b], how="mean")
    assert abs(float(mx[0, 1]) - 0.9) < 1e-5
    assert abs(float(mx[1, 0]) - 0.8) < 1e-5
    assert abs(float(mn[0, 0]) - 0.3) < 1e-5


def test_fuse_mean_value():
    a = np.ones((2, 2), dtype=np.float32) * 0.2
    b = np.ones((2, 2), dtype=np.float32) * 0.4
    mn = MVSSNetAdapter._fuse_scale_masks([a, b], how="mean")
    assert abs(float(mn.mean()) - 0.3) < 1e-5


def test_resolve_scales_payload_overrides():
    adapter = MVSSNetAdapter.__new__(MVSSNetAdapter)
    adapter.options = {
        "scale_policy": "single",
        "input_size": 512,
        "multi_scales": [384, 512, 768],
    }
    assert adapter._resolve_scales({}) == [512]
    assert adapter._resolve_scales({"scale_policy": "multi"}) == [384, 512, 768]
    assert adapter._resolve_scales({"scales": [256, 512]}) == [256, 512]
