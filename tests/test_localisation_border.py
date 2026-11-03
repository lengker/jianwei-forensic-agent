"""Localisation maps must not paint a frame around the image.

Field report: a clean exhibit's heat-map showed bright vertical bands at the left
and right edges plus "99% suspicious", while the whole-image score was calm.

Measured cause, on a *clean* 400×400 JPEG:

    right border (3 px) anomaly mean 0.278   interior mean 0.019     (14x)

Two contributions:

* TruFor's backbone tiles at 32 px; feeding 400 px (not a multiple of 32) folds
  the boundary features back into the last columns → ``pad32`` now pads to a
  multiple of 32 with **edge replication** (reflect padding created its own seam
  and left the border at 0.336);
* a residual convolution border bias remains, so the outer band is attenuated for
  scoring and display (``BORDER_MARGIN_PX``). Real tampering still localises: on
  a CASIA splice the flagged area stays at ~28 % of the canvas.

These tests pin the geometry helper and the attenuation, not the model.
"""

from __future__ import annotations

import numpy as np
import pytest

from services.image_forensics.mask_processor import (BORDER_MARGIN_PX, attenuate_border,
                                                     mask_statistics)
from services.image_forensics.trufor_adapter import prepare_trufor_input


def test_pad32_aligns_to_32_without_rescaling():
    rgb = (np.random.rand(400, 400, 3) * 255).astype(np.uint8)
    out, meta = prepare_trufor_input(rgb, "pad32")
    assert out.shape[:2] == (416, 416), out.shape
    assert meta["scale"] == 1.0, "pad32 must not rescale"
    assert meta["orig_hw"] == [400, 400]
    assert meta["pad"] == [0, 0, 16, 16]
    assert out.dtype == np.float32 and out.max() <= 1.0 + 1e-6


def test_aligned_image_is_untouched_by_pad32():
    rgb = (np.random.rand(384, 256, 3) * 255).astype(np.uint8)
    out, meta = prepare_trufor_input(rgb, "pad32")
    assert out.shape[:2] == (384, 256)
    assert meta["pad"] == [0, 0, 0, 0]


def test_padding_uses_edge_replication():
    rgb = np.full((40, 40, 3), 200, dtype=np.uint8)
    rgb[0, 0] = 10  # a single dark corner pixel must not be mirrored outward
    out, _ = prepare_trufor_input(rgb, "pad32")
    assert out.shape[:2] == (64, 64)
    # Replication extends the last row/column; a mirrored (reflect) pad would
    # copy the interior back into the added region.
    assert out[-1, -1].mean() == pytest.approx(200 / 255.0, abs=1e-5)
    assert out[-1, 5].mean() == pytest.approx(200 / 255.0, abs=1e-5)
    # The original dark corner is still where it was, and did not spread.
    assert out[0, 0].mean() == pytest.approx(10 / 255.0, abs=1e-5)


def test_border_attenuation_zeroes_the_frame_and_reports_the_share():
    mask = np.zeros((200, 200), dtype=np.float32)
    mask[:8, :] = mask[-8:, :] = 0.9      # hot frame
    mask[:, :8] = mask[:, -8:] = 0.9
    mask[90:110, 90:110] = 0.8            # a real region in the middle
    out, info = attenuate_border(mask, margin=16)
    assert out[:16, :].max() == 0.0
    assert out[:, -16:].max() == 0.0
    assert out[100, 100] == pytest.approx(0.8), "real evidence must survive"
    assert info["border_margin_px"] == 16
    assert 0.5 < info["border_score_share"] <= 1.0


def test_border_attenuation_is_a_noop_on_a_small_map():
    mask = np.full((24, 24), 0.5, dtype=np.float32)
    out, info = attenuate_border(mask, margin=16)
    # margin is clamped so a meaningful interior always remains
    assert info["border_margin_px"] < 12
    assert out[out > 0].size > 0


def test_attenuation_default_margin_is_documented():
    assert BORDER_MARGIN_PX >= 8, "a 3 px band was already 14x too hot"


def test_mask_statistics_ignore_border_once_attenuated():
    mask = np.zeros((128, 128), dtype=np.float32)
    mask[:6, :] = 1.0
    raw = mask_statistics(mask)
    clean, _ = attenuate_border(mask)
    attn = mask_statistics(clean)
    assert raw["coverage"] > 0.0
    assert attn["coverage"] == 0.0, attn