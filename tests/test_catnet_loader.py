"""CAT-Net loader must fail loud when weights are missing."""

from __future__ import annotations

from pathlib import Path

import pytest

from services.image_forensics._catnet_loader import resolve_catnet_checkpoint


def test_resolve_catnet_checkpoint_missing(tmp_path: Path):
    with pytest.raises(RuntimeError, match="CAT-Net checkpoint missing"):
        resolve_catnet_checkpoint(tmp_path)


def test_resolve_catnet_checkpoint_finds_weights(tmp_path: Path):
    target = tmp_path / "weights" / "CAT_full_v2.pth.tar"
    target.parent.mkdir(parents=True)
    target.write_bytes(b"stub")
    assert resolve_catnet_checkpoint(tmp_path) == target
