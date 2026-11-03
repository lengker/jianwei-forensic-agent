"""Tests for the image-forensics adapters."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from services.core.registry import get_adapter


def _load(path: Path) -> np.ndarray:
    import cv2

    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    assert image is not None
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def test_trufor_adapter_produces_mask(sample_image: Path, tmp_path: Path):
    adapter = get_adapter("trufor")
    assert adapter is not None
    payload = {"image": _load(sample_image), "artifact_dir": tmp_path, "stem": "trufor"}
    result = adapter.run(payload)

    assert result.status == "ok"
    assert 0.0 <= result.fake_score <= 1.0
    assert result.mask_uri is not None
    assert (tmp_path / "trufor_mask.png").exists()


def test_clean_image_scores_lower_than_tampered(
    sample_image: Path, sample_tampered_image: Path, tmp_path: Path
):
    adapter = get_adapter("trufor")
    clean = adapter.run({"image": _load(sample_image), "artifact_dir": tmp_path, "stem": "a"})
    tampered = adapter.run(
        {"image": _load(sample_tampered_image), "artifact_dir": tmp_path, "stem": "b"}
    )
    assert tampered.fake_score > clean.fake_score


@pytest.mark.parametrize("tool", ["fft", "wavelet", "noise"])
def test_heuristic_adapters_run(tool: str, sample_image: Path, tmp_path: Path):
    adapter = get_adapter(tool)
    assert adapter is not None
    result = adapter.run(
        {"image": _load(sample_image), "artifact_dir": tmp_path, "stem": tool}
    )
    assert result.status == "ok"
    assert 0.0 <= result.fake_score <= 1.0
    assert result.metrics


def test_wavelet_discriminates_splice(
    sample_image: Path, sample_tampered_image: Path, tmp_path: Path
):
    adapter = get_adapter("wavelet")
    clean = adapter.run({"image": _load(sample_image), "artifact_dir": tmp_path, "stem": "c"})
    tampered = adapter.run(
        {"image": _load(sample_tampered_image), "artifact_dir": tmp_path, "stem": "d"}
    )
    assert tampered.fake_score > clean.fake_score


def test_adapter_contract(sample_image: Path):
    adapter = get_adapter("fft")
    result = adapter.run({"image": _load(sample_image)})
    # Every adapter must satisfy the unified output contract.
    assert result.tool == "fft"
    assert result.modality is not None
    assert result.backend in ("native", "heuristic")
    assert result.latency_ms >= 0
    assert 0.0 <= result.reliability_score <= 1.0
    assert isinstance(result.artifacts, list)
    assert isinstance(result.warnings, list)
