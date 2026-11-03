"""The unvalidated double-JPEG cue must never drive the sensitivity axis.

Regression: the ghost double-compression score fires at 1.0 on *single-encoded*
camera JPEGs. While the operator folded it into `encode_generations` (and the
fusion promoted `double > 0.5` to `generations = 2`), every JPEG input landed in
the degraded band — so `genuine` could never be emitted, clean originals
included, and the published clean numbers (90.7 / 79.4) were unreachable at
runtime. A cue that is explicitly "diagnostic only" may not gate verdicts.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from schemas.forensic_result import Modality, ToolResult
from services.orchestrator.evidence_fusion import estimate_sensitivity, fuse


def _thresholds():
    from services.core.config import get_settings

    return get_settings().thresholds


def test_single_encoded_camera_jpeg_is_not_treated_as_recompressed():
    profile = {
        "quality_estimate": 84.0,
        "quality_source": "container",
        "encode_generations": 1,
        "double_compression_score": 1.0,  # noisy diagnostic, must be ignored
    }
    result = estimate_sensitivity(profile, {"image"}, _thresholds())
    assert result["axis"] == "quality"
    assert result["expected_tpr"] > 0.6, result
    assert result["quality"] == 84.0


def test_recompressed_input_still_lands_in_the_degraded_band():
    profile = {
        "quality_estimate": 50.0,
        "quality_source": "ghost",
        "encode_generations": 1,
        "double_compression_score": 1.0,
    }
    result = estimate_sensitivity(profile, {"image"}, _thresholds())
    assert result["expected_tpr"] <= 0.2, result


def test_lossless_original_without_quality_keeps_the_clean_band():
    """A TIFF/BMP/PNG original has no JPEG history — it must not read as unknown.

    The lossless half of the CASIA clean test set is what produced 90.7 / 79.4;
    banning `genuine` for those inputs would make the published claim false.
    """
    profile = {
        "quality_estimate": -1.0,
        "container_format": "TIFF",
        "encode_generations": 0,
    }
    result = estimate_sensitivity(profile, {"image"}, _thresholds())
    assert result["axis"] == "container_lossless"
    assert result["expected_tpr"] > 0.6


def test_recompressed_png_still_reads_as_degraded():
    profile = {
        "quality_estimate": 50.0,
        "container_format": "PNG",
        "encode_generations": 1,
    }
    result = estimate_sensitivity(profile, {"image"}, _thresholds())
    assert result["expected_tpr"] <= 0.2


def test_operator_caps_generations_at_one(sample_image: Path):
    """A clean camera JPEG must report at most one generation."""
    import cv2

    from services.core.registry import get_adapter
    from services.core.utils import imread

    image = cv2.cvtColor(imread(sample_image), cv2.COLOR_BGR2RGB)
    result = get_adapter("compression").run(
        {"image": image, "source_path": str(sample_image)}
    )
    metrics = result.metrics or {}
    assert metrics.get("encode_generations") in (0, 1), metrics.get(
        "encode_generations"
    )
    # The diagnostic may still fire; it just must not be promoted.
    if float(metrics.get("double_compression_score") or 0) > 0.5:
        assert metrics.get("encode_generations") == 1


def test_clean_original_can_be_declared_genuine(tmp_path: Path, sample_image: Path):
    """End-to-end: a low-score clean input clears the sensitivity floor."""
    import cv2

    from services.core.registry import get_adapter
    from services.core.utils import imread

    image = cv2.cvtColor(imread(sample_image), cv2.COLOR_BGR2RGB)
    conditioning = get_adapter("compression").run(
        {"image": image, "source_path": str(sample_image)}
    )
    fusion = fuse(
        [
            conditioning,
            ToolResult(tool="trufor", modality=Modality.IMAGE, status="ok",
                       fake_score=0.02, localization_score=0.02,
                       reliability_score=0.9, backend="native"),
            ToolResult(tool="mvssnet", modality=Modality.IMAGE, status="ok",
                       fake_score=0.03, localization_score=0.03,
                       reliability_score=0.9, backend="native"),
        ],
        planned=["compression", "trufor", "mvssnet"],
    )
    assert fusion.sensitivity.get("expected_tpr", 0) > 0.6
    assert fusion.verdict == "genuine", (
        f"verdict={fusion.verdict} tpr={fusion.sensitivity.get('expected_tpr')} "
        f"quality={fusion.quality_profile.get('quality_estimate')}"
    )