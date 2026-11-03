"""Tests for the compression/resampling *conditioning* operator (P1-F).

The operator exists because the robustness sweep showed the localisers lose
calibration on re-encoded inputs (TruFor EER 0.091 clean → 0.259 at JPEG q50).
It must therefore:

* measure the container quality correctly (that part is exact, from the tables);
* never vote, and never inflate coverage;
* reduce the weight of the localisers when the input is degraded — and say so.

Note: the fixtures write with PIL rather than ``cv2.imwrite`` because OpenCV
silently fails on non-ASCII paths (the pytest ``tmp_path`` contains CJK on this
machine). Same reason ``services.core.utils.imread`` exists.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from schemas.forensic_result import Modality, RiskLevel, ToolResult
from services.orchestrator.evidence_fusion import fuse


def _load_rgb(path: Path) -> np.ndarray:
    import cv2

    from services.core.utils import imread

    return cv2.cvtColor(imread(path), cv2.COLOR_BGR2RGB)


def _save_jpeg(image: np.ndarray, path: Path, quality: int) -> None:
    from PIL import Image

    Image.fromarray(image).save(str(path), format="JPEG", quality=quality)


def _save_png(image: np.ndarray, path: Path) -> None:
    from PIL import Image

    Image.fromarray(image).save(str(path), format="PNG")


@pytest.fixture()
def photo(sample_image: Path) -> np.ndarray:
    return _load_rgb(sample_image)


def _adapter():
    from services.core.registry import get_adapter

    return get_adapter("compression")


def _localiser(tool: str = "trufor", score: float = 0.9, reliability: float = 0.9) -> ToolResult:
    return ToolResult(
        tool=tool,
        modality=Modality.IMAGE,
        status="ok",
        fake_score=score,
        localization_score=score,
        reliability_score=reliability,
        backend="native",
    )


def test_quality_estimate_tracks_jpeg_quality(photo, tmp_path: Path):
    adapter = _adapter()
    assert adapter is not None
    estimates = {}
    for quality in (95, 70, 45):
        path = tmp_path / f"q{quality}.jpg"
        _save_jpeg(photo, path, quality)
        result = adapter.run({"image": photo, "source_path": str(path)})
        assert result.status == "ok"
        estimates[quality] = result.metrics["quality_estimate"]
        assert abs(estimates[quality] - quality) <= 3, estimates

    assert estimates[95] > estimates[70] > estimates[45]


def test_png_has_no_jpeg_quality(photo, tmp_path: Path):
    path = tmp_path / "lossless.png"
    _save_png(photo, path)
    result = _adapter().run({"image": photo, "source_path": str(path)})
    assert result.metrics["container_format"] == "PNG"
    assert result.metrics["quality_estimate"] == -1.0


def test_compression_operator_is_conditioning(photo, tmp_path: Path):
    path = tmp_path / "q55.jpg"
    _save_jpeg(photo, path, 55)
    result = _adapter().run({"image": photo, "source_path": str(path)})
    assert result.role == "conditioning"

    fusion = fuse([result, _localiser(score=0.8)], planned=["compression", "trufor"])
    # Never a vote: no per-modality score of its own, no listed contribution.
    assert "compression" not in fusion.per_modality
    assert fusion.n_conditioning == 1
    assert all(c["tool"] != "compression" for c in fusion.weighted_contributions)
    assert fusion.quality_profile.get("quality_estimate", -1) > 0


def test_conditioning_does_not_inflate_coverage(photo, tmp_path: Path):
    path = tmp_path / "q90.jpg"
    _save_jpeg(photo, path, 90)
    compression = _adapter().run({"image": photo, "source_path": str(path)})
    failed = ToolResult(
        tool="trufor",
        modality=Modality.IMAGE,
        status="failed",
        reliability_score=0.0,
        warnings=["boom"],
    )
    fusion = fuse([compression, failed], planned=["compression", "trufor"])
    assert fusion.n_usable == 0
    assert fusion.coverage == 0.0
    assert fusion.verdict == "inconclusive"
    assert fusion.risk_level == RiskLevel.INCONCLUSIVE
    # The profile is still reported even when the run cannot decide.
    assert fusion.quality_profile.get("container_format") == "JPEG"


def test_low_quality_downweights_the_localisers(photo, tmp_path: Path):
    adapter = _adapter()

    def stats_for(quality: int) -> tuple[float, float, float]:
        path = tmp_path / f"c{quality}.jpg"
        _save_jpeg(photo, path, quality)
        cond = adapter.run({"image": photo, "source_path": str(path)})
        fusion = fuse([cond, _localiser()], planned=["compression", "trufor"])
        row = next(c for c in fusion.weighted_contributions if c["tool"] == "trufor")
        return row["weight"], row["condition_factor"], row["fake_score"]

    high_weight, high_factor, high_score = stats_for(95)
    low_weight, low_factor, low_score = stats_for(45)
    # Quality ramp must dominate: q45 < q95. (geometry cue may also fire on
    # the fixture photo, so we no longer require high_factor == 1.0 exactly.)
    assert low_factor < high_factor
    assert low_factor < 0.95
    assert low_weight < high_weight
    # A uniform weight multiplier cancels out of a weighted mean, so the score
    # itself must be shrunk toward the decision boundary to mean anything.
    assert low_score < high_score


def test_profile_reports_the_degradation_reason(photo, tmp_path: Path):
    path = tmp_path / "q40.jpg"
    _save_jpeg(photo, path, 40)
    cond = _adapter().run({"image": photo, "source_path": str(path)})
    assert any("质量" in w for w in cond.warnings)

    fusion = fuse(
        [cond, _localiser(), _localiser("mvssnet", 0.85, 0.85)],
        planned=["compression", "trufor", "mvssnet"],
    )
    assert any("输入质量画像" in reason for reason in fusion.confidence_reasons)
    assert fusion.condition_factors.get("trufor", 1.0) < 1.0