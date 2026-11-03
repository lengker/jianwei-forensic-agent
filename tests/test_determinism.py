"""M3-2: same input twice → identical verdict + authenticity score (image path)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from schemas.forensic_result import Modality, ToolResult
from services.orchestrator.evidence_fusion import fuse


ROOT = Path(__file__).resolve().parents[1]
PHOTO = ROOT / "apps" / "web" / "public" / "samples" / "sample_photo.jpg"
if not PHOTO.exists():
    PHOTO = ROOT / "data" / "samples" / "sample_photo.jpg"


def _run_compression_twice(path: Path):
    from eval.harness import _load_image_rgb
    from services.core.registry import get_adapter

    adapter = get_adapter("compression")
    assert adapter is not None
    image = _load_image_rgb(path)
    a = adapter.run({"image": image, "source_path": str(path)})
    b = adapter.run({"image": image, "source_path": str(path)})
    return a, b


@pytest.mark.skipif(not PHOTO.exists(), reason="sample photo missing")
def test_compression_operator_is_deterministic(tmp_path: Path):
    a, b = _run_compression_twice(PHOTO)
    assert a.status == b.status == "ok"
    assert a.metrics.get("quality_estimate") == b.metrics.get("quality_estimate")
    assert a.metrics.get("quality_source") == b.metrics.get("quality_source")
    assert a.fake_score == pytest.approx(b.fake_score, abs=1e-9)


def test_fuse_is_deterministic_given_same_tool_results():
    tools = [
        ToolResult(
            tool="trufor",
            modality=Modality.IMAGE,
            status="ok",
            fake_score=0.91,
            localization_score=0.88,
            reliability_score=0.9,
            backend="native",
        ),
        ToolResult(
            tool="mvssnet",
            modality=Modality.IMAGE,
            status="ok",
            fake_score=0.87,
            localization_score=0.85,
            reliability_score=0.9,
            backend="native",
        ),
        ToolResult(
            tool="compression",
            modality=Modality.IMAGE,
            status="ok",
            role="conditioning",
            fake_score=0.2,
            localization_score=0.1,
            reliability_score=0.8,
            backend="heuristic",
            metrics={"quality_estimate": 50.0, "quality_source": "ghost", "resample_score": 0.1},
        ),
    ]
    planned = ["trufor", "mvssnet", "compression"]
    first = fuse(tools, planned=planned)
    second = fuse(tools, planned=planned)
    assert first.verdict == second.verdict
    assert first.authenticity_score == pytest.approx(second.authenticity_score, abs=1e-12)
    assert first.condition_factors_combined == second.condition_factors_combined
    assert first.risk_level == second.risk_level


@pytest.mark.skipif(not PHOTO.exists(), reason="sample photo missing")
def test_end_to_end_image_path_is_deterministic(tmp_path: Path):
    """Adapter stack twice on the same bytes → same fused verdict/score."""
    from eval.harness import _load_image_rgb
    from services.core.registry import get_adapter

    image = _load_image_rgb(PHOTO)
    tools = ["compression", "fft"]  # fft is gated; compression conditions
    # Use two ungated-if-available localisers when present; fall back to fusion of
    # synthetic twins if heavy models are unavailable in CI.
    results_a = []
    results_b = []
    for tool in tools:
        adapter = get_adapter(tool)
        if adapter is None:
            continue
        out_a = adapter.run(
            {"image": image, "source_path": str(PHOTO), "artifact_dir": tmp_path / "a", "stem": tool}
        )
        out_b = adapter.run(
            {"image": image, "source_path": str(PHOTO), "artifact_dir": tmp_path / "b", "stem": tool}
        )
        results_a.append(out_a)
        results_b.append(out_b)

    # Pad with deterministic synthetic localisers so min_usable clears.
    twin = ToolResult(
        tool="trufor",
        modality=Modality.IMAGE,
        status="ok",
        fake_score=0.2,
        localization_score=0.15,
        reliability_score=0.9,
        backend="native",
    )
    twin2 = ToolResult(
        tool="mvssnet",
        modality=Modality.IMAGE,
        status="ok",
        fake_score=0.18,
        localization_score=0.12,
        reliability_score=0.9,
        backend="native",
    )
    fa = fuse(results_a + [twin, twin2], planned=["compression", "fft", "trufor", "mvssnet"])
    fb = fuse(results_b + [twin, twin2], planned=["compression", "fft", "trufor", "mvssnet"])
    assert fa.verdict == fb.verdict
    assert fa.authenticity_score == pytest.approx(fb.authenticity_score, abs=1e-9)
    assert fa.condition_factors_combined == pytest.approx(fb.condition_factors_combined, abs=1e-9)
