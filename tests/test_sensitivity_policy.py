"""Sensitivity-aware verdict policy.

A negative verdict is only as strong as the platform's measured detection
sensitivity at that input's quality level. On CASIA2 test the image channel's
hard-TPR is 86 % on clean input but 31 % at JPEG q50 — so "no evidence found" on
a re-compressed file must be reported as inconclusive rather than as an
acquittal. These tests pin that rule.
"""

from __future__ import annotations

from schemas.forensic_result import Modality, RiskLevel, ToolResult
from services.orchestrator.evidence_fusion import estimate_sensitivity, fuse


def _conditioning(quality: float, source: str = "container") -> ToolResult:
    return ToolResult(
        tool="compression",
        modality=Modality.IMAGE,
        status="ok",
        role="conditioning",
        reliability_score=0.8,
        backend="heuristic",
        metrics={
            "quality_estimate": quality,
            "quality_source": source,
            "container_format": "JPEG" if source == "container" else "PNG",
            "grid_contrast": 0.08,
            "resample_score": 0.0,
        },
    )


def _clean_localisers() -> list[ToolResult]:
    # Low fake scores: on a pristine input this is a "genuine" verdict.
    return [
        ToolResult(tool="trufor", modality=Modality.IMAGE, status="ok", fake_score=0.02,
                   localization_score=0.02, reliability_score=0.9, backend="native"),
        ToolResult(tool="mvssnet", modality=Modality.IMAGE, status="ok", fake_score=0.03,
                   localization_score=0.03, reliability_score=0.9, backend="native"),
    ]


def test_sensitivity_table_is_data_driven():
    profile = {"quality_estimate": 50.0}
    low = estimate_sensitivity(profile, {"image"}, {"sensitivity": {
        "min_tpr_for_genuine": 0.6,
        "bands": [
            {"max_quality": 60, "hard_tpr": 0.31, "label": "重压缩", "source": "casia2#jpeg_q50"},
            {"max_quality": 101, "hard_tpr": 0.86, "label": "标定区间", "source": "casia2#clean"},
        ],
    }})
    assert low["expected_tpr"] == 0.31
    assert low["source"].endswith("jpeg_q50")

    profile_hi = {"quality_estimate": 92.0}
    high = estimate_sensitivity(profile_hi, {"image"}, {"sensitivity": {
        "bands": [{"max_quality": 60, "hard_tpr": 0.31}, {"max_quality": 101, "hard_tpr": 0.86}],
    }})
    assert high["expected_tpr"] == 0.86


def test_negative_verdict_on_recompressed_input_is_not_an_acquittal():
    fusion = fuse(
        [_conditioning(50.0), *_clean_localisers()],
        planned=["compression", "trufor", "mvssnet"],
    )
    # The score still says "clean", but the verdict must not.
    assert fusion.authenticity_score > 0.59
    assert fusion.verdict == "inconclusive"
    assert fusion.risk_level == RiskLevel.INCONCLUSIVE
    assert "检出率" in fusion.inconclusive_reason or "阴性" in fusion.inconclusive_reason
    # Worst-case category (copy_move @ re-encode under band [0.31,0.59]).
    assert fusion.sensitivity.get("expected_tpr") == 0.111
    assert fusion.sensitivity.get("out_of_support") is True


def test_negative_verdict_on_clean_input_is_allowed():
    fusion = fuse(
        [_conditioning(92.0), *_clean_localisers()],
        planned=["compression", "trufor", "mvssnet"],
    )
    assert fusion.verdict == "genuine"
    assert fusion.sensitivity.get("expected_tpr") == 0.794


def test_positive_verdict_is_not_suppressed_by_low_sensitivity():
    strong = [
        ToolResult(tool="trufor", modality=Modality.IMAGE, status="ok", fake_score=0.95,
                   localization_score=0.95, reliability_score=0.9, backend="native"),
        ToolResult(tool="mvssnet", modality=Modality.IMAGE, status="ok", fake_score=0.93,
                   localization_score=0.93, reliability_score=0.9, backend="native"),
    ]
    fusion = fuse(
        [_conditioning(45.0), *strong], planned=["compression", "trufor", "mvssnet"]
    )
    assert fusion.verdict == "manipulated"


def test_unknown_quality_falls_back_to_the_conservative_value():
    """A container we cannot read a quality from, and that is not lossless.

    PNG/TIFF/BMP now map to the clean band (no JPEG history by construction);
    an exotic container whose encoding history is genuinely unknown still has to
    be treated conservatively.
    """
    unknown = ToolResult(
        tool="compression",
        modality=Modality.IMAGE,
        status="ok",
        role="conditioning",
        reliability_score=0.8,
        backend="heuristic",
        metrics={"quality_estimate": -1.0, "quality_source": "unknown", "container_format": "WEBP"},
    )
    fusion = fuse(
        [unknown, *_clean_localisers()],
        planned=["compression", "trufor", "mvssnet"],
    )
    assert fusion.sensitivity.get("expected_tpr") == 0.111
    assert fusion.sensitivity.get("axis") == "quality"
    assert fusion.verdict == "inconclusive"


def test_q50_suppresses_band_genuine_to_zero_miss():
    """Authenticity above band_high must not remain genuine at q≤80."""
    high_auth = [
        ToolResult(tool="trufor", modality=Modality.IMAGE, status="ok", fake_score=0.05,
                   localization_score=0.05, reliability_score=0.9, backend="native"),
        ToolResult(tool="mvssnet", modality=Modality.IMAGE, status="ok", fake_score=0.04,
                   localization_score=0.04, reliability_score=0.9, backend="native"),
    ]
    fusion = fuse(
        [_conditioning(50.0), *high_auth],
        planned=["compression", "trufor", "mvssnet"],
    )
    assert fusion.authenticity_score >= 0.59
    assert fusion.verdict == "inconclusive"
    assert fusion.sensitivity.get("expected_tpr") == 0.111


def test_multi_generation_band_outranks_quality_proxy():
    sens = estimate_sensitivity(
        {"quality_estimate": 90.0, "encode_generations": 2},
        {"image"},
        {
            "sensitivity": {
                "min_tpr_for_genuine": 0.6,
                "encode_generation_bands": [
                    {"min_generations": 2, "hard_tpr": 0.31, "label": "多次重编码", "source": "g2"},
                    {"min_generations": 1, "hard_tpr": 0.40, "label": "单次", "source": "g1"},
                ],
                "bands": [{"max_quality": 101, "hard_tpr": 0.86, "source": "clean"}],
            }
        },
    )
    assert sens["expected_tpr"] == 0.31
    assert sens["axis"] == "encode_generations"
    assert sens["out_of_support"] is True