"""The reasoning layer may only restate measurements.

Two failure modes matter more than wording quality:

* fabricating a number that no operator produced — the sentence is dropped;
* revealing the drafting aid in the body of a forensic report — the text is
  scrubbed, and provenance is kept machine-side in ``manifest.json`` instead.

Everything else is best-effort: no key, an unreachable gateway or a malformed
JSON answer must leave the deterministic template in place.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from schemas.forensic_result import (
    Conflict,
    ForensicResult,
    FusionResult,
    MediaMetadata,
    Modality,
    RiskLevel,
    ToolResult,
)
from services.reasoning import llm_client, narrator


def _result() -> ForensicResult:
    fusion = FusionResult(
        authenticity_score=0.383,
        authenticity_score_confidence=0.80,
        risk_level=RiskLevel.INCONCLUSIVE,
        verdict="inconclusive",
        coverage=1.0,
        n_usable=2,
        n_planned=2,
        inconclusive_reason="真实性得分 0.38 落在不确定区间 0.31–0.59",
        agreement=0.41,
        quality_profile={
            "quality_estimate": 70.0,
            "quality_source": "container",
            "container_format": "JPEG",
            "encode_generations": 1,
        },
        sensitivity={
            "expected_tpr": 0.11,
            "band_label": "重编码（取最差类别）",
            "out_of_support": True,
            "by_category": {
                "splice": {"clean": 0.907, "reencoded": 0.434},
                "copy_move": {"clean": 0.794, "reencoded": 0.111},
            },
        },
        weighted_contributions=[
            {"tool": "trufor", "role": "evidence", "backend": "native",
             "fake_score": 0.32, "reliability": 0.97, "weight": 1.4, "feature_only": False},
            {"tool": "mvssnet", "role": "evidence", "backend": "native",
             "fake_score": 0.87, "reliability": 0.80, "weight": 1.0, "feature_only": False},
        ],
        gated_tools=[{"tool": "psccnet", "reason": "transfer EER 0.785"}],
        missing_tools=[],
        per_modality={"image": 0.62},
        n_consistent=1,
        n_conflicting=1,
        confidence_reasons=[],
    )
    return ForensicResult(
        job_id="job-narr",
        status="completed",
        media=MediaMetadata(
            modality=Modality.IMAGE,
            filename="exhibit.jpg",
            width=850,
            height=1133,
            container_format="JPEG",
        ),
        fusion=fusion,
        tool_results=[
            ToolResult(tool="trufor", modality=Modality.IMAGE, status="ok",
                       fake_score=0.32, reliability_score=0.97, backend="native"),
            ToolResult(tool="mvssnet", modality=Modality.IMAGE, status="ok",
                       fake_score=0.87, reliability_score=0.80, backend="native"),
        ],
        evidence=[],
        conflicts=[
            Conflict(
                id="conflict-1",
                description="mvssnet 判定 fake_score=0.87，trufor 判定 fake_score=0.32，差值 0.55",
                tools=["mvssnet", "trufor"],
                severity="high",
                resolution="",
                resolved=False,
            )
        ],
        timeline=[],
        artifacts={},
        duration_ms=3252,
    )


def test_digest_is_compact_and_complete():
    digest = narrator.build_digest(_result())
    assert digest["verdict"] == "inconclusive"
    assert digest["authenticity"] == 0.383
    assert [op["tool"] for op in digest["operators"]] == ["trufor", "mvssnet"]
    assert digest["operators"][0]["label"] == "图像篡改定位"
    assert digest["quality"]["quality_estimate"] == 70.0
    assert digest["sensitivity"]["expected_tpr"] == 0.11
    assert digest["category_rates"]["copy_move"]["reencoded"] == 0.111
    assert "artifacts" not in digest and "evidence" not in digest


def test_grounded_numbers_pass_the_guard():
    digest = narrator.build_digest(_result())
    allowed = narrator._allowed_numbers(digest)
    assert narrator._numbers_are_grounded("真实性得分 0.383，把握度 80%。", allowed)
    assert narrator._numbers_are_grounded("重编码后复制粘贴检出率约 11%。", allowed)


def test_invented_numbers_are_rejected():
    digest = narrator.build_digest(_result())
    allowed = narrator._allowed_numbers(digest)
    assert not narrator._numbers_are_grounded("该图有 73% 的像素被篡改。", allowed)
    assert not narrator._numbers_are_grounded("两名算子一致度达到 0.98。", allowed)


def test_forbidden_self_reference_is_scrubbed():
    text = narrator._scrub("AI 分析了图像，结果显示不一致。")
    assert "AI" not in text
    assert "分析" in text
    scrubbed = narrator._scrub("本结论由大模型自动生成，供参考。")
    assert "大模型" not in scrubbed and "自动生成" not in scrubbed


def test_ungrounded_lines_are_dropped_but_grounded_ones_kept():
    allowed = narrator._allowed_numbers(narrator.build_digest(_result()))
    lines, dropped = narrator._filter_lines(
        [
            "真实性得分 0.383，结论为证据不足。",
            "该伪造区域覆盖全图 91% 的面积。",
            "两名算子分歧明显，一致度 0.41。",
        ],
        allowed,
    )
    assert dropped == 1
    assert len(lines) == 2
    assert all("91" not in line for line in lines)


def test_disabled_layer_returns_empty(monkeypatch):
    monkeypatch.setattr(llm_client, "is_enabled", lambda: False)
    assert narrator.narrate(_result()) == {}


def test_client_failure_falls_back(monkeypatch):
    monkeypatch.setattr(llm_client, "is_enabled", lambda: True)
    monkeypatch.setattr(llm_client, "complete", lambda *a, **k: None)
    assert narrator.narrate(_result()) == {}


def test_invalid_json_falls_back(monkeypatch):
    monkeypatch.setattr(llm_client, "is_enabled", lambda: True)
    monkeypatch.setattr(llm_client, "complete", lambda *a, **k: "不是 JSON")
    assert narrator.narrate(_result()) == {}


def test_valid_answer_is_kept_and_scrubbed(monkeypatch):
    monkeypatch.setattr(llm_client, "is_enabled", lambda: True)
    payload = (
        '{"conclusion": ["真实性得分 0.383，判定为证据不足，原因是落在 0.31–0.59 区间。"],'
        ' "consistency": ["图像篡改定位给出 0.32，多视角篡改检测给出 0.87。"],'
        ' "limitations": ["输入已重编码，复制粘贴类检出率约 11%。"],'
        ' "review_points": ["核对原始载体与传输链路。"]}'
    )
    monkeypatch.setattr(llm_client, "complete", lambda *a, **k: payload)
    out = narrator.narrate(_result())
    assert out["conclusion"]
    assert out["consistency"]
    assert out["limitations"]
    assert out["review_points"] == ["核对原始载体与传输链路。"]


def test_report_gains_a_narrative_section_only_when_available(monkeypatch, tmp_path: Path):
    from services.reporting.report_builder import build_report

    monkeypatch.setattr(llm_client, "is_enabled", lambda: True)
    monkeypatch.setattr(
        llm_client,
        "complete",
        lambda *a, **k: '{"conclusion": ["真实性得分 0.383，判定为证据不足。"],'
        ' "consistency": [], "limitations": [], "review_points": []}',
    )
    report = build_report(_result())
    keys = [section.key for section in report.sections]
    assert "narrative" in keys
    section = next(s for s in report.sections if s.key == "narrative")
    assert section.title == "分析意见"
    # The body must not advertise how it was produced.
    blob = " ".join(section.bullets) + (section.body or "")
    assert "AI" not in blob and "模型" not in blob

    monkeypatch.setattr(llm_client, "is_enabled", lambda: False)
    plain = build_report(_result())
    assert "narrative" not in [s.key for s in plain.sections]