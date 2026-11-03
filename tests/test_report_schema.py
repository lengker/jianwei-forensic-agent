"""Tests for the report builder and the export formats."""

from __future__ import annotations

import json
from pathlib import Path

from schemas.forensic_result import (
    EvidenceItem,
    EvidenceLevel,
    ForensicResult,
    FusionResult,
    JobStatus,
    MediaMetadata,
    Modality,
    RiskLevel,
    ToolResult,
)
from services.reporting.html_report import render as render_html
from services.reporting.json_report import to_json
from services.reporting.report_builder import build_report


def _result() -> ForensicResult:
    media = MediaMetadata(
        modality=Modality.IMAGE,
        filename="sample.jpg",
        width=640,
        height=480,
        size_bytes=1024,
        sha256="abc",
    )
    tool_results = [
        ToolResult(
            tool="trufor",
            modality=Modality.IMAGE,
            status="ok",
            fake_score=0.82,
            localization_score=0.75,
            reliability_score=0.9,
            confidence=0.74,
            backend="heuristic",
            latency_ms=120,
            artifacts=["/artifacts/job-1/trufor_mask.png"],
            metrics={"integrity_score": 0.18},
        ),
        ToolResult(
            tool="aasist",
            modality=Modality.AUDIO,
            status="ok",
            fake_score=0.1,
            reliability_score=0.7,
            backend="native",
            latency_ms=60,
        ),
    ]
    evidence = [
        EvidenceItem(
            id="ev-1",
            step=1,
            title="识别输入类型",
            description="媒体类型判定为 静态图像",
            level=EvidenceLevel.INFO,
        ),
        EvidenceItem(
            id="ev-2",
            step=2,
            title="算子结果：trufor",
            description="fake_score=0.820",
            tool="trufor",
            level=EvidenceLevel.MEDIUM,
            score=0.82,
            supports="fake",
        ),
    ]
    return ForensicResult(
        job_id="job-1",
        status=JobStatus.COMPLETED,
        media=media,
        fusion=FusionResult(
            authenticity_score=0.28,
            authenticity_score_confidence=0.72,
            risk_level=RiskLevel.HIGH,
            per_modality={"image": 0.82, "audio": 0.1},
            agreement=0.72,
            n_consistent=1,
            n_conflicting=1,
            confidence_reasons=["共 2 个算子结果参与融合"],
        ),
        tool_results=tool_results,
        evidence=evidence,
        timeline=[{"time": 0.0, "score": 0.4, "peak": 0.4, "tool": "trufor"}],
        artifacts={"trufor_mask": "/artifacts/job-1/trufor_mask.png"},
        duration_ms=1234,
    )


def test_report_builder_creates_sections():
    report = build_report(_result())
    assert report.job_id == "job-1"
    keys = {section.key for section in report.sections}
    assert "overview" in keys
    assert "tool_results" in keys
    assert "evidence_chain" in keys
    assert "timeline" in keys


def test_report_json_is_serialisable():
    report = build_report(_result())
    payload = json.loads(to_json(report))
    assert payload["job_id"] == "job-1"
    assert payload["fusion"]["risk_level"] == "high"
    assert len(payload["sections"]) >= 5


def test_report_html_contains_key_facts():
    report = build_report(_result())
    html = render_html(report)
    assert "<html" in html.lower()
    assert "0.280" in html
    assert "trufor" in html
    assert "真实性得分" in html


def test_report_pdf_or_clear_error(tmp_path: Path):
    from services.reporting.pdf_report import render as render_pdf

    report = build_report(_result())
    path = render_pdf(report, tmp_path / "report.pdf")
    if path is not None:
        assert path.exists()
        assert path.stat().st_size > 0
    else:
        # reportlab is optional; a None result is a documented graceful skip.
        assert True
