"""PDF report rendering (ReportLab with a graceful fallback)."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

from schemas.report import Report
from services.core.logging import get_logger

logger = get_logger(__name__)

#: ReportLab ships a CID font with full CJK coverage, so the report does not
#: depend on a system font being installed. Without this the built-in Helvetica
#: renders every Chinese glyph as a blank box.
_CJK_FONT = "STSong-Light"


def _register_cjk_font() -> str:
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.cidfonts import UnicodeCIDFont

    try:
        pdfmetrics.getFont(_CJK_FONT)
    except Exception:
        pdfmetrics.registerFont(UnicodeCIDFont(_CJK_FONT))
    return _CJK_FONT


def render(report: Report, out_path: Path) -> Optional[Path]:
    """Render the report to PDF. Returns the path, or None on failure."""
    try:
        from reportlab.lib import colors
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
        from reportlab.lib.units import mm
        from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
    except ImportError as exc:
        logger.warning("pdf_report: reportlab not installed (%s)", exc)
        return None

    try:
        font = _register_cjk_font()
    except Exception as exc:  # pragma: no cover - font registry is a C extension
        logger.warning("pdf_report: CJK font unavailable (%s); falling back to Helvetica", exc)
        font = "Helvetica"

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    styles = getSampleStyleSheet()
    h1 = ParagraphStyle("h1", parent=styles["Title"], fontName=font, fontSize=18, spaceAfter=6)
    h2 = ParagraphStyle(
        "h2", parent=styles["Heading2"], fontName=font, fontSize=13, spaceBefore=10, spaceAfter=4
    )
    body = ParagraphStyle(
        "body", parent=styles["BodyText"], fontName=font, fontSize=9.5, leading=14
    )

    story: List = []
    story.append(Paragraph(report.title, h1))
    story.append(
        Paragraph(
            f"任务 ID：{report.job_id}　|　生成时间：{report.generated_at}",
            body,
        )
    )
    story.append(Spacer(1, 6 * mm))

    fusion = report.fusion
    agreement = "不适用（可用算子不足 2 项）" if fusion.agreement is None else f"{fusion.agreement:.3f}"
    verdict = getattr(fusion, "verdict", "") or ""
    coverage = getattr(fusion, "coverage", 0.0) or 0.0
    summary = Table(
        [
            ["真实性得分", f"{fusion.authenticity_score:.3f}", "风险等级", fusion.risk_level.value],
            ["结论置信度", f"{fusion.authenticity_score_confidence:.3f}", "跨算子一致性", agreement],
            [
                "判定",
                {
                    "genuine": "未发现篡改证据",
                    "manipulated": "检出篡改证据",
                    "inconclusive": "证据不足，无法判定",
                }.get(verdict, verdict or "—"),
                "证据覆盖度",
                f"{coverage:.0%}",
            ],
        ],
        colWidths=[32 * mm, 42 * mm, 28 * mm, 30 * mm],
    )
    summary.setStyle(
        TableStyle(
            [
                ("GRID", (0, 0), (-1, -1), 0.4, colors.lightgrey),
                ("BACKGROUND", (0, 0), (-1, -1), colors.whitesmoke),
                ("FONTNAME", (0, 0), (-1, -1), font),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.append(summary)
    story.append(Spacer(1, 5 * mm))

    for section in report.sections:
        story.append(Paragraph(section.title, h2))
        if section.body:
            story.append(Paragraph(section.body, body))
        for bullet in section.bullets:
            story.append(Paragraph(f"• {bullet}", body))
        story.append(Spacer(1, 2 * mm))

    if report.tool_results:
        story.append(Paragraph("算子执行明细", h2))
        data = [["算子", "后端", "状态", "fake_score", "reliability", "耗时(ms)"]]
        for item in report.tool_results:
            data.append(
                [
                    item.tool,
                    item.backend or "—",
                    item.status,
                    f"{item.fake_score:.3f}" if item.status == "ok" else "—",
                    f"{item.reliability_score:.3f}" if item.reliability_score else "—",
                    str(item.latency_ms),
                ]
            )
        table = Table(data, repeatRows=1)
        table.setStyle(
            TableStyle(
                [
                    ("GRID", (0, 0), (-1, -1), 0.3, colors.grey),
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eef2ff")),
                    ("FONTNAME", (0, 0), (-1, -1), font),
                    ("FONTSIZE", (0, 0), (-1, -1), 8),
                    ("TOPPADDING", (0, 0), (-1, -1), 3),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
                ]
            )
        )
        story.append(table)

    story.append(Spacer(1, 6 * mm))
    story.append(Paragraph(report.disclaimer, body))

    doc = SimpleDocTemplate(
        str(out_path),
        pagesize=A4,
        leftMargin=16 * mm,
        rightMargin=16 * mm,
        topMargin=16 * mm,
        bottomMargin=16 * mm,
        title=report.title,
        author="Forensic Agent Platform",
    )
    doc.build(story)
    return out_path