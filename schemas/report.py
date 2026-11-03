"""Report schemas."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

from schemas.forensic_result import (
    Conflict,
    EvidenceItem,
    FusionResult,
    MediaMetadata,
    ToolResult,
)

DISCLAIMER = (
    "本报告由多模态数字取证智能体自动生成，所有分数均来自所列算子的模型输出或"
    "启发式分析，仅用于初步分流与优先级排序。正式司法或行政结论必须经过具备"
    "资质的人工专家独立复核后方可使用。"
)


class ReportSection(BaseModel):
    """One section of the human-readable report."""

    key: str
    title: str
    bullets: List[str] = Field(default_factory=list)
    body: str = ""
    data: Dict[str, Any] = Field(default_factory=dict)


class Report(BaseModel):
    """A complete, exportable forensic report."""

    report_id: str
    job_id: str
    title: str = "多模态数字取证分析报告"
    generated_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    media: Optional[MediaMetadata] = None
    fusion: FusionResult = Field(default_factory=FusionResult)
    tool_results: List[ToolResult] = Field(default_factory=list)
    evidence: List[EvidenceItem] = Field(default_factory=list)
    conflicts: List[Conflict] = Field(default_factory=list)
    timeline: List[Dict[str, Any]] = Field(default_factory=list)
    sections: List[ReportSection] = Field(default_factory=list)
    artifacts: Dict[str, str] = Field(default_factory=dict)
    disclaimer: str = DISCLAIMER
