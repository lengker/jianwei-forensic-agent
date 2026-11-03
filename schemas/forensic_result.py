"""Core data schemas for the forensic platform."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class Modality(str, Enum):
    IMAGE = "image"
    VIDEO = "video"
    AUDIO = "audio"
    AV = "av"
    UNKNOWN = "unknown"


class JobStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class RiskLevel(str, Enum):
    MINIMAL = "minimal"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"
    #: Not a risk level: the evidence was insufficient to decide. Kept in the
    #: enum so that a failed/degraded run can never be reported as "medium".
    INCONCLUSIVE = "inconclusive"


class EvidenceLevel(str, Enum):
    INFO = "info"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class AgentEventType(str, Enum):
    JOB_CREATED = "job_created"
    MEDIA_IDENTIFIED = "media_identified"
    FACE_DETECTED = "face_detected"
    FACE_TRACKING = "face_tracking"
    PLAN_CREATED = "plan_created"
    TOOL_STARTED = "tool_started"
    TOOL_FINISHED = "tool_finished"
    EVIDENCE_ADDED = "evidence_added"
    CONFLICT_DETECTED = "conflict_detected"
    SECONDARY_VALIDATION = "secondary_validation"
    SCORE_FUSED = "score_fused"
    REPORT_READY = "report_ready"
    JOB_FAILED = "job_failed"
    LOG = "log"


class MediaMetadata(BaseModel):
    """Metadata extracted from the uploaded media."""

    modality: Modality = Modality.UNKNOWN
    filename: str = ""
    size_bytes: int = 0
    mime_type: str = ""
    width: int = 0
    height: int = 0
    duration_sec: float = 0.0
    fps: float = 0.0
    frame_count: int = 0
    has_audio: bool = False
    audio_sample_rate: int = 0
    audio_channels: int = 0
    codec: str = ""
    sha256: str = ""
    #: Container format decoded from the bytes (not from the filename). A file
    #: named ``.jpg`` can perfectly well be a GIF — the evidence chain must say
    #: what it actually is.
    container_format: str = ""
    #: True when the byte-level format disagrees with the filename suffix.
    suffix_mismatch: bool = False
    #: Human readable note about the mismatch, if any.
    format_note: str = ""
    extra: Dict[str, Any] = Field(default_factory=dict)


class ToolResult(BaseModel):
    """The unified output contract every forensic adapter must satisfy."""

    tool: str
    modality: Optional[Modality] = None
    status: str = "ok"
    #: ``evidence`` operators vote on the verdict; ``conditioning`` operators
    #: describe the input (compression history, capture quality) and are used to
    #: weight/suppress other evidence instead of contributing a score.
    role: str = "evidence"
    fake_score: float = 0.0
    localization_score: float = 0.0
    reliability_score: float = 0.0
    confidence: float = 0.0
    mask_uri: Optional[str] = None
    heatmap_uri: Optional[str] = None
    #: heat-map blended over the original pixels (what a reader can interpret)
    overlay_uri: Optional[str] = None
    artifacts: List[str] = Field(default_factory=list)
    warnings: List[str] = Field(default_factory=list)
    backend: str = ""
    latency_ms: int = 0
    metrics: Dict[str, Any] = Field(default_factory=dict)

    def to_summary(self) -> Dict[str, Any]:
        """A compact dictionary suitable for an event payload."""
        return {
            "tool": self.tool,
            "modality": self.modality.value if self.modality else None,
            "status": self.status,
            "role": self.role,
            "fake_score": round(self.fake_score, 6),
            "localization_score": round(self.localization_score, 6),
            "reliability_score": round(self.reliability_score, 6),
            "confidence": round(self.confidence, 6),
            "backend": self.backend,
            "latency_ms": self.latency_ms,
            "mask_uri": self.mask_uri,
            "heatmap_uri": self.heatmap_uri,
            "artifacts": list(self.artifacts),
            "warnings": list(self.warnings),
        }


class EvidenceItem(BaseModel):
    """One entry of the structured evidence chain."""

    id: str
    step: int
    title: str
    description: str
    tool: Optional[str] = None
    level: EvidenceLevel = EvidenceLevel.INFO
    score: float = 0.0
    confidence: float = 0.0
    supports: str = "neutral"
    artifacts: List[str] = Field(default_factory=list)
    data: Dict[str, Any] = Field(default_factory=dict)


class Conflict(BaseModel):
    """A disagreement between two operators."""

    id: str
    description: str
    tools: List[str] = Field(default_factory=list)
    severity: str = "medium"
    resolution: str = ""
    resolved: bool = False


class FusionResult(BaseModel):
    """The combined verdict produced by the evidence-fusion stage."""

    authenticity_score: float = 0.5
    authenticity_score_confidence: float = 0.0
    risk_level: RiskLevel = RiskLevel.INCONCLUSIVE
    #: ``genuine`` / ``manipulated`` / ``inconclusive``. Independent of
    #: ``risk_level``: risk is a graded score, the verdict is the decision.
    verdict: str = "inconclusive"
    #: Planned operators that produced usable evidence, over planned operators.
    coverage: float = 0.0
    n_usable: int = 0
    n_planned: int = 0
    #: Why the run ended up inconclusive (empty when a verdict was reached).
    inconclusive_reason: str = ""
    #: Operators that failed or were unavailable, with the reason.
    missing_tools: List[Dict[str, str]] = Field(default_factory=list)
    #: Measurements about the input itself (compression history, capture
    #: quality). Produced by ``role="conditioning"`` operators; they never vote.
    quality_profile: Dict[str, Any] = Field(default_factory=dict)
    n_conditioning: int = 0
    #: Per-tool reliability multiplier applied because of the quality profile.
    condition_factors: Dict[str, float] = Field(default_factory=dict)
    #: Expected detection sensitivity at this input's quality level. When the
    #: measured hard-TPR is too low, a "genuine" verdict is downgraded to
    #: inconclusive — a negative result on degraded input is not an acquittal.
    sensitivity: Dict[str, Any] = Field(default_factory=dict)
    #: How the combined factor was built (quality / resample / floor / combined).
    condition_factor_parts: Dict[str, float] = Field(default_factory=dict)
    #: Single combined multiplier after ``min_combined_factor`` floor.
    condition_factors_combined: float = 1.0
    #: Operators excluded by the admission gate (feature-only, weight 0).
    gated_tools: List[Dict[str, Any]] = Field(default_factory=list)
    per_modality: Dict[str, float] = Field(default_factory=dict)
    weighted_contributions: List[Dict[str, Any]] = Field(default_factory=list)
    #: ``None`` means "not applicable" (fewer than two usable operators).
    agreement: Optional[float] = None
    #: True when fewer than 3 usable operators — agreement is not independent evidence.
    low_independence: bool = False
    #: Absolute usable-count floor that blocked a decisive verdict (0 = unused).
    min_usable_required: int = 0
    #: Modalities that contributed but have never been measured on a real corpus.
    unvalidated_modalities: List[str] = Field(default_factory=list)
    n_consistent: int = 0
    n_conflicting: int = 0
    confidence_reasons: List[str] = Field(default_factory=list)


class AgentEvent(BaseModel):
    """A structured event pushed to the frontend (never model reasoning)."""

    job_id: str
    seq: int
    type: str
    message: str
    tool: Optional[str] = None
    level: EvidenceLevel = EvidenceLevel.INFO
    progress: Optional[float] = None
    payload: Dict[str, Any] = Field(default_factory=dict)
    timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class ForensicResult(BaseModel):
    """The complete result of one forensic analysis."""

    job_id: str
    status: JobStatus = JobStatus.PENDING
    media: Optional[MediaMetadata] = None
    fusion: FusionResult = Field(default_factory=FusionResult)
    tool_results: List[ToolResult] = Field(default_factory=list)
    evidence: List[EvidenceItem] = Field(default_factory=list)
    conflicts: List[Conflict] = Field(default_factory=list)
    timeline: List[Dict[str, Any]] = Field(default_factory=list)
    artifacts: Dict[str, str] = Field(default_factory=dict)
    report_uris: Dict[str, str] = Field(default_factory=dict)
    #: Structured analysis narrative (conclusion / consistency / limitations /
    #: review_points). Empty when the layer is disabled or unavailable.
    narrative: Dict[str, Any] = Field(default_factory=dict)
    duration_ms: int = 0
    generated_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class UploadResponse(BaseModel):
    job_id: str
    status: JobStatus = JobStatus.PENDING
    modality: Modality = Modality.UNKNOWN
    filename: str = ""
    media: Optional[MediaMetadata] = None
    analysis_mode: str = "forensics"


class HealthResponse(BaseModel):
    status: str = "ok"
    version: str = "0.1.0"
    gpu: Dict[str, Any] = Field(default_factory=dict)
    models: Dict[str, Any] = Field(default_factory=dict)
    queue: Dict[str, Any] = Field(default_factory=dict)
    catalog: Dict[str, Any] = Field(default_factory=dict)
    auth: Dict[str, Any] = Field(default_factory=dict)
    uptime_sec: float = 0.0
