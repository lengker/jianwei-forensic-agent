"""Analysis job schemas."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

from schemas.forensic_result import ForensicResult, MediaMetadata, Modality


class JobState(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class JobPriority(str, Enum):
    LOW = "low"
    NORMAL = "normal"
    HIGH = "high"


class AnalysisJob(BaseModel):
    """A queued or running analysis job."""

    job_id: str
    state: JobState = JobState.PENDING
    priority: JobPriority = JobPriority.NORMAL
    modality: Modality = Modality.UNKNOWN
    filename: str = ""
    source_path: str = ""
    artifact_dir: str = ""
    progress: float = 0.0
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    started_at: Optional[str] = None
    finished_at: Optional[str] = None
    error: Optional[str] = None
    result: Optional[ForensicResult] = None
    metadata: Optional[MediaMetadata] = None
    extra: Dict[str, Any] = Field(default_factory=dict)


class JobSummary(BaseModel):
    job_id: str
    state: JobState
    progress: float = 0.0
    modality: Modality = Modality.UNKNOWN
    filename: str = ""
    created_at: str = ""
    duration_ms: int = 0
    authenticity_score: Optional[float] = None
    risk_level: Optional[str] = None


class JobListResponse(BaseModel):
    jobs: List[JobSummary] = Field(default_factory=list)
    total: int = 0
