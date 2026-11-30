"""Task planning: decide which forensic operators to run for a given input."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from schemas.forensic_result import MediaMetadata, Modality
from services.core.config import get_settings
from services.core.logging import get_logger

logger = get_logger(__name__)

# Operators that are internal steps rather than registered model adapters.
INTERNAL_OPERATORS = {"face_tracking", "audio_extraction", "frame_sampling"}

#: Which inputs an operator can actually consume. Planning an image-only
#: localiser for a video does not "add a cross-check", it guarantees a
#: ``ValueError`` and a noisy failure in the evidence chain.
TOOL_MODALITIES: Dict[str, set] = {
    "trufor": {"image", "video"},
    "fasnet": {"image", "video"},
    "mvssnet": {"image", "video"},
    "psccnet": {"image", "video"},
    "catnet": {"image"},
    "compression": {"image"},
    "fft": {"image", "video"},
    "wavelet": {"image", "video"},
    "noise": {"image", "video"},
    "effort": {"image", "video"},
    "spec_clip": {"image", "video"},
    "univfd": {"image", "video"},
    "npr": {"image", "video"},
    "deepfakebench": {"video", "av"},
    "video_temporal": {"video", "av"},
    "optical_flow": {"video", "av"},
    "temporal_consistency": {"video", "av"},
    "rppg": {"video", "av"},
    "rppg_toolbox": {"video", "av"},
    "pyvhr": {"video", "av"},
    "aasist": {"audio", "av"},
    "lfcc_audio": {"audio", "av"},
    "spectrogram": {"audio", "av"},
}


def supports(tool: str, modality: str) -> bool:
    allowed = TOOL_MODALITIES.get(tool)
    if allowed is None:
        return True
    return modality in allowed


class AnalysisPlan:
    """An ordered execution plan."""

    def __init__(
        self,
        modality: Modality,
        required: List[str],
        optional: List[str],
        reason: str = "",
    ) -> None:
        self.modality = modality
        self.required = required
        self.optional = optional
        self.reason = reason

    @property
    def operators(self) -> List[str]:
        return list(self.required) + list(self.optional)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "modality": self.modality.value,
            "required": list(self.required),
            "optional": list(self.optional),
            "reason": self.reason,
        }

    def __repr__(self) -> str:  # pragma: no cover
        return f"AnalysisPlan({self.modality.value}, required={self.required}, optional={self.optional})"


def plan_for(
    media: MediaMetadata,
    has_face: bool = False,
    analysis_mode: str = "forensics",
    has_audio_samples: bool = False,
) -> AnalysisPlan:
    """Build the operator plan for the given media.

    ``analysis_mode``:
      - ``forensics`` — pixel/tampering / deepfake localisation (default)
      - ``aigc`` — whole-image/video/audio generative-content detection
    """
    settings = get_settings()
    policy = settings.policy.get("plan", {}) or {}

    modality = media.modality
    mode = (analysis_mode or media.extra.get("analysis_mode") or "forensics").strip().lower()
    if mode not in ("forensics", "aigc", "auto"):
        mode = "forensics"

    if mode == "auto":
        if modality == Modality.IMAGE:
            # Stage-1 low-memory cascade starter: fast conditioning + TruFor + SpecCLIP.
            # SpecCLIP loads FP16 CLIP (~850MB VRAM) shared zero-copy with UnivFD, avoiding
            # loading two 1.7GB CLIP copies upfront on <=16GB RAM laptops.
            required = ["trufor", "spec_clip"]
            optional = ["compression"]
            def _enabled(op: str) -> bool:
                return bool(settings.model(op).enabled)
            required = [op for op in required if _enabled(op)]
            optional = [op for op in optional if _enabled(op)]
            return AnalysisPlan(
                modality=modality,
                required=required,
                optional=optional,
                reason=f"mode=auto(cascade); modality={modality.value}",
            )
        # Video / Audio / AV map directly to their multimodal forensics pipeline
        mode = "forensics"

    if mode == "aigc":
        if modality == Modality.AUDIO:
            key = "audio"
        elif modality in (Modality.VIDEO, Modality.AV):
            key = "aigc_video"
        else:
            key = "aigc_image"
    else:
        key = modality.value
        if modality == Modality.AV or (modality == Modality.VIDEO and has_audio_samples):
            key = "av"
        elif modality == Modality.UNKNOWN:
            key = "image"

    entry = policy.get(key) or policy.get("image") or {}
    required = [op for op in entry.get("required", []) if op not in INTERNAL_OPERATORS]
    optional = [op for op in entry.get("optional", []) if op not in INTERNAL_OPERATORS]

    # Filter by model availability / enablement.
    def enabled(op: str) -> bool:
        spec = settings.model(op)
        if not spec.enabled:
            return False
        if op in {"face_tracking", "audio_extraction", "frame_sampling"}:
            return True
        return True

    required = [op for op in required if enabled(op)]
    optional = [op for op in optional if enabled(op)]

    # rPPG only makes sense for video with a detectable face (forensics mode).
    if mode == "forensics" and modality in (Modality.VIDEO, Modality.AV) and not has_face:
        optional = [op for op in optional if op not in {"rppg", "rppg_toolbox", "pyvhr"}]
        if "rppg" in required:
            required.remove("rppg")

    # A video needs the frame pipeline; an image does not.
    if modality == Modality.IMAGE:
        optional = [op for op in optional if op not in {"rppg", "pyvhr", "rppg_toolbox"}]

    reason = f"mode={mode}; modality={modality.value}"
    if mode == "forensics" and not has_face and modality in (Modality.VIDEO, Modality.AV):
        reason += "; no face detected -> physiological operators deferred"

    return AnalysisPlan(modality=modality, required=required, optional=optional, reason=reason)


def secondary_plan(
    plan: AnalysisPlan,
    primary_scores: List[float],
    exclude: Optional[List[str]] = None,
) -> List[str]:
    """Choose cross-check operators for the secondary validation wave.

    Candidates that cannot consume this modality, that are already part of the
    primary wave, or that already failed there are dropped instead of being
    scheduled to fail again.
    """
    settings = get_settings()
    config = settings.policy.get("secondary_validation", {}) or {}
    if not config.get("enabled", True):
        return []

    band = config.get("ambiguous_band", [0.35, 0.65])
    if not primary_scores:
        return []
    mean_score = sum(primary_scores) / len(primary_scores)
    if not (band[0] <= mean_score <= band[1]):
        return []

    cross_check = config.get("cross_check", {}) or {}
    if isinstance(cross_check, dict):
        candidates = list(cross_check.get(plan.modality.value, []))
    else:
        candidates = list(cross_check)
    blocked = set(exclude or []) | set(plan.operators)
    modality = plan.modality.value
    enabled = [
        op
        for op in candidates
        if op not in blocked
        and settings.model(op).enabled
        and supports(op, modality)
    ]
    return enabled[: int(config.get("max_extra_tools", 2))]
