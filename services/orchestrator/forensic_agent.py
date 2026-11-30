"""The Forensic Agent: orchestration of the whole analysis pipeline.

Responsibilities (per the platform design):

1.  Identify the input type
2.  Detect faces (and decide whether tracking is needed)
3.  Decide whether video frame sampling is required
4.  Select forensic operators
5.  Execute independent operators in parallel
6.  Detect conflicting evidence
7.  Trigger secondary validation when the first wave is ambiguous
8.  Fuse multiple model scores
9.  Produce a structured evidence chain
10.  Stream visualisation events to the frontend
"""

from __future__ import annotations

import threading
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from schemas.forensic_result import (
    AgentEventType,
    Conflict,
    EvidenceItem,
    EvidenceLevel,
    ForensicResult,
    JobStatus,
    MediaMetadata,
    Modality,
    ToolResult,
)
from services.core.config import get_settings
from services.core.events import get_event_bus
from services.core.logging import get_logger
from services.core.tool_labels import risk_phrase, suspicion_phrase, tool_label
from services.core.utils import clamp
from services.orchestrator import policy
from services.orchestrator.evidence_fusion import fuse
from services.orchestrator.executor import OperatorContext, run_operators
from services.orchestrator.planner import plan_for, secondary_plan

logger = get_logger(__name__)


class ForensicAgent:
    """Executes a full forensic analysis for a single media file."""

    def __init__(self, job_id: str, media: MediaMetadata, source_path: Path) -> None:
        self.job_id = job_id
        self.media = media
        self.source_path = Path(source_path)
        self.settings = get_settings()
        self.bus = get_event_bus()
        self.artifact_dir = self.settings.artifact_dir / job_id
        self.artifact_dir.mkdir(parents=True, exist_ok=True)
        self.evidence: List[EvidenceItem] = []
        self.timeline: List[Dict[str, Any]] = []
        self.conflicts: List[Conflict] = []
        self._step = 0
        #: Every operator that was *planned* (including ones that later failed),
        #: so the fusion can report how much of the plan produced evidence.
        self._attempted: List[str] = []

    # ------------------------------------------------------------------ #
    # event helpers
    # ------------------------------------------------------------------ #
    def _emit(
        self,
        type: AgentEventType,
        message: str,
        *,
        tool: Optional[str] = None,
        level: EvidenceLevel = EvidenceLevel.INFO,
        progress: Optional[float] = None,
        payload: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.bus.publish(
            self.job_id,
            type,
            message,
            tool=tool,
            level=level.value,
            progress=progress,
            payload=payload or {},
        )

    def _add_evidence(
        self,
        title: str,
        description: str,
        *,
        tool: Optional[str] = None,
        level: EvidenceLevel = EvidenceLevel.INFO,
        score: float = 0.0,
        confidence: float = 0.0,
        supports: str = "neutral",
        artifacts: Optional[List[str]] = None,
        data: Optional[Dict[str, Any]] = None,
    ) -> EvidenceItem:
        self._step += 1
        item = EvidenceItem(
            id=f"ev-{self._step}",
            step=self._step,
            title=title,
            description=description,
            tool=tool,
            level=level,
            score=round(score, 6),
            confidence=round(confidence, 6),
            supports=supports,
            artifacts=artifacts or [],
            data=data or {},
        )
        self.evidence.append(item)
        self._emit(
            AgentEventType.EVIDENCE_ADDED,
            f"[{self._step}] {title}",
            tool=tool,
            level=level,
            payload=item.model_dump(mode="json"),
        )
        return item

    # ------------------------------------------------------------------ #
    # main entry point
    # ------------------------------------------------------------------ #
    def run(self) -> ForensicResult:
        started = time.perf_counter()
        self._emit(AgentEventType.JOB_CREATED, "取证任务已创建", progress=0.02)

        try:
            self._identify_input()
            payload = self._prepare_payload()
            plan = self._plan(payload)
            results = self._execute_primary(plan, payload)
            results = self._cascade_expand(plan, payload, results)
            results = self._secondary_validation(plan, payload, results)
            # Thread completion order must not affect fusion (D2).
            from services.core.determinism import sort_tool_results

            results = sort_tool_results(results)
            ensemble_info = self._build_ensemble_mask(results, payload)
            fusion = fuse(
                results,
                planned=self._attempted,
                analysis_mode=str(self.media.extra.get("analysis_mode") or "forensics"),
                decision_policy=self.media.extra.get("decision_policy"),
            )
            conflicts = self._analyze_conflicts(results)
            self._build_timeline(results)
            self._summarize(fusion, conflicts, results)
            self._write_integrity_manifest(results, fusion, started)
        except Exception as exc:
            logger.exception("job %s failed", self.job_id)
            self._emit(
                AgentEventType.JOB_FAILED,
                f"分析失败：{exc}",
                level=EvidenceLevel.CRITICAL,
                payload={"error": str(exc), "traceback": traceback.format_exc()[-4000:]},
            )
            return ForensicResult(
                job_id=self.job_id,
                status=JobStatus.FAILED,
                media=self.media,
                evidence=self.evidence,
                conflicts=self.conflicts,
                duration_ms=int((time.perf_counter() - started) * 1000),
            )

        duration_ms = int((time.perf_counter() - started) * 1000)
        artifacts = self._collect_artifacts(results)
        if ensemble_info:
            for k in ("mask_uri", "heatmap_uri", "overlay_uri"):
                if ensemble_info.get(k):
                    artifacts[f"ensemble_{k.replace('_uri', '')}"] = ensemble_info[k]
        self._emit(
            AgentEventType.REPORT_READY,
            "取证报告已生成",
            progress=1.0,
            payload={
                "authenticity_score": fusion.authenticity_score,
                "risk_level": fusion.risk_level.value,
            },
        )
        # Free cached weights / CUDA blocks before the next job starts: on a
        # 15 GB laptop the next AIGC run would otherwise hit `bad allocation`.
        from services.orchestrator.executor import release_memory

        release_memory()
        result = ForensicResult(
            job_id=self.job_id,
            status=JobStatus.COMPLETED,
            media=self.media,
            fusion=fusion,
            tool_results=results,
            evidence=self.evidence,
            conflicts=self.conflicts,
            timeline=self.timeline,
            artifacts=artifacts,
            duration_ms=duration_ms,
        )
        # Best-effort prose layer: it may only restate the numbers above, and any
        # failure leaves the field empty instead of delaying the job further.
        try:
            from services.reasoning.narrator import narrate as _narrate

            result.narrative = _narrate(result) or {}
        except Exception as exc:  # pragma: no cover - defensive
            logger.warning("narrative layer skipped: %s", exc)
        return result

    # ------------------------------------------------------------------ #
    # steps
    # ------------------------------------------------------------------ #
    def _identify_input(self) -> None:
        modality = self.media.modality
        label = {
            Modality.IMAGE: "静态图像",
            Modality.VIDEO: "视频",
            Modality.AUDIO: "音频",
            Modality.AV: "音视频复合",
        }.get(modality, "未知媒体")
        self._emit(
            AgentEventType.MEDIA_IDENTIFIED,
            f"识别输入类型：{label}（{self.media.filename}）",
            progress=0.05,
            payload={
                "modality": modality.value,
                "width": self.media.width,
                "height": self.media.height,
                "duration_sec": self.media.duration_sec,
                "fps": self.media.fps,
                "has_audio": self.media.has_audio,
                "sha256": self.media.sha256,
            },
        )
        self._add_evidence(
            "识别输入类型",
            f"媒体类型判定为 {label}，尺寸 {self.media.width}×{self.media.height}"
            + (f"，时长 {self.media.duration_sec:.2f}s" if self.media.duration_sec else ""),
            level=EvidenceLevel.INFO,
            data={"modality": modality.value},
        )

        # Container vs extension: a file named *.jpg is frequently something
        # else. Say it plainly — the whole compression history depends on it.
        if getattr(self.media, "container_format", ""):
            note = getattr(self.media, "format_note", "")
            if getattr(self.media, "suffix_mismatch", False):
                self._add_evidence(
                    "容器格式与后缀不一致",
                    note
                    + "。压缩历史只能按实际容器判断，"
                    + "JPEG 质量/双重压缩线索对该文件不适用。",
                    level=EvidenceLevel.MEDIUM,
                    data={
                        "container_format": self.media.container_format,
                        "suffix_mismatch": True,
                    },
                )
            else:
                self._add_evidence(
                    "容器格式",
                    f"实际容器格式为 {self.media.container_format}，与后缀一致。",
                    level=EvidenceLevel.INFO,
                    data={"container_format": self.media.container_format},
                )

    def _prepare_payload(self) -> Dict[str, Any]:
        """Load the media into memory and detect faces."""
        payload: Dict[str, Any] = {}
        modality = self.media.modality

        if modality == Modality.IMAGE:
            image = self._load_image()
            payload["image"] = image
            # The compression operator reads the *container* (real JPEG
            # quantisation tables), which the decoded array no longer carries.
            payload["source_path"] = str(self.source_path)
            faces = self._detect_faces(image)
            payload["faces"] = faces
            payload["face_count"] = len(faces)
        elif modality in (Modality.VIDEO, Modality.AV):
            frames, video = self._load_video()
            payload["frames"] = frames
            payload["video"] = video
            payload["frame_times"] = [float(getattr(f, "timestamp", i / 25.0)) for i, f in enumerate(frames)]
            payload["source_fps"] = float(self.media.fps or 0.0)
            # Operators reason about the *sampled* sequence, not the container:
            # passing the container fps here silently corrupts every spectral
            # estimate (heart rate, flow velocity, temporal windows).
            payload["fps"] = self._sampling_fps(frames)
            self._emit(
                AgentEventType.LOG,
                f"抽帧完成：{len(frames)} 帧，采样率 {payload['fps']:.2f} fps"
                f"（源 {payload['source_fps']:.2f} fps）",
                progress=0.11,
                payload={"sampled_fps": payload["fps"], "source_fps": payload["source_fps"]},
            )
            faces = self._detect_faces_in_video(frames)
            payload["faces"] = faces
            payload["face_count"] = sum(1 for f in faces if f)
            payload["video_path"] = str(self.source_path)

            # Extract embedded audio track for AV containers (or videos with sound)
            # so audio anti-spoofing (AASIST + LFCC-Phase) runs alongside video deepfake detection.
            if modality == Modality.AV or bool(self.media.has_audio):
                try:
                    samples, sample_rate = self._load_audio()
                    if samples is not None and samples.size >= 3200:
                        payload["samples"] = samples
                        payload["sample_rate"] = sample_rate
                        dur = samples.size / max(1, sample_rate)
                        self.media.has_audio = True
                        self.media.modality = Modality.AV
                        self._emit(
                            AgentEventType.LOG,
                            f"已提取视频伴随音轨：{dur:.2f}s · {sample_rate} Hz（启用音视频联合取证）",
                            progress=0.18,
                            payload={"audio_duration_sec": round(dur, 3), "sample_rate": sample_rate},
                        )
                    elif modality == Modality.AV:
                        self.media.modality = Modality.VIDEO
                except Exception as exc:
                    logger.info("video audio extraction skipped for %s: %s", self.source_path.name, exc)
                    if modality == Modality.AV:
                        self.media.modality = Modality.VIDEO
        elif modality == Modality.AUDIO:
            samples, sample_rate = self._load_audio()
            payload["samples"] = samples
            payload["sample_rate"] = sample_rate
        else:
            raise ValueError(f"unsupported media modality: {modality}")

        payload["media"] = self.media
        return payload

    def _load_image(self) -> np.ndarray:
        import cv2

        from services.core.utils import imread

        # Unicode-safe: ``cv2.imread`` returns None for non-ASCII paths, which
        # would turn a perfectly valid upload into "cannot decode image".
        image = imread(self.source_path, cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"cannot decode image {self.source_path}")
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    def _load_video(self):
        from services.media.frame_sampler import FrameSampler

        sampler = FrameSampler()
        frames = sampler.sample(self.source_path)
        if not frames:
            raise ValueError(f"cannot decode any frame from {self.source_path}")
        video = np.stack([f.image for f in frames], axis=0)
        self._emit(
            AgentEventType.LOG,
            f"已抽取 {len(frames)} 帧用于分析",
            progress=0.1,
            payload={"frame_count": len(frames)},
        )
        return frames, video

    @staticmethod
    def _sampling_fps(frames: List[Any]) -> float:
        """Effective frame rate of the sampled sequence.

        ``FrameSampler`` keeps every n-th frame, so the container fps is *not*
        the rate at which the operators see the signal. Derive it from the
        timestamps and fall back to the container rate only when the
        timestamps are unusable.
        """
        if len(frames) < 2:
            return 25.0
        span = float(getattr(frames[-1], "timestamp", 0.0)) - float(
            getattr(frames[0], "timestamp", 0.0)
        )
        if span <= 1e-6:
            return 25.0
        return round((len(frames) - 1) / span, 4)

    def _load_audio(self):
        from services.media.audio_extractor import load_audio

        samples, sample_rate = load_audio(self.source_path, sample_rate=16000, mono=True)
        return samples, sample_rate

    def _detect_faces(self, image: np.ndarray) -> List[Any]:
        from services.face.detector import build_face_detector

        detector = build_face_detector()
        faces = detector.detect(image)
        if faces:
            self._emit(
                AgentEventType.FACE_DETECTED,
                f"检测到 {len(faces)} 个面部区域",
                progress=0.12,
                payload={"faces": [f.to_dict() for f in faces]},
            )
            self._add_evidence(
                "检测到人脸区域",
                f"在图像中检测到 {len(faces)} 个面部区域，最大面积占比 "
                f"{max(f.area for f in faces) / max(1, image.shape[0] * image.shape[1]):.3f}",
                level=EvidenceLevel.INFO,
                score=float(max(f.score for f in faces)),
                data={"face_count": len(faces)},
            )
        else:
            self._emit(
                AgentEventType.LOG,
                "未检测到人脸区域",
                progress=0.12,
                payload={"face_count": 0},
            )
        return faces

    def _detect_faces_in_video(self, frames: List[Any]) -> List[Any]:
        from services.face.detector import build_face_detector
        from services.face.tracker import FaceTracker

        detector = build_face_detector()
        tracker = FaceTracker()
        per_frame_faces: List[Any] = []
        tracked_total = 0
        # Stride face detection on long sampled clips (~24 keyframe probes) and
        # propagate the tracked ROI across adjacent frames to cut CPU latency 4-6x.
        stride = max(1, len(frames) // 24) if len(frames) > 24 else 1
        last_faces: List[Any] = []
        for idx, frame in enumerate(frames):
            if idx % stride == 0 or idx == len(frames) - 1:
                faces = detector.detect(frame.image)
                if faces:
                    faces = tracker.update(faces)
                    tracked_total = max(tracked_total, tracker.active_tracks)
                last_faces = faces
            else:
                faces = last_faces
            per_frame_faces.append(faces)

        detected = sum(1 for f in per_frame_faces if f)
        if detected:
            self._emit(
                AgentEventType.FACE_DETECTED,
                f"在 {detected}/{len(frames)} 帧中检测到人脸",
                progress=0.15,
                payload={"frames_with_faces": detected, "total_frames": len(frames)},
            )
            self._emit(
                AgentEventType.FACE_TRACKING,
                f"启用逐帧人脸跟踪，共 {tracked_total} 条轨迹",
                progress=0.17,
                payload={"tracks": tracker.track_summary()},
            )
            self._add_evidence(
                "启用逐帧人脸跟踪",
                f"{detected}/{len(frames)} 帧含人脸，跟踪到 {tracked_total} 条人脸轨迹",
                level=EvidenceLevel.INFO,
                score=clamp(detected / max(1, len(frames))),
                data={"tracks": tracker.track_summary()},
            )
        return per_frame_faces
    # ------------------------------------------------------------------ #
    def _plan(self, payload: Dict[str, Any]) -> Any:
        raw_faces = payload.get("faces") or []
        if self.media.modality == Modality.IMAGE:
            has_face = bool(raw_faces)
        else:
            has_face = any(bool(f) for f in raw_faces)
        has_audio_samples = (
            payload.get("samples") is not None and len(payload["samples"]) >= 3200
        )
        analysis_mode = str(self.media.extra.get("analysis_mode") or "forensics")
        plan = plan_for(
            self.media,
            has_face=has_face,
            analysis_mode=analysis_mode,
            has_audio_samples=has_audio_samples,
        )
        mode_label = {
            "aigc": "AIGC生成检测",
            "auto": "智能全能联检（级联路由）",
        }.get(analysis_mode, "篡改取证")
        mission = mode_label
        labels = [tool_label(op) for op in plan.operators]
        self._emit(
            AgentEventType.PLAN_CREATED,
            f"已选定检测方法（{mission}）：" + "、".join(labels),
            progress=0.2,
            payload={**plan.to_dict(), "analysis_mode": analysis_mode},
        )
        required_txt = "、".join(tool_label(op) for op in plan.required) or "无"
        optional_txt = "、".join(tool_label(op) for op in plan.optional) or "无"
        self._add_evidence(
            f"确定{mission}检测方案",
            f"将重点使用：{required_txt}"
            + (f"；必要时补充：{optional_txt}" if plan.optional else ""),
            level=EvidenceLevel.INFO,
            data={**plan.to_dict(), "analysis_mode": analysis_mode},
        )
        return plan

    def _run_wave_operators(
        self,
        operators: List[str],
        context: OperatorContext,
        *,
        max_workers: int,
        start_progress: float,
        end_progress: float,
        start_prefix: str,
        finish_prefix: str,
    ) -> List[ToolResult]:
        """Run an operator batch with thread-safe monotonic progress updates."""
        total = max(1, len(operators))
        span = max(0.0, end_progress - start_progress)
        lock = threading.Lock()
        state = {"started": 0, "finished": 0, "progress": start_progress}

        def on_start(tool: str) -> None:
            with lock:
                state["started"] += 1
                candidate = start_progress + span * 0.25 * (state["started"] / total)
                state["progress"] = min(end_progress - 0.02, max(state["progress"], candidate))
                prog = round(state["progress"], 3)
            self._emit(
                AgentEventType.TOOL_STARTED,
                f"{start_prefix}{tool_label(tool)}",
                tool=tool,
                progress=prog,
            )

        def on_finish(result: ToolResult) -> None:
            level = EvidenceLevel.LOW
            label = tool_label(result.tool)
            message = f"{finish_prefix}{label}"
            if result.status == "failed":
                level = EvidenceLevel.HIGH
                message = f"检测失败：{label}"
            elif result.status == "skipped":
                level = EvidenceLevel.INFO
                message = f"已跳过：{label}"
            with lock:
                state["finished"] += 1
                candidate = start_progress + span * (state["finished"] / total)
                state["progress"] = max(state["progress"], candidate)
                prog = round(state["progress"], 3)
            self._emit(
                AgentEventType.TOOL_FINISHED,
                message,
                tool=result.tool,
                level=level,
                progress=prog,
                payload=result.to_summary(),
            )

        return run_operators(operators, context, max_workers=max_workers, on_start=on_start, on_finish=on_finish)

    def _execute_primary(self, plan: Any, payload: Dict[str, Any]) -> List[ToolResult]:
        context = OperatorContext(
            job_id=self.job_id,
            media=self.media,
            artifact_dir=self.artifact_dir,
            stem="primary",
            extra=payload,
        )

        operators = plan.operators
        self._attempted = list(operators)
        results = self._run_wave_operators(
            operators,
            context,
            max_workers=4,
            start_progress=0.24,
            end_progress=0.54,
            start_prefix="正在检测：",
            finish_prefix="完成：",
        )

        # Surface the effective sampling rate next to the physiological results:
        # the operators reason about the sampled sequence, and the UI has to be
        # able to show which clock the reported BPM belongs to.
        sampled_fps = payload.get("fps")
        for result in results:
            if result.tool in ("rppg", "rppg_toolbox", "pyvhr") and sampled_fps:
                result.metrics.setdefault("sampled_fps", float(sampled_fps))
                result.metrics.setdefault("source_fps", float(payload.get("source_fps") or 0.0))

        for result in results:
            self._record_tool_evidence(result)
        return results

    def _record_tool_evidence(self, result: ToolResult) -> None:
        if result.role == "conditioning" and (result.status or "ok").lower() in ("ok", ""):
            m = result.metrics or {}
            bits = []
            quality = m.get("quality_estimate")
            if isinstance(quality, (int, float)) and quality and quality > 0:
                bits.append(f"估计 JPEG 质量 ≈{float(quality):.0f}")
            if m.get("resample_score"):
                bits.append(
                    f"重采样强度 {float(m['resample_score']):.2f}"
                    f"（周期≈{float(m.get('resample_period') or 1.0):.2f}px）"
                )
            if m.get("double_compression_score"):
                bits.append(f"二次压缩迹象 {float(m['double_compression_score']):.2f}")
            if m.get("cfa_score") is not None:
                bits.append(f"CFA 残差 {float(m['cfa_score']):.2f}")
            prov_summary = str(m.get("provenance_summary") or "")
            prov_chain = m.get("provenance_chain") or []
            desc = (
                "该算子不参与判定，只描述检材的压缩与重采样历史："
                + ("；".join(bits) if bits else "未获得可用质量指标")
                + "。定位类算子会据此下调权重。"
            )
            if prov_summary:
                desc += f" 编码史溯源：{prov_summary}。"
            self._add_evidence(
                "输入质量画像与编码溯源",
                desc,
                tool=result.tool,
                level=EvidenceLevel.INFO,
                score=float(m.get("inconsistency") or 0.0),
                confidence=result.reliability_score,
                supports="neutral",
                data={**result.to_summary(), "provenance_chain": prov_chain, "provenance_summary": prov_summary},
            )
            return

        verdict = policy.classify(result)
        status = (result.status or "ok").lower()
        if status in ("failed", "timeout"):
            level = EvidenceLevel.HIGH
            supports = "neutral"
        elif status in ("skipped", "unavailable", "inconclusive"):
            level = EvidenceLevel.INFO
            supports = "neutral"
        elif verdict == "fake":
            level = EvidenceLevel.MEDIUM
            supports = "fake"
        else:
            level = EvidenceLevel.LOW
            supports = "real"

        label = tool_label(result.tool)
        if status in ("failed", "timeout"):
            reason = (result.warnings or [""])[0]
            description = f"「{label}」未能完成检测（{reason or status}），结果未计入最终结论。"
        elif status in ("skipped", "unavailable"):
            description = f"「{label}」本次未启用：{(result.warnings or ['无说明'])[0]}"
        elif status == "inconclusive":
            reason = (result.warnings or [""])[0]
            description = f"「{label}」无法给出可靠结论（{reason or '输入条件不足'}），仅作参考。"
        else:
            description = (
                f"「{label}」认为伪造嫌疑{suspicion_phrase(result.fake_score)}；"
                f"结果可信度约 {int(round(result.reliability_score * 100))}%。"
            )
            stylized_note = str((result.metrics or {}).get("stylized_note") or "").strip()
            if stylized_note:
                description += f" {stylized_note}。"
            if result.localization_score >= 0.55 and result.tool != "effort":
                # "标出了可疑区域" alone reads as "the whole image is 99 %
                # suspicious". What the map actually says is "there is a small,
                # high-confidence region" — the area is the honest qualifier.
                area = float((result.metrics or {}).get("tampered_area_ratio") or 0.0)
                if area > 0:
                    description += (
                        f" 在画面中标出了局部可疑区域（面积约 {area * 100:.1f}%），"
                        "该比例反映区域大小，不代表整图嫌疑程度。"
                    )
                else:
                    description += " 并在画面中标出了可疑区域。"
        if result.warnings:
            # Keep warnings readable; drop raw backend jargon when possible.
            readable = [w for w in result.warnings[:2] if "backend" not in w.lower()]
            if readable and status in ("ok", ""):
                description += " " + " ".join(readable)

        self._add_evidence(
            f"检测结果：{label}",
            description,
            tool=result.tool,
            level=level,
            score=result.fake_score,
            confidence=result.confidence,
            supports=supports,
            artifacts=list(result.artifacts),
            data=result.to_summary(),
        )

    def _cascade_expand(
        self, plan: Any, payload: Dict[str, Any], results: List[ToolResult]
    ) -> List[ToolResult]:
        """Stage-2 adaptive cascade for ``analysis_mode='auto'`` images.

        Skips redundant heavy networks on clear AIGC / clear splice / clear clean
        images, while expanding full spatial-frequency + multi-AIGC stacks on
        ambiguous or re-encoded inputs.
        """
        mode = str(self.media.extra.get("analysis_mode") or "forensics").lower()
        if mode != "auto" or self.media.modality != Modality.IMAGE:
            return results

        from services.orchestrator.evidence_fusion import effective_fake

        by_tool = {r.tool: r for r in results}
        comp_m = (by_tool.get("compression").metrics or {}) if by_tool.get("compression") else {}
        q_est = float(comp_m.get("quality_estimate") or -1.0)
        trufor_s = effective_fake(by_tool["trufor"]) if "trufor" in by_tool and by_tool["trufor"].status == "ok" else 0.5
        aigc_primary_tool = "spec_clip" if "spec_clip" in by_tool else "effort"
        aigc_s = (
            effective_fake(by_tool[aigc_primary_tool])
            if aigc_primary_tool in by_tool and by_tool[aigc_primary_tool].status == "ok"
            else 0.5
        )

        already = set(by_tool.keys())
        extra: List[str] = []
        cascade_reason = ""
        if aigc_s >= 0.55 and trufor_s >= 0.50:
            # Dual-threat candidate (e.g., AI local inpainting, CGI/cutout composite):
            # corroborate BOTH AIGC and spatial-frequency localization channels!
            extra = [t for t in ("effort", "univfd", "fasnet", "mvssnet") if t not in already]
            cascade_reason = (
                f"首轮生成 ({aigc_s:.2f}) 与局部篡改 ({trufor_s:.2f}) 双通道均显著，"
                "联动全栈生成与空频定位算子双向互证"
            )
        elif aigc_s >= 0.55:
            # Suspected AIGC: include Effort (AUC 0.993) + zero-extra-VRAM UnivFD + NPR
            # so >=2 detectors can decisively convict true AIGC or 3-vs-1 suppress a lone outlier!
            extra = [t for t in ("effort", "univfd", "npr") if t not in already]
            cascade_reason = (
                f"首轮 AI 生成嫌疑显著 ({aigc_s:.2f})，追加 Effort、UnivFD 与 NPR 四算子交叉互证"
            )
        elif trufor_s >= 0.45:
            # Suspected local tamper: always run full 3-model localization jury (TruFor + FAS-Net + MVSS-Net)
            extra = [t for t in ("fasnet", "mvssnet") if t not in already]
            cascade_reason = (
                f"首轮局部篡改信号显著 ({trufor_s:.2f})，追加空频 FAS-Net 与边缘 MVSS-Net 三模型联合定罪"
            )
        elif (q_est <= 0 or q_est >= 60) and trufor_s < 0.25 and aigc_s < 0.25:
            # Fast clean pass: FAS-Net + zero-extra-VRAM UnivFD give 2 tamper + 2 AIGC clean votes!
            extra = [t for t in ("fasnet", "univfd") if t not in already]
            cascade_reason = "首轮双通道均呈强阴性，轻量补齐空频与生成双票后快速裁决放行"
        else:
            cands = ["fasnet", "mvssnet", "effort", "univfd", "npr"]
            extra = [t for t in cands if t not in already]
            cascade_reason = "检材存在重压缩或首轮信号位于边界带，按需流式激活全栈多算子深度裁决"

        extra = [t for t in extra if self.settings.model(t).enabled]
        if not extra:
            return results

        self._emit(
            AgentEventType.SECONDARY_VALIDATION,
            f"级联路由：{cascade_reason}",
            progress=0.52,
            payload={"tools": extra, "cascade_reason": cascade_reason},
        )
        self._add_evidence(
            "智能级联分流",
            cascade_reason + "：" + "、".join(tool_label(t) for t in extra),
            level=EvidenceLevel.INFO,
            data={"tools": extra},
        )
        context = OperatorContext(
            job_id=self.job_id,
            media=self.media,
            artifact_dir=self.artifact_dir,
            stem="cascade",
            extra=payload,
        )
        from services.core.memory_manager import get_memory_manager

        workers = 1 if get_memory_manager().effective_profile() == "low_memory" else 2
        extra_results = run_operators(extra, context, max_workers=workers)
        self._attempted.extend(extra)
        for result in extra_results:
            self._record_tool_evidence(result)
        return list(results) + list(extra_results)

    def _secondary_validation(
        self, plan: Any, payload: Dict[str, Any], results: List[ToolResult]
    ) -> List[ToolResult]:
        # The generation / auto cascade plans already manage their own cross-checks.
        if self.media.extra.get("analysis_mode") in ("aigc", "auto"):
            return results
        if not policy.should_run_secondary(results):
            return results

        failed = [
            r.tool for r in results if (r.status or "ok").lower() not in ("ok", "")
        ]
        extra = secondary_plan(
            plan,
            [r.fake_score for r in results if policy.is_usable(r) and r.role != "conditioning"],
            exclude=failed,
        )
        if not extra:
            return results

        extra_labels = [tool_label(op) for op in extra]
        self._emit(
            AgentEventType.SECONDARY_VALIDATION,
            "首轮结果不够明确，追加核对：" + "、".join(extra_labels),
            progress=0.55,
            payload={"tools": extra},
        )
        self._add_evidence(
            "追加二次核对",
            "首轮结论不够明确，继续使用「"
            + "」「".join(extra_labels)
            + "」交叉验证。",
            level=EvidenceLevel.INFO,
            data={"tools": extra},
        )

        context = OperatorContext(
            job_id=self.job_id,
            media=self.media,
            artifact_dir=self.artifact_dir,
            stem="secondary",
            extra=payload,
        )

        extra_results = self._run_wave_operators(
            extra,
            context,
            max_workers=2,
            start_progress=0.56,
            end_progress=0.82,
            start_prefix="二次核对：",
            finish_prefix="二次核对完成：",
        )
        self._attempted.extend(extra)
        for result in extra_results:
            self._record_tool_evidence(result)
        return list(results) + list(extra_results)

    def _analyze_conflicts(self, results: List[ToolResult]) -> List[Conflict]:
        raw_conflicts = policy.detect_conflicts(results)
        policy.resolve_conflicts(raw_conflicts, results)
        self.conflicts = [Conflict(**c) for c in raw_conflicts]

        for conflict in self.conflicts:
            self._emit(
                AgentEventType.CONFLICT_DETECTED,
                f"证据冲突：{conflict.description}",
                level=EvidenceLevel.MEDIUM if conflict.severity == "medium" else EvidenceLevel.HIGH,
                payload=conflict.model_dump(mode="json"),
            )
            self._add_evidence(
                "检测到证据冲突",
                conflict.description,
                level=EvidenceLevel.MEDIUM,
                supports="neutral",
                data={"resolution": conflict.resolution},
            )
        if not self.conflicts:
            self._add_evidence(
                "多项检测结论一致",
                "不同检测方法给出的方向基本一致，没有明显互相打架的情况。",
                level=EvidenceLevel.INFO,
                supports="neutral",
            )
        return self.conflicts

    def _build_ensemble_mask(self, results: List[ToolResult], payload: Dict[str, Any]) -> Dict[str, Any]:
        """Fuse pixel-level masks across gated localisers when >=2 ran natively."""
        try:
            if self.media.modality != Modality.IMAGE:
                return {}
            if str(self.media.extra.get("analysis_mode") or "forensics") == "aigc":
                return {}
            from services.image_forensics.ensemble_mask import build_ensemble_localization

            info = build_ensemble_localization(
                results,
                payload.get("image"),
                self.artifact_dir,
                stem="ensemble",
            )
            return info or {}
        except Exception as exc:
            logger.debug("ensemble mask skipped: %s", exc)
            return {}

    def _build_timeline(self, results: List[ToolResult]) -> None:
        for result in results:
            timeline = result.metrics.get("timeline") if isinstance(result.metrics, dict) else None
            if timeline:
                for entry in timeline:
                    self.timeline.append(
                        {
                            "time": entry.get("time", 0.0),
                            "score": entry.get("score", 0.0),
                            "peak": entry.get("peak", entry.get("score", 0.0)),
                            "tool": result.tool,
                        }
                    )
        self.timeline.sort(key=lambda item: item.get("time", 0.0))

    @staticmethod
    def _narrative_provenance() -> Dict[str, Any]:
        """Machine-readable record of the prose layer (never shown to readers)."""
        try:
            from services.reasoning import llm_client

            health = llm_client.health()
            return {
                "enabled": bool(health.get("enabled")),
                "model": health.get("last_model"),
                "chain": health.get("models", [])[:3],
            }
        except Exception:  # pragma: no cover - optional dependency
            return {"enabled": False}

    def _write_integrity_manifest(self, results: List[ToolResult], fusion, started: float) -> None:
        """D1: persist sha256 manifest for inputs / weights / artefacts."""
        try:
            from datetime import datetime, timezone

            from services.storage.manifest import (
                build_manifest,
                collect_artifact_entries,
                collect_input_entry,
                operator_weight_entry,
                write_manifest,
            )

            artifact_paths = []
            for r in results:
                for uri in list(r.artifacts or []) + [r.mask_uri, r.heatmap_uri]:
                    if not uri:
                        continue
                    p = Path(str(uri).replace("artifact://", ""))
                    if not p.is_absolute():
                        p = self.artifact_dir / p.name
                    artifact_paths.append(p)
            for child in self.artifact_dir.rglob("*"):
                if child.is_file() and child.name != "manifest.json":
                    artifact_paths.append(child)

            started_at = datetime.fromtimestamp(started, tz=timezone.utc).isoformat()
            finished_at = datetime.now(timezone.utc).isoformat()
            ops = [operator_weight_entry(r.tool, None) for r in results]
            manifest = build_manifest(
                job_id=self.job_id,
                inputs=[collect_input_entry(self.source_path)],
                operators=ops,
                artifacts=collect_artifact_entries(artifact_paths),
                started_at=started_at,
                finished_at=finished_at,
                extra={
                    "verdict": getattr(fusion, "verdict", None),
                    "authenticity_score": getattr(fusion, "authenticity_score", None),
                    # Provenance for the prose layer lives here, machine-side:
                    # the report body carries no attribution line, but the
                    # evidence chain still records whether a narrative was
                    # drafted and with which model id.
                    "narrative": self._narrative_provenance(),
                },
            )
            write_manifest(self.artifact_dir, manifest)
        except Exception as exc:  # pragma: no cover - integrity must not kill the job
            logger.warning("manifest write skipped for %s: %s", self.job_id, exc)

    def _collect_artifacts(self, results: List[ToolResult]) -> Dict[str, str]:
        """Index every artefact by a readable name.

        The mask and the heatmap get their own canonical keys; the remaining
        artefacts are keyed by their file name. Duplicates (the mask often
        also appears in ``tool_result.artifacts``) are skipped.
        """
        artifacts: Dict[str, str] = {}
        seen: set[str] = set()

        for result in results:
            if result.mask_uri and result.mask_uri not in seen:
                artifacts[f"{result.tool}_mask"] = result.mask_uri
                seen.add(result.mask_uri)
            if result.heatmap_uri and result.heatmap_uri not in seen:
                artifacts[f"{result.tool}_heatmap"] = result.heatmap_uri
                seen.add(result.heatmap_uri)
            for uri in result.artifacts:
                if uri in seen:
                    continue
                artifacts[f"{result.tool}_{Path(uri).name}"] = uri
                seen.add(uri)
        return artifacts

    def _summarize(self, fusion, conflicts: List[Conflict], results: List[ToolResult]) -> None:
        authenticity_pct = int(round(fusion.authenticity_score * 100))
        confidence_pct = int(round(fusion.authenticity_score_confidence * 100))
        coverage_pct = int(round((fusion.coverage or 0.0) * 100))

        if fusion.verdict == "inconclusive":
            summary = (
                f"综合结论：证据不足，无法判定。"
                f"（可用算子 {fusion.n_usable}/{fusion.n_planned}，覆盖度 {coverage_pct}%，"
                f"判定把握 {confidence_pct}%）{fusion.inconclusive_reason}"
            )
            level = EvidenceLevel.INFO
            supports = "neutral"
        else:
            risk = fusion.risk_level.value
            summary = (
                f"综合结论：{risk_phrase(risk)}。"
                f"当前判断该内容约有 {authenticity_pct}% 像真实内容，"
                f"结论把握约 {confidence_pct}%（算子覆盖度 {coverage_pct}%）。"
            )
            level_map = {
                "critical": EvidenceLevel.CRITICAL,
                "high": EvidenceLevel.HIGH,
                "medium": EvidenceLevel.MEDIUM,
                "low": EvidenceLevel.LOW,
                "minimal": EvidenceLevel.INFO,
            }
            level = level_map.get(risk, EvidenceLevel.INFO)
            supports = "fake" if fusion.authenticity_score < 0.5 else "real"

        self._emit(
            AgentEventType.SCORE_FUSED,
            summary,
            progress=0.9,
            payload=fusion.model_dump(mode="json"),
        )
        self._add_evidence(
            "综合结论",
            summary,
            level=level,
            score=fusion.authenticity_score,
            confidence=fusion.authenticity_score_confidence,
            supports=supports,
            data={"fusion": fusion.model_dump(mode="json")},
        )

        if fusion.missing_tools:
            names = "、".join(tool_label(item["tool"]) for item in fusion.missing_tools[:8])
            self._add_evidence(
                "证据完整性",
                f"{len(fusion.missing_tools)} 项计划内算子未产出证据：{names}。"
                f"这些缺口已计入覆盖度，不会被当作「未发现异常」。",
                level=EvidenceLevel.MEDIUM,
                supports="neutral",
                data={"missing": fusion.missing_tools},
            )
