"""Enterprise Operations API: Batch Triage, CSV Export & Live Memory/Policy Governance.

Designed for real enterprise deployments (e-commerce dispute triage, insurance
claim anti-fraud, social content compliance, and low-RAM desktop workstations):
  - ``GET  /enterprise/system``        — live RAM/VRAM telemetry, resident models & active profiles
  - ``POST /enterprise/system/profile`` — switch hardware memory profile or business decision policy
  - ``POST /enterprise/system/unload``  — 1-click release of all resident neural weights
  - ``POST /enterprise/batch``          — multi-file batch submission queued safely under RAM budget
  - ``GET  /enterprise/batch/{batch_id}`` — real-time batch disposition summary (Pass / Reject / Review)
  - ``GET  /enterprise/batch/{batch_id}/export.csv`` — Excel-ready UTF-8-BOM enterprise audit sheet
"""
from __future__ import annotations

import csv
import io
import json
import re
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from apps.api.dependencies import api_key_dep, result_store_dep, settings_dep, storage_dep
from apps.api.routes.upload import ALLOWED_SUFFIXES, ANALYSIS_MODES, DECISION_POLICIES
from apps.worker.job_runner import job_status, submit_job
from schemas.forensic_result import JobStatus, MediaMetadata, Modality
from services.core.logging import get_logger
from services.core.memory_manager import VALID_RESOURCE_PROFILES, get_memory_manager
from services.media.media_inspector import identify_modality, read_metadata
from services.orchestrator.meta_fuser import classify_enterprise_disposition

logger = get_logger(__name__)

router = APIRouter(prefix="/enterprise", tags=["enterprise"])

_BATCH_ID_RE = re.compile(r"^batch-[a-f0-9]{10,24}$")

RESOURCE_PROFILE_DESCRIPTIONS: List[Dict[str, str]] = [
    {
        "key": "auto",
        "label": "智能自适应（推荐）",
        "description": "自动检测本机内存与显存水位：小内存电脑自动启用流式卸载，大内存服务器常驻加速",
    },
    {
        "key": "low_memory",
        "label": "轻量省内存模式（≤16GB 电脑）",
        "description": "限制最多常驻 1–2 个模型，推理完按需自动释放权重，保障小内存笔记本全模型原生流畅运行",
    },
    {
        "key": "balanced",
        "label": "均衡常驻模式",
        "description": "保留最近常用的 3–4 个核心算子常驻显存，兼顾响应速度与内存占用",
    },
    {
        "key": "enterprise",
        "label": "企业服务器高吞吐模式",
        "description": "多算子全常驻显存池 + 多并发队列，适用于 32GB+ 内存及大显存服务器",
    },
]


class SystemProfileUpdate(BaseModel):
    resource_profile: Optional[str] = None
    decision_policy: Optional[str] = None


def _batch_dir() -> Path:
    d = settings_dep().result_dir / "batches"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _validate_batch_id(batch_id: str) -> str:
    if not _BATCH_ID_RE.match(batch_id or ""):
        raise HTTPException(status_code=400, detail="invalid batch_id")
    return batch_id


@router.get("/system", dependencies=[Depends(api_key_dep)])
async def enterprise_system_status() -> Dict[str, Any]:
    settings = settings_dep()
    mgr = get_memory_manager()
    presets_cfg = (settings.thresholds or {}).get("decision_policy_presets") or {}
    decision_policies = [
        {
            "key": k,
            "label": str(v.get("label") or k),
            "description": str(v.get("description") or ""),
        }
        for k, v in presets_cfg.items()
    ]
    active_policy = str((settings.runtime or {}).get("decision_policy") or "enterprise_balanced")
    return {
        "memory": mgr.snapshot(),
        "resource_profiles": RESOURCE_PROFILE_DESCRIPTIONS,
        "decision_policies": decision_policies,
        "active_decision_policy": active_policy,
    }


@router.post("/system/profile", dependencies=[Depends(api_key_dep)])
async def update_system_profile(body: SystemProfileUpdate) -> Dict[str, Any]:
    settings = settings_dep()
    mgr = get_memory_manager()
    if body.resource_profile is not None:
        rp = body.resource_profile.strip().lower()
        if rp not in VALID_RESOURCE_PROFILES:
            raise HTTPException(
                status_code=400,
                detail=f"unsupported resource_profile '{body.resource_profile}'. allowed: {VALID_RESOURCE_PROFILES}",
            )
        mgr.set_profile(rp)
    if body.decision_policy is not None:
        dp = body.decision_policy.strip().lower()
        if dp not in DECISION_POLICIES:
            raise HTTPException(
                status_code=400,
                detail=f"unsupported decision_policy '{body.decision_policy}'. allowed: {sorted(DECISION_POLICIES)}",
            )
        settings.runtime["decision_policy"] = dp

    return await enterprise_system_status()


@router.post("/system/unload", dependencies=[Depends(api_key_dep)])
async def unload_all_models() -> Dict[str, Any]:
    mgr = get_memory_manager()
    stats = mgr.unload_all()
    return {"status": "ok", **stats, "memory": mgr.snapshot()}


@router.post("/batch", dependencies=[Depends(api_key_dep)])
async def create_batch_inspection(
    files: List[UploadFile] = File(...),
    analysis_mode: str = Form("auto"),
    decision_policy: str = Form("enterprise_balanced"),
    resource_profile: Optional[str] = Form(None),
) -> Dict[str, Any]:
    if not files:
        raise HTTPException(status_code=400, detail="no files uploaded")
    if len(files) > 50:
        raise HTTPException(status_code=400, detail="maximum 50 files per batch")

    mode = (analysis_mode or "auto").strip().lower()
    if mode not in ANALYSIS_MODES:
        raise HTTPException(status_code=400, detail=f"unsupported analysis_mode '{mode}'")

    pol = (decision_policy or "enterprise_balanced").strip().lower()
    if pol not in DECISION_POLICIES:
        raise HTTPException(status_code=400, detail=f"unsupported decision_policy '{pol}'")

    if resource_profile:
        rp = resource_profile.strip().lower()
        if rp in VALID_RESOURCE_PROFILES:
            get_memory_manager().set_profile(rp)

    settings = settings_dep()
    storage = storage_dep()
    max_bytes = settings.max_upload_mb * 1024 * 1024

    batch_id = f"batch-{uuid.uuid4().hex[:12]}"
    entries: List[Dict[str, Any]] = []
    skipped: List[Dict[str, str]] = []

    for up in files:
        raw_name = Path((up.filename or "upload.bin").replace("\x00", "")).name
        suffix = Path(raw_name).suffix.lower()
        if suffix not in ALLOWED_SUFFIXES:
            skipped.append({"filename": raw_name, "reason": f"不支持的文件格式 {suffix}"})
            continue

        job_id = f"job-{uuid.uuid4().hex[:12]}"
        target = storage.upload_path(job_id, raw_name)
        written = 0
        too_large = False
        with target.open("wb") as fh:
            while True:
                chunk = await up.read(1 << 20)
                if not chunk:
                    break
                written += len(chunk)
                if written > max_bytes:
                    too_large = True
                    break
                fh.write(chunk)
        if too_large or written == 0:
            target.unlink(missing_ok=True)
            skipped.append({"filename": raw_name, "reason": "文件为空或超过大小限制"})
            continue

        modality = identify_modality(target, up.content_type or "")
        if modality == Modality.UNKNOWN:
            target.unlink(missing_ok=True)
            skipped.append({"filename": raw_name, "reason": "无法识别媒体容器类型"})
            continue

        media: MediaMetadata = read_metadata(target, modality)
        effective_mode = "forensics" if (mode == "aigc" and modality == Modality.AUDIO) else mode
        media.extra["analysis_mode"] = effective_mode
        media.extra["decision_policy"] = pol
        media.extra["batch_id"] = batch_id

        submit_job(job_id, target, media)
        entries.append(
            {
                "job_id": job_id,
                "filename": raw_name,
                "modality": modality.value,
                "size_bytes": written,
                "sha256": media.sha256,
            }
        )

    if not entries:
        raise HTTPException(status_code=400, detail={"message": "没有有效检材可分析", "skipped": skipped})

    manifest = {
        "batch_id": batch_id,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "analysis_mode": mode,
        "decision_policy": pol,
        "entries": entries,
        "skipped": skipped,
    }
    (_batch_dir() / f"{batch_id}.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return {
        "batch_id": batch_id,
        "total_accepted": len(entries),
        "skipped": skipped,
        "analysis_mode": mode,
        "decision_policy": pol,
        "jobs": entries,
    }


def _compile_batch_report(batch_id: str) -> Dict[str, Any]:
    _validate_batch_id(batch_id)
    path = _batch_dir() / f"{batch_id}.json"
    if not path.exists():
        raise HTTPException(status_code=404, detail="unknown batch_id")

    manifest = json.loads(path.read_text(encoding="utf-8"))
    store = result_store_dep()
    pol = str(manifest.get("decision_policy") or "enterprise_balanced")

    items: List[Dict[str, Any]] = []
    counts = {"auto_pass": 0, "auto_reject": 0, "manual_review": 0}
    n_done = 0
    n_failed = 0

    for entry in manifest.get("entries") or []:
        jid = entry["job_id"]
        res = store.load(jid)
        if res is not None:
            if res.status == JobStatus.COMPLETED and res.fusion is not None:
                n_done += 1
                qp = res.fusion.quality_profile or {}
                triage = qp.get("enterprise_triage") or classify_enterprise_disposition(
                    res.fusion.verdict,
                    res.fusion.authenticity_score,
                    res.fusion.per_modality or {},
                    pol,
                )
                act = str(triage.get("enterprise_action") or "manual_review")
                if act in counts:
                    counts[act] += 1
                items.append(
                    {
                        **entry,
                        "status": res.status.value,
                        "progress": 1.0,
                        "verdict": res.fusion.verdict,
                        "authenticity_score": res.fusion.authenticity_score,
                        "confidence": res.fusion.authenticity_score_confidence,
                        "enterprise_action": act,
                        "enterprise_action_label": triage.get("enterprise_action_label", ""),
                        "threat_category": triage.get("threat_category", ""),
                        "threat_label": triage.get("threat_label", ""),
                        "duration_ms": res.duration_ms,
                    }
                )
            else:
                n_failed += 1
                items.append(
                    {
                        **entry,
                        "status": res.status.value,
                        "progress": 1.0,
                        "verdict": "failed",
                        "authenticity_score": None,
                        "confidence": None,
                        "enterprise_action": "manual_review",
                        "enterprise_action_label": "执行异常·需复核",
                        "threat_category": "error",
                        "threat_label": "算子执行失败",
                        "duration_ms": res.duration_ms,
                    }
                )
        else:
            st = job_status(jid) or {"status": "pending", "progress": 0.0}
            items.append(
                {
                    **entry,
                    "status": st.get("status", "pending"),
                    "progress": float(st.get("progress") or 0.0),
                    "verdict": None,
                    "authenticity_score": None,
                    "confidence": None,
                    "enterprise_action": "pending",
                    "enterprise_action_label": "排队/检测中",
                    "threat_category": "",
                    "threat_label": "",
                    "duration_ms": 0,
                }
            )

    total = max(1, len(items))
    finished = n_done + n_failed
    decided_auto = counts["auto_pass"] + counts["auto_reject"]
    auto_rate = round(decided_auto / max(1, n_done), 4) if n_done > 0 else 0.0

    return {
        "batch_id": batch_id,
        "created_at": manifest.get("created_at"),
        "analysis_mode": manifest.get("analysis_mode"),
        "decision_policy": pol,
        "total": len(items),
        "completed": n_done,
        "failed": n_failed,
        "running": len(items) - finished,
        "done": finished == len(items),
        "progress": round(sum(float(it.get("progress") or 0.0) for it in items) / total, 4),
        "summary": {
            **counts,
            "automation_rate": auto_rate,
            "review_rate": round(counts["manual_review"] / max(1, n_done), 4) if n_done > 0 else 0.0,
        },
        "items": items,
        "skipped": manifest.get("skipped") or [],
    }


@router.get("/batch/{batch_id}", dependencies=[Depends(api_key_dep)])
async def get_batch_status(batch_id: str) -> Dict[str, Any]:
    return _compile_batch_report(batch_id)


@router.get("/batch/{batch_id}/export.csv", dependencies=[Depends(api_key_dep)])
async def export_batch_csv(batch_id: str) -> StreamingResponse:
    report = _compile_batch_report(batch_id)
    buf = io.StringIO()
    buf.write("\ufeff")  # UTF-8 BOM for direct Excel compatibility
    writer = csv.writer(buf)
    writer.writerow(
        [
            "序号",
            "任务ID",
            "文件名",
            "模态",
            "企业自动分流动作",
            "风险归因类型",
            "真实性得分",
            "置信度",
            "三态结论",
            "耗时(ms)",
            "检材SHA256",
        ]
    )
    for idx, it in enumerate(report["items"], start=1):
        auth = it.get("authenticity_score")
        conf = it.get("confidence")
        writer.writerow(
            [
                idx,
                it.get("job_id", ""),
                it.get("filename", ""),
                it.get("modality", ""),
                it.get("enterprise_action_label", ""),
                it.get("threat_label", ""),
                f"{auth:.4f}" if isinstance(auth, (int, float)) else "",
                f"{conf:.4f}" if isinstance(conf, (int, float)) else "",
                it.get("verdict") or it.get("status", ""),
                it.get("duration_ms", 0),
                it.get("sha256", ""),
            ]
        )
    data = buf.getvalue().encode("utf-8")
    return StreamingResponse(
        io.BytesIO(data),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{batch_id}_audit.csv"'},
    )
