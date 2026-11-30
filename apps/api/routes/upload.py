"""Upload endpoint: accepts media, creates a job and starts the analysis."""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status

from apps.api.dependencies import api_key_dep, settings_dep, storage_dep
from schemas.forensic_result import JobStatus, MediaMetadata, Modality, UploadResponse
from services.core.logging import get_logger
from services.media.media_inspector import identify_modality, read_metadata

logger = get_logger(__name__)

router = APIRouter(prefix="/upload", tags=["upload"])

ALLOWED_SUFFIXES = {
    ".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp",
    ".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v",
    ".wav", ".mp3", ".flac", ".m4a", ".aac", ".ogg", ".opus",
}

ANALYSIS_MODES = {"forensics", "aigc", "auto"}
DECISION_POLICIES = {"forensic_strict", "enterprise_balanced", "enterprise_auto"}


async def _ingest_single_upload(
    file: UploadFile,
    *,
    auto_start: bool,
    analysis_mode: str,
    decision_policy: Optional[str],
    settings: Any,
    storage: Any,
) -> UploadResponse:
    raw_name = (file.filename or "upload.bin").replace("\x00", "")
    if "/" in raw_name or "\\" in raw_name or Path(raw_name).name != raw_name:
        raise HTTPException(
            status_code=400, detail="invalid filename: path separators are not allowed"
        )
    filename = raw_name
    if filename in ("", ".", ".."):
        raise HTTPException(status_code=400, detail="invalid filename")
    suffix = Path(filename).suffix.lower()
    if suffix not in ALLOWED_SUFFIXES:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=f"unsupported file type '{suffix}'. allowed: {sorted(ALLOWED_SUFFIXES)}",
        )

    job_id = f"job-{uuid.uuid4().hex[:12]}"
    target = storage.upload_path(job_id, filename)

    max_bytes = settings.max_upload_mb * 1024 * 1024
    written = 0
    with target.open("wb") as fh:
        while True:
            chunk = await file.read(1 << 20)
            if not chunk:
                break
            written += len(chunk)
            if written > max_bytes:
                fh.close()
                target.unlink(missing_ok=True)
                raise HTTPException(
                    status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                    detail=f"file exceeds {settings.max_upload_mb} MB limit",
                )
            fh.write(chunk)

    if written == 0:
        target.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="uploaded file is empty")

    modality = identify_modality(target, file.content_type or "")
    if modality == Modality.UNKNOWN:
        target.unlink(missing_ok=True)
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail="could not determine the media type of the uploaded file",
        )

    media: MediaMetadata = read_metadata(target, modality)

    mode = (analysis_mode or "forensics").strip().lower()
    if mode not in ANALYSIS_MODES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"unsupported analysis_mode '{analysis_mode}'. allowed: {sorted(ANALYSIS_MODES)}",
        )
    if mode == "aigc" and modality not in (Modality.IMAGE, Modality.VIDEO, Modality.AV, Modality.AUDIO):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="AIGC generation detection currently supports image/video/audio only",
        )
    media.extra["analysis_mode"] = mode
    if decision_policy:
        pol = decision_policy.strip().lower()
        if pol not in DECISION_POLICIES:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"unsupported decision_policy '{decision_policy}'. allowed: {sorted(DECISION_POLICIES)}",
            )
        media.extra["decision_policy"] = pol

    from apps.worker.job_runner import submit_job

    if auto_start:
        submit_job(job_id, target, media)

    try:
        from services.storage.audit import append_audit

        append_audit(
            "upload",
            job_id=job_id,
            filename=filename,
            modality=modality.value,
            mode=mode,
            bytes=written,
        )
    except Exception:
        pass

    logger.info(
        "upload accepted: job=%s file=%s modality=%s mode=%s",
        job_id,
        filename,
        modality.value,
        mode,
    )
    return UploadResponse(
        job_id=job_id,
        status=JobStatus.PENDING,
        modality=modality,
        filename=filename,
        media=media,
        analysis_mode=mode,
    )


@router.post("", response_model=UploadResponse, dependencies=[Depends(api_key_dep)])
async def upload(
    file: UploadFile = File(...),
    auto_start: bool = True,
    analysis_mode: str = Form("forensics"),
    decision_policy: Optional[str] = Form("enterprise_balanced"),
) -> UploadResponse:
    settings = settings_dep()
    storage = storage_dep()
    return await _ingest_single_upload(
        file,
        auto_start=auto_start,
        analysis_mode=analysis_mode,
        decision_policy=decision_policy,
        settings=settings,
        storage=storage,
    )


@router.post("/batch", dependencies=[Depends(api_key_dep)])
async def upload_batch(
    files: List[UploadFile] = File(...),
    analysis_mode: str = Form("auto"),
    decision_policy: Optional[str] = Form("enterprise_balanced"),
) -> Dict[str, Any]:
    """Enterprise batch intake: enqueue up to 32 files and return job descriptors."""
    if not files:
        raise HTTPException(status_code=400, detail="at least one file is required")
    if len(files) > 32:
        raise HTTPException(status_code=400, detail="batch size exceeds 32 files limit")
    settings = settings_dep()
    storage = storage_dep()
    batch_id = f"batch-{uuid.uuid4().hex[:12]}"
    accepted: List[Dict[str, Any]] = []
    manifest_entries: List[Dict[str, Any]] = []
    rejected: List[Dict[str, str]] = []
    for f in files:
        try:
            resp = await _ingest_single_upload(
                f,
                auto_start=True,
                analysis_mode=analysis_mode,
                decision_policy=decision_policy,
                settings=settings,
                storage=storage,
            )
            dumped = resp.model_dump(mode="json")
            accepted.append(dumped)
            manifest_entries.append(
                {
                    "job_id": resp.job_id,
                    "filename": resp.filename,
                    "modality": resp.modality.value,
                    "size_bytes": resp.media.size_bytes if resp.media else 0,
                    "sha256": resp.media.sha256 if resp.media else "",
                }
            )
        except HTTPException as exc:
            rejected.append({"filename": f.filename or "unknown", "error": str(exc.detail)})

    if manifest_entries:
        import json
        import time

        batch_dir = settings.result_dir / "batches"
        batch_dir.mkdir(parents=True, exist_ok=True)
        (batch_dir / f"{batch_id}.json").write_text(
            json.dumps(
                {
                    "batch_id": batch_id,
                    "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "analysis_mode": analysis_mode,
                    "decision_policy": decision_policy or "enterprise_balanced",
                    "entries": manifest_entries,
                    "skipped": rejected,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
    return {"batch_id": batch_id, "accepted": accepted, "rejected": rejected, "total": len(files)}
