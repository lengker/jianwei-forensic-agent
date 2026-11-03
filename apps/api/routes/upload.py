"""Upload endpoint: accepts media, creates a job and starts the analysis."""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Optional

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

ANALYSIS_MODES = {"forensics", "aigc"}


@router.post("", response_model=UploadResponse, dependencies=[Depends(api_key_dep)])
async def upload(
    file: UploadFile = File(...),
    auto_start: bool = True,
    analysis_mode: str = Form("forensics"),
) -> UploadResponse:
    settings = settings_dep()
    storage = storage_dep()

    # Sanitize: reject path separators outright (silently renaming the exhibit
# would break the chain of custody), then drop control chars.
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
    if mode == "aigc" and modality not in (Modality.IMAGE, Modality.VIDEO, Modality.AV):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="AIGC generation detection currently supports image/video only",
        )
    media.extra["analysis_mode"] = mode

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
        status=JobStatus.PENDING if auto_start else JobStatus.PENDING,
        modality=modality,
        filename=filename,
        media=media,
        analysis_mode=mode,
    )
