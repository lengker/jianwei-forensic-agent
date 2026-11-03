"""Report export endpoints (JSON / HTML / PDF)."""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Query, status
from fastapi.responses import FileResponse, HTMLResponse, PlainTextResponse, Response

from apps.api.dependencies import api_key_dep, result_store_dep, validate_job_id
from services.core.logging import get_logger
from services.reporting.html_report import render as render_html
from services.reporting.json_report import to_json
from services.reporting.pdf_report import render as render_pdf
from services.reporting.report_builder import build_report
from services.storage.artifact_store import ArtifactStore

logger = get_logger(__name__)

router = APIRouter(prefix="/report", tags=["reports"])


@router.get("/{job_id}", dependencies=[Depends(api_key_dep)])
async def get_report_json(job_id: str) -> Response:
    validate_job_id(job_id)
    report = _load_report(job_id)
    return Response(
        content=to_json(report),
        media_type="application/json",
        headers={"Content-Disposition": f'attachment; filename="report-{job_id}.json"'},
    )


@router.get("/{job_id}/html", dependencies=[Depends(api_key_dep)])
async def get_report_html(job_id: str) -> HTMLResponse:
    validate_job_id(job_id)
    report = _load_report(job_id)
    return HTMLResponse(content=render_html(report))


@router.get("/{job_id}/pdf", dependencies=[Depends(api_key_dep)])
async def get_report_pdf(job_id: str, download: bool = Query(default=True)) -> Response:
    validate_job_id(job_id)
    report = _load_report(job_id)
    store = ArtifactStore(job_id)
    path = store.path_for(f"report-{job_id}.pdf")
    produced = render_pdf(report, path)
    if produced is None:
        raise HTTPException(
            status_code=status.HTTP_501_NOT_IMPLEMENTED,
            detail="PDF rendering requires reportlab (pip install reportlab)",
        )
    if download:
        return FileResponse(
            str(produced),
            media_type="application/pdf",
            filename=f"report-{job_id}.pdf",
        )
    return FileResponse(str(produced), media_type="application/pdf")


@router.get("/{job_id}/qr", dependencies=[Depends(api_key_dep)])
async def get_report_qr(job_id: str) -> Response:
    """Return a QR code (as SVG) linking to the report page."""
    validate_job_id(job_id)
    try:
        import io

        import qrcode
        import qrcode.image.svg

        url = f"{_base_url()}/analysis/{job_id}"
        image = qrcode.make(url, image_factory=qrcode.image.svg.SvgPathImage)
        buffer = io.BytesIO()
        image.save(buffer)
        return Response(content=buffer.getvalue(), media_type="image/svg+xml")
    except Exception as exc:
        logger.warning("qr generation failed: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_501_NOT_IMPLEMENTED,
            detail="QR generation requires the 'qrcode' package",
        )


def _load_report(job_id: str):
    store = result_store_dep()
    result = store.load(job_id)
    if result is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="unknown job_id")
    return build_report(result)


def _base_url() -> str:
    import os

    return os.getenv("PUBLIC_BASE_URL", "http://localhost:3000")
