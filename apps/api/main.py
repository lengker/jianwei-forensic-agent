"""FastAPI application entrypoint.

Run with::

    uvicorn apps.api.main:app --reload --port 8000
"""

from __future__ import annotations

import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fastapi import FastAPI  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402

from apps.api.middleware import (  # noqa: E402
    BodySizeLimitMiddleware,
    LocalOnlyWhenUnsecuredMiddleware,
    RequestContextMiddleware,
)
from apps.api.routes import analysis, enterprise, events, health, reports, upload  # noqa: E402
from services.core.config import get_settings  # noqa: E402
from services.core.logging import get_logger, setup_logging  # noqa: E402

setup_logging()
logger = get_logger("api")

settings = get_settings()
settings.ensure_dirs()

# Importing the catalog wires every model adapter into the registry.
from services.core.operator_catalog import register_all  # noqa: E402,F401


@asynccontextmanager
async def lifespan(_: FastAPI):
    try:
        from services.core.determinism import enable_deterministic_mode

        enable_deterministic_mode(0)
    except Exception as exc:  # pragma: no cover
        logger.warning("determinism init skipped: %s", exc)
    logger.info(
        "API ready — device=%s queue=%s models=%s",
        settings.device,
        "celery" if settings.use_queue else "inline",
        len(settings.models),
    )
    try:
        from services.storage.retention import purge_from_settings

        removed = purge_from_settings()
        if any(removed.values()):
            logger.info("retention purge: %s", removed)
    except Exception as exc:  # pragma: no cover - maintenance must not block startup
        logger.warning("retention purge skipped: %s", exc)
    if not os.getenv("API_KEY", "").strip():
        logger.warning(
            "API_KEY 未配置：写操作仅允许本机访问。对外提供服务前请配置 API_KEY。"
        )
        # D3: refuse non-loopback bind without API_KEY when HOST is public.
        host = (os.getenv("HOST") or "127.0.0.1").strip()
        if host not in ("127.0.0.1", "localhost", "::1"):
            raise RuntimeError(
                f"API_KEY required when binding HOST={host} (non-loopback)"
            )
    yield
    logger.info("API shutting down")

app = FastAPI(
    title="Forensic Agent Platform",
    description=(
        "多模态数字取证智能体平台：图像篡改定位、视频 Deepfake 检测、"
        "rPPG 生理信号取证、音频伪造检测，统一证据链与报告输出。"
    ),
    version="0.1.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.add_middleware(
    BodySizeLimitMiddleware,
    max_bytes=settings.max_upload_mb * 1024 * 1024,
)
app.add_middleware(LocalOnlyWhenUnsecuredMiddleware)
app.add_middleware(RequestContextMiddleware)

app.include_router(health.router)
app.include_router(upload.router)
app.include_router(analysis.router)
app.include_router(reports.router)
app.include_router(events.router)
app.include_router(enterprise.router)

# Serve analysis artefacts (masks, heatmaps, plots).
artifacts_root = settings.artifact_dir
artifacts_root.mkdir(parents=True, exist_ok=True)
app.mount("/artifacts", StaticFiles(directory=str(artifacts_root)), name="artifacts")


@app.get("/", include_in_schema=False)
async def root() -> dict:
    return {
        "name": "Forensic Agent Platform",
        "version": "0.1.0",
        "docs": "/docs",
        "endpoints": [
            "POST /upload",
            "GET /analysis/{job_id}",
            "GET /analysis/{job_id}/status",
            "WS  /analysis/{job_id}/events",
            "GET /report/{job_id}",
            "GET /health",
        ],
    }
