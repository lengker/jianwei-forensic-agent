"""API middleware: request id, timing and access logging."""

from __future__ import annotations

import time
import uuid

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response

from services.core.logging import get_logger

logger = get_logger("api.access")


class RequestContextMiddleware(BaseHTTPMiddleware):
    """Attach a request id and log the outcome of every request."""

    async def dispatch(self, request: Request, call_next) -> Response:
        request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]
        request.state.request_id = request_id
        started = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception:
            elapsed = (time.perf_counter() - started) * 1000
            logger.exception(
                "%s %s failed after %.1f ms", request.method, request.url.path, elapsed
            )
            raise
        elapsed = (time.perf_counter() - started) * 1000
        response.headers["X-Request-ID"] = request_id
        response.headers["X-Process-Time-Ms"] = f"{elapsed:.1f}"
        logger.info(
            "%s %s -> %s (%.1f ms)",
            request.method,
            request.url.path,
            response.status_code,
            elapsed,
        )
        return response


class BodySizeLimitMiddleware(BaseHTTPMiddleware):
    """Reject oversized uploads early with a clear error."""

    def __init__(self, app, max_bytes: int) -> None:
        super().__init__(app)
        self.max_bytes = max_bytes

    async def dispatch(self, request: Request, call_next) -> Response:
        length = request.headers.get("content-length")
        if length and length.isdigit() and int(length) > self.max_bytes:
            from starlette.responses import JSONResponse

            return JSONResponse(
                status_code=413,
                content={
                    "detail": "uploaded file exceeds the maximum allowed size",
                    "max_bytes": self.max_bytes,
                },
            )
        return await call_next(request)


_LOOPBACK_HOSTS = {"127.0.0.1", "::1", "localhost", "testclient"}


class LocalOnlyWhenUnsecuredMiddleware(BaseHTTPMiddleware):
    """Keep an unsecured deployment from being writable across the network.

    Evidence storage with no ``API_KEY`` is a laptop convenience; it must not
    also be an open door on ``0.0.0.0``. When no key is configured, mutating
    requests are accepted from loopback only.
    """

    MUTATING = {"POST", "PUT", "PATCH", "DELETE"}

    async def dispatch(self, request: Request, call_next) -> Response:
        from services.core.auth import api_key_is_enabled

        if (
            not api_key_is_enabled()
            and request.method in self.MUTATING
            and request.url.path not in ("/",)
        ):
            client = request.client.host if request.client else ""
            if client not in _LOOPBACK_HOSTS:
                from starlette.responses import JSONResponse

                logger.warning(
                    "rejected %s %s from %s: no API_KEY configured, remote writes disabled",
                    request.method,
                    request.url.path,
                    client,
                )
                return JSONResponse(
                    status_code=403,
                    content={
                        "detail": (
                            "本实例未配置 API_KEY，仅允许本机写入。"
                            "设置 API_KEY 后再对外开放。"
                        )
                    },
                )
        return await call_next(request)
