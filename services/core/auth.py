"""API-key authentication for the forensic platform.

Two gates are provided:

``require_api_key``
    A FastAPI dependency for the HTTP routes. It enforces the key when
    ``API_KEY`` is configured and stays open when it is not, so the
    platform still runs on a laptop without ceremony.

``verify_api_key``
    The same check for the WebSocket route, where the key arrives as a
    query parameter or a header because browsers cannot set headers on a
    WebSocket handshake.

Keys are compared with ``hmac.compare_digest`` so the check does not leak
the key through timing.
"""

from __future__ import annotations

import hmac
import os
from typing import Optional

from fastapi import Header, HTTPException, Query, WebSocket, status


def expected_api_key() -> Optional[str]:
    """Return the configured API key, or ``None`` when auth is disabled."""
    key = os.getenv("API_KEY", "").strip()
    return key or None


def api_key_is_enabled() -> bool:
    """Return True when an API key is configured."""
    return expected_api_key() is not None


def _matches(candidate: Optional[str], expected: Optional[str]) -> bool:
    if not expected:
        # No key configured: the platform is open (development mode).
        return True
    if not candidate:
        return False
    return hmac.compare_digest(candidate.strip(), expected)


def require_api_key(
    x_api_key: Optional[str] = Header(default=None),
    authorization: Optional[str] = Header(default=None),
) -> None:
    """FastAPI dependency enforcing the API key on HTTP routes.

    The key may be supplied either as the ``X-API-Key`` header or as a
    ``Bearer`` token in the ``Authorization`` header.
    """
    expected = expected_api_key()
    if not expected:
        return

    candidate = x_api_key
    if not candidate and authorization:
        scheme, _, token = authorization.partition(" ")
        if scheme.lower() == "bearer":
            candidate = token.strip()

    if not _matches(candidate, expected):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="invalid or missing X-API-Key header",
            headers={"WWW-Authenticate": "Bearer"},
        )


def verify_api_key(
    x_api_key: Optional[str] = Header(default=None),
    api_key: Optional[str] = Query(default=None),
) -> bool:
    """Check the key for a WebSocket handshake.

    Browsers cannot attach headers to a WebSocket handshake, so the key
    may also be passed as the ``api_key`` query parameter.

    This function is *not* used as a FastAPI dependency — it is called
    directly from the route — so the defaults are resolved by hand.
    """
    expected = expected_api_key()
    if not expected:
        return True

    header_value = x_api_key if isinstance(x_api_key, str) else None
    query_value = api_key if isinstance(api_key, str) else None

    if _matches(header_value, expected):
        return True
    if _matches(query_value, expected):
        return True
    return False


async def reject_unauthorized(websocket: WebSocket) -> None:
    """Close a WebSocket that failed the key check.

    The socket is closed before the handshake is accepted, so the client
    sees a failed connection rather than an empty stream.
    """
    await websocket.close(code=status.WS_1008_POLICY_VIOLATION, reason="invalid API key")
