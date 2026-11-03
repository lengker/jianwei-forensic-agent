"""Append-only audit log (D4)."""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

from services.core.config import get_settings
from services.core.logging import get_logger

logger = get_logger(__name__)


def audit_path() -> Path:
    settings = get_settings()
    raw = os.getenv("AUDIT_LOG") or str(Path(settings.data_dir) / "audit.jsonl")
    return Path(raw)


def append_audit(event: str, **fields: Any) -> None:
    record: Dict[str, Any] = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "event": event,
        **fields,
    }
    path = audit_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def soft_delete_marker(job_dir: Path, reason: str = "") -> Path:
    """Write deleted_at marker without erasing artefacts (D4 soft-delete)."""
    marker = job_dir / "deleted_at"
    marker.write_text(
        json.dumps(
            {
                "deleted_at": datetime.now(timezone.utc).isoformat(),
                "reason": reason,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    append_audit("job_soft_delete", job_dir=str(job_dir), reason=reason)
    return marker
