"""Retention: drop job directories that are older than the configured window.

``configs/runtime.yaml`` has always declared ``retention_days``; nothing ever
read it, so ``data/`` grew by one directory per upload forever. The purge runs
at API startup (and can be called from a cron/worker) and only ever removes
well-known job directories, one job at a time.
"""

from __future__ import annotations

import shutil
import time
from pathlib import Path
from typing import Dict, Iterable

from services.core.logging import get_logger

logger = get_logger(__name__)

JOB_PREFIX = "job-"


def _job_dirs(root: Path) -> Iterable[Path]:
    if not root.exists():
        return []
    return [p for p in root.iterdir() if p.is_dir() and p.name.startswith(JOB_PREFIX)]


def purge_expired(days: float, roots: Iterable[Path]) -> Dict[str, int]:
    """Remove job directories older than ``days``; return per-root counts."""
    removed: Dict[str, int] = {}
    if days <= 0:
        return removed
    cutoff = time.time() - days * 86400.0
    for root in roots:
        count = 0
        for path in _job_dirs(Path(root)):
            try:
                if path.stat().st_mtime >= cutoff:
                    continue
                shutil.rmtree(path, ignore_errors=True)
                count += 1
            except OSError as exc:  # pragma: no cover - filesystem dependent
                logger.warning("retention: cannot remove %s (%s)", path, exc)
        removed[str(root)] = count
        if count:
            logger.info("retention: removed %d expired job dirs from %s", count, root)
    return removed


def purge_from_settings() -> Dict[str, int]:
    """Convenience wrapper reading the configured retention window."""
    from services.core.config import get_settings

    settings = get_settings()
    days = float((settings.runtime or {}).get("retention_days", 7) or 0)
    return purge_expired(
        days,
        roots=[settings.upload_dir, settings.artifact_dir, settings.result_dir],
    )