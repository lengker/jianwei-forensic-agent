"""Result store: persists the final analysis result for a job."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

from schemas.forensic_result import ForensicResult
from services.core.logging import get_logger
from services.storage.object_storage import get_storage

logger = get_logger(__name__)


class ResultStore:
    """Saves / loads :class:`ForensicResult` objects as JSON on disk."""

    def __init__(self) -> None:
        self.storage = get_storage()

    def save(self, result: ForensicResult) -> Path:
        path = self.storage.result_path(result.job_id)
        path.write_text(
            json.dumps(result.model_dump(mode="json"), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return path

    def load(self, job_id: str) -> Optional[ForensicResult]:
        path = self.storage.result_path(job_id)
        if not path.exists():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return ForensicResult(**data)
        except Exception as exc:
            logger.warning("result_store: failed to load %s (%s)", job_id, exc)
            return None

    def exists(self, job_id: str) -> bool:
        return self.storage.result_path(job_id).exists()


_result_store: Optional[ResultStore] = None


def get_result_store() -> ResultStore:
    global _result_store
    if _result_store is None:
        _result_store = ResultStore()
    return _result_store
