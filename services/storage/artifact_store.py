"""Artifact store: writes analysis artefacts and exposes them via HTTP."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

from services.core.logging import get_logger
from services.core.utils import artifact_uri
from services.storage.object_storage import get_storage

logger = get_logger(__name__)


class ArtifactStore:
    """Persists masks, heatmaps, plots and reports for a job."""

    def __init__(self, job_id: str) -> None:
        self.job_id = job_id
        self.storage = get_storage()
        self.directory = self.storage.artifact_dir(job_id)

    def save_bytes(self, name: str, payload: bytes) -> str:
        path = self.directory / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
        return artifact_uri(path)

    def save_text(self, name: str, text: str, encoding: str = "utf-8") -> str:
        path = self.directory / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding=encoding)
        return artifact_uri(path)

    def save_json(self, name: str, payload: Any) -> str:
        from services.core.utils import dumps

        return self.save_text(name, dumps(payload))

    def path_for(self, name: str) -> Path:
        return self.directory / name

    def exists(self, name: str) -> bool:
        return (self.directory / name).exists()

    def list(self) -> List[Dict[str, Any]]:
        return self.storage.list_artifacts(self.job_id)
