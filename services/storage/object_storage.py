"""Filesystem-backed object storage for uploads and artifacts."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from services.core.config import get_settings
from services.core.logging import get_logger

logger = get_logger(__name__)


class ObjectStorage:
    """Simple local object storage with an S3-compatible fallback stub.

    The default backend keeps every artefact under ``data/`` so the platform
    runs fully offline. ``MinIOClient`` can be plugged in later by setting
    ``runtime.storage_backend = "s3"``.
    """

    def __init__(self) -> None:
        self.settings = get_settings()

    @property
    def root(self) -> Path:
        return self.settings.upload_dir.parent

    def upload_path(self, job_id: str, filename: str) -> Path:
        directory = self.settings.upload_dir / job_id
        directory.mkdir(parents=True, exist_ok=True)
        safe = Path(filename).name
        return directory / safe

    def artifact_dir(self, job_id: str) -> Path:
        directory = self.settings.artifact_dir / job_id
        directory.mkdir(parents=True, exist_ok=True)
        return directory

    def result_path(self, job_id: str, name: str = "result.json") -> Path:
        directory = self.settings.result_dir / job_id
        directory.mkdir(parents=True, exist_ok=True)
        return directory / name

    def artifact_uri(self, path: Path) -> str:
        """Public URI for an artefact.

        The path is expected to live under ``data/artifacts/<job_id>/``; the
        job segment is preserved so the static mount can serve it.
        """
        path = Path(path)
        try:
            job_id = path.parent.name
            return f"/artifacts/{job_id}/{path.name}"
        except Exception:  # pragma: no cover - defensive
            return f"/artifacts/{path.name}"

    def list_artifacts(self, job_id: str) -> List[Dict[str, Any]]:
        directory = self.settings.artifact_dir / job_id
        if not directory.exists():
            return []
        return [
            {
                "name": p.name,
                "size": p.stat().st_size,
                "uri": f"/artifacts/{job_id}/{p.name}",
            }
            for p in sorted(directory.iterdir())
            if p.is_file()
        ]

    def delete_job(self, job_id: str) -> None:
        for directory in (
            self.settings.upload_dir / job_id,
            self.settings.artifact_dir / job_id,
            self.settings.result_dir / job_id,
        ):
            if directory.exists():
                shutil.rmtree(directory, ignore_errors=True)


_storage: Optional[ObjectStorage] = None


def get_storage() -> ObjectStorage:
    global _storage
    if _storage is None:
        _storage = ObjectStorage()
    return _storage
