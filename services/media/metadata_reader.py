"""Metadata reading helpers (thin wrapper over the media inspector)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

from schemas.forensic_result import MediaMetadata, Modality
from services.media.media_inspector import identify_modality, read_metadata


def probe(path: Path) -> MediaMetadata:
    """Read the metadata of a media file."""
    return read_metadata(Path(path))


def inspect(path: Path) -> Dict[str, Any]:
    """Return a plain-dictionary view of the metadata."""
    metadata = probe(path)
    return metadata.model_dump(mode="json")


def detect_modality(path: Path, content_type: str | None = None) -> Modality:
    return identify_modality(Path(path), content_type)
