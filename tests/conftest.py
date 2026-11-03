"""Shared pytest fixtures."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from services.core.config import get_settings  # noqa: E402
from services.core.logging import setup_logging  # noqa: E402

setup_logging()


@pytest.fixture(scope="session")
def settings():
    return get_settings()


@pytest.fixture(scope="session")
def samples_dir() -> Path:
    directory = ROOT / "data" / "samples"
    if not directory.exists():
        pytest.skip("sample media not generated; run `python scripts/make_samples.py`")
    return directory


@pytest.fixture(scope="session")
def sample_image(samples_dir: Path) -> Path:
    return samples_dir / "sample_photo.jpg"


@pytest.fixture(scope="session")
def sample_tampered_image(samples_dir: Path) -> Path:
    return samples_dir / "sample_tampered.jpg"


@pytest.fixture(scope="session")
def sample_video(samples_dir: Path) -> Path:
    return samples_dir / "sample_video.mp4"


@pytest.fixture(scope="session")
def sample_audio(samples_dir: Path) -> Path:
    return samples_dir / "sample_audio.wav"
