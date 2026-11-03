"""The container is what the bytes say, not what the filename claims.

A 227 KB exhibit named ``b34f681b….jpg`` was actually a **GIF** (400×400, palette
mode). The platform silently treated it as a poorly-compressed JPEG: no
quantisation tables, ghost dip too weak, ``quality_estimate = -1`` → "编码史未知"
→ conservative sensitivity → ``inconclusive``. The verdict was defensible, but the
explanation was wrong, and nothing in the chain told the examiner that the file
is not a JPEG at all.

Now: the container is sniffed from the bytes, a suffix mismatch is surfaced as a
warning in the evidence chain, and palette containers get their own sensitivity
label instead of "encoding history unknown".
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from schemas.forensic_result import Modality, ToolResult
from services.media.media_inspector import read_metadata
from services.orchestrator.evidence_fusion import estimate_sensitivity, fuse


def _thresholds():
    from services.core.config import get_settings

    return get_settings().thresholds


@pytest.fixture()
def fake_jpg(tmp_path: Path) -> Path:
    """A GIF saved with a .jpg extension."""
    from PIL import Image

    path = tmp_path / "b34f681b39882f8767a9dcd61787d52b.jpg"
    image = Image.fromarray(np.zeros((64, 64, 3), dtype=np.uint8)).convert("P")
    image.save(str(path), format="GIF")
    return path


def test_container_is_sniffed_from_bytes(fake_jpg: Path):
    metadata = read_metadata(fake_jpg)
    assert metadata.container_format == "GIF"
    assert metadata.suffix_mismatch is True
    assert metadata.mime_type == "image/gif"
    assert "GIF" in metadata.format_note


def test_real_jpeg_is_not_flagged(tmp_path: Path, sample_image: Path):
    from PIL import Image

    from services.core.utils import imread
    import cv2

    path = tmp_path / "clean.jpg"
    Image.fromarray(cv2.cvtColor(imread(sample_image), cv2.COLOR_BGR2RGB)).save(
        str(path), format="JPEG", quality=90
    )
    metadata = read_metadata(path)
    assert metadata.container_format == "JPEG"
    assert metadata.suffix_mismatch is False


def test_palette_container_gets_its_own_sensitivity_label():
    profile = {
        "quality_estimate": -1.0,
        "container_format": "GIF",
        "encode_generations": 0,
    }
    result = estimate_sensitivity(profile, {"image"}, _thresholds())
    assert result["expected_tpr"] <= 0.2  # still conservative
    assert "调色板" in result["band_label"]
    assert result["source"].startswith("conservative<palette")


def test_plain_jpeg_without_tables_still_reads_as_unknown():
    profile = {
        "quality_estimate": -1.0,
        "container_format": "JPEG",
        "encode_generations": 0,
    }
    result = estimate_sensitivity(profile, {"image"}, _thresholds())
    assert result["band_label"] == "编码史未知"


def test_gif_upload_chain_reports_the_mismatch_in_the_evidence(fake_jpg: Path):
    from services.orchestrator.forensic_agent import ForensicAgent

    media = read_metadata(fake_jpg)
    result = ForensicAgent("job-gif", media, fake_jpg).run()
    titles = [item.title for item in result.evidence]
    assert any("容器格式与后缀不一致" in title for title in titles), titles
    mismatch = next(item for item in result.evidence if "容器格式与后缀不一致" in item.title)
    assert "GIF" in mismatch.description


def test_gif_job_cannot_claim_genuine():
    """Even with clean-looking operator scores, a palette container stays cautious."""
    conditioning = ToolResult(
        tool="compression",
        modality=Modality.IMAGE,
        status="ok",
        role="conditioning",
        reliability_score=0.4,
        backend="heuristic",
        metrics={"quality_estimate": -1.0, "container_format": "GIF"},
    )
    localisers = [
        ToolResult(tool="trufor", modality=Modality.IMAGE, status="ok",
                   fake_score=0.2, localization_score=0.2,
                   reliability_score=0.9, backend="native"),
        ToolResult(tool="mvssnet", modality=Modality.IMAGE, status="ok",
                   fake_score=0.2, localization_score=0.2,
                   reliability_score=0.9, backend="native"),
    ]
    fusion = fuse([conditioning, *localisers], planned=["compression", "trufor", "mvssnet"])
    assert fusion.verdict != "genuine"
    assert fusion.sensitivity.get("expected_tpr", 1.0) < 0.6