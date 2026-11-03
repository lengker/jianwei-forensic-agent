"""D1: integrity manifest digests."""

from __future__ import annotations

from pathlib import Path

from services.storage.manifest import (
    build_manifest,
    collect_input_entry,
    sha256_bytes,
    sha256_file,
    write_manifest,
)


def test_sha256_file_roundtrip(tmp_path: Path):
    p = tmp_path / "a.bin"
    p.write_bytes(b"hello-forensics")
    assert sha256_file(p) == sha256_bytes(b"hello-forensics")


def test_build_and_write_manifest(tmp_path: Path):
    src = tmp_path / "in.jpg"
    src.write_bytes(b"\xff\xd8fakejpeg")
    art = tmp_path / "out.png"
    art.write_bytes(b"png")
    man = build_manifest(
        job_id="job-test",
        inputs=[collect_input_entry(src)],
        operators=[{"tool": "trufor", "weight": 1.4}],
        artifacts=[{"path": str(art), "size": art.stat().st_size, "sha256": sha256_file(art)}],
    )
    assert man["manifest_digest"]
    assert man["inputs"][0]["sha256"]
    path = write_manifest(tmp_path / "job", man)
    assert path.exists()
    assert "config_sha256" in man
