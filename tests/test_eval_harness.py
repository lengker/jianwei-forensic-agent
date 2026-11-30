"""Smoke tests for the evaluation harness (no GPU / heavy weights)."""
from __future__ import annotations

from pathlib import Path

from eval.harness import ManifestRow, file_sha256, load_manifest, write_manifest
from eval.metrics import summarize_binary

ROOT = Path(__file__).resolve().parents[1]


def test_metrics_perfect_separation():
    y = [0, 0, 1, 1]
    s = [0.1, 0.2, 0.8, 0.9]
    m = summarize_binary(y, s)
    assert m["auc"] == 1.0
    assert m["ap"] == 1.0
    assert m["n_pos"] == 2


def test_metrics_handles_single_class():
    m = summarize_binary([0, 0, 0], [0.1, 0.2, 0.3])
    assert m["auc"] is None
    assert m["n"] == 3


def test_manifest_roundtrip(tmp_path):
    rows = [
        ManifestRow(
            path="apps/web/public/samples/sample_photo.jpg",
            label=0,
            source="local_smoke",
            split="dev",
            task="image_tamper",
        ),
        ManifestRow(
            path="apps/web/public/samples/sample_tampered.jpg",
            label=1,
            source="local_smoke",
            split="dev",
            task="image_tamper",
        ),
    ]
    path = tmp_path / "m.jsonl"
    assert write_manifest(path, rows) == 2
    loaded = load_manifest(path, split="dev")
    assert len(loaded) == 2
    assert loaded[0].label == 0
    assert loaded[1].resolve(ROOT).exists()


def test_smoke_manifests_exist_after_fetch():
    """fetch_eval_data must have been run (CI / local setup)."""
    import importlib.util

    tamper = ROOT / "eval" / "manifests" / "images_tamper.jsonl"
    aigc = ROOT / "eval" / "manifests" / "images_aigc.jsonl"
    if not tamper.exists() or tamper.stat().st_size == 0:
        spec = importlib.util.spec_from_file_location(
            "fetch_eval_data", ROOT / "scripts" / "fetch_eval_data.py"
        )
        mod = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        spec.loader.exec_module(mod)
        mod.build_local_smoke()
    assert tamper.exists() and tamper.stat().st_size > 0
    rows = load_manifest(tamper)
    assert any(r.label == 0 for r in rows)
    assert any(r.label == 1 for r in rows)
    has_eval_data = (ROOT / "eval" / "data").exists()
    has_eval_derived = (ROOT / "eval" / "derived").exists()
    for row in rows:
        rel_posix = row.path.replace("\\", "/")
        in_gitignored_data = rel_posix.startswith("eval/data/")
        in_gitignored_derived = rel_posix.startswith("eval/derived/")
        if (in_gitignored_data and has_eval_data) or (in_gitignored_derived and has_eval_derived) or (
            not in_gitignored_data and not in_gitignored_derived
        ):
            assert row.resolve(ROOT).exists()
        assert row.label in (0, 1)
    assert aigc.exists()


def test_file_sha256_stable():
    path = ROOT / "apps" / "web" / "public" / "samples" / "sample_photo.jpg"
    if not path.exists():
        path = ROOT / "data" / "samples" / "sample_photo.jpg"
    a = file_sha256(path)
    b = file_sha256(path)
    assert a == b and len(a) == 64
