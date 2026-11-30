"""Enterprise readiness & low-memory streaming tests."""
from __future__ import annotations

import io
from pathlib import Path

import cv2
import numpy as np
import torch
from fastapi.testclient import TestClient

from apps.api.main import app
from schemas.forensic_result import Modality, ToolResult
from services.core.memory_manager import get_memory_manager
from services.core.registry import registered_names
from services.orchestrator.evidence_fusion import fuse
from services.video_forensics.temporal_face_net import TemporalSequenceHead


def _tool(name: str, fake: float, modality: Modality = Modality.IMAGE, rel: float = 0.9) -> ToolResult:
    return ToolResult(
        tool=name,
        modality=modality,
        status="ok",
        backend="native",
        fake_score=fake,
        localization_score=fake,
        reliability_score=rel,
        confidence=fake * rel,
    )


def _cond_q(q: float) -> ToolResult:
    return ToolResult(
        tool="compression",
        modality=Modality.IMAGE,
        status="ok",
        role="conditioning",
        backend="heuristic",
        fake_score=0.0,
        reliability_score=0.8,
        metrics={"quality_estimate": q, "container_format": "JPEG", "encode_generations": 1},
    )


def test_video_temporal_head_and_registration() -> None:
    assert "video_temporal" in set(registered_names())
    head = TemporalSequenceHead()
    head.eval()
    dummy = torch.randn(2, 8, 1638)
    with torch.no_grad():
        logits = head(dummy)
    assert logits.shape == (2, 1)
    assert torch.isfinite(logits).all()


def test_enterprise_balanced_allows_high_conf_reencoded_genuine() -> None:
    # Under forensic_strict, a Q68 WeChat JPEG with unanimous clean scores is forced inconclusive.
    inputs = [_tool("trufor", 0.02), _tool("fasnet", 0.03), _tool("mvssnet", 0.02), _cond_q(68.0)]
    strict = fuse(inputs, planned=["trufor", "fasnet", "mvssnet", "compression"], decision_policy="forensic_strict")
    assert strict.verdict == "inconclusive"

    # Under enterprise_balanced, unanimous clean scores on Q68 pass automatically (`auto_pass`).
    ent = fuse(inputs, planned=["trufor", "fasnet", "mvssnet", "compression"], decision_policy="enterprise_balanced")
    assert ent.verdict == "genuine"
    triage = (ent.quality_profile or {}).get("enterprise_triage") or {}
    assert triage.get("enterprise_action") == "auto_pass"


def test_auto_mode_detects_orthogonal_aigc_without_tamper_cancellation() -> None:
    # Clean AI-generated image: local tamper ops say 0.02, AIGC ops say 0.96!
    inputs = [
        _tool("trufor", 0.02),
        _tool("fasnet", 0.03),
        _tool("spec_clip", 0.96),
        _tool("univfd", 0.94),
    ]
    res = fuse(
        inputs,
        planned=["trufor", "fasnet", "spec_clip", "univfd"],
        analysis_mode="auto",
        decision_policy="enterprise_balanced",
    )
    assert res.verdict == "manipulated"
    triage = (res.quality_profile or {}).get("enterprise_triage") or {}
    assert triage.get("enterprise_action") == "auto_reject"
    assert triage.get("threat_category") == "aigc_synthesis"


def test_system_resource_and_batch_csv_endpoints(monkeypatch) -> None:
    monkeypatch.setattr("apps.worker.job_runner.submit_job", lambda *a, **k: None)
    client = TestClient(app)
    r_sys = client.get("/system/resources")
    assert r_sys.status_code == 200
    snap = r_sys.json()
    assert "host_memory" in snap and "effective_profile" in snap

    r_prof = client.post("/system/resources/profile", json={"profile": "low_memory"})
    assert r_prof.status_code == 200
    assert r_prof.json()["effective_profile"] == "low_memory"
    # Restore auto
    get_memory_manager().set_profile("auto")

    r_unload = client.post("/system/models/unload")
    assert r_unload.status_code == 200
    assert "unloaded_models" in r_unload.json()

    # Batch upload 2 small synthetic images and export CSV
    img = np.full((96, 96, 3), 180, dtype=np.uint8)
    ok, enc = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    assert ok
    payload_bytes = enc.tobytes()
    files = [
        ("files", ("inv_a.jpg", io.BytesIO(payload_bytes), "image/jpeg")),
        ("files", ("inv_b.jpg", io.BytesIO(payload_bytes), "image/jpeg")),
    ]
    r_batch = client.post(
        "/upload/batch",
        files=files,
        data={"analysis_mode": "forensics", "decision_policy": "enterprise_balanced"},
    )
    assert r_batch.status_code == 200
    bdata = r_batch.json()
    assert bdata["total"] == 2
    batch_id = bdata["batch_id"]

    r_csv = client.get(f"/enterprise/batch/{batch_id}/export.csv")
    assert r_csv.status_code == 200
    assert "企业自动分流动作" in r_csv.content.decode("utf-8-sig")


def test_lone_aigc_outlier_suppressed_by_clean_majority() -> None:
    # Real phone/WeChat selfie scenario: 3 native AIGC detectors say clean (~0.01),
    # 1 detector has a false-alarm spike (0.85). Under enterprise_balanced,
    # 3-vs-1 majority suppresses the outlier cleanly into `genuine` (`auto_pass`).
    inputs = [
        _tool("spec_clip", 0.85),
        _tool("effort", 0.005),
        _tool("univfd", 0.05),
        _tool("npr", 0.01),
    ]
    res = fuse(
        inputs,
        planned=["spec_clip", "effort", "univfd", "npr"],
        analysis_mode="aigc",
        decision_policy="enterprise_balanced",
    )
    assert res.verdict == "genuine"
    assert res.authenticity_score >= 0.65


def test_auto_mode_cross_channel_corroboration_convicts_synthetic_cutout() -> None:
    # Synthetic CGI / AI-inpainted cutout where 1 AIGC detector + 1 tamper localizer
    # both fire strongly: cross-channel corroboration convicts decisively (`manipulated`)
    # instead of falling back to contradictory `inconclusive`!
    inputs = [
        _tool("spec_clip", 0.96),
        _tool("univfd", 0.25),
        _tool("npr", 0.02),
        _tool("trufor", 0.92),
        _tool("fasnet", 0.88),
    ]
    res = fuse(
        inputs,
        planned=["spec_clip", "univfd", "npr", "trufor", "fasnet"],
        analysis_mode="auto",
        decision_policy="enterprise_balanced",
    )
    assert res.verdict == "manipulated"
    triage = (res.quality_profile or {}).get("enterprise_triage") or {}
    assert triage.get("enterprise_action") == "auto_reject"


def test_stereo_audio_resampling_does_not_crash() -> None:
    from services.media.audio_extractor import _process

    stereo_44k = np.random.default_rng(42).normal(0, 0.1, size=(44100, 2)).astype(np.float32)
    mono_16k, sr = _process(stereo_44k, 44100, 16000, mono=True, offset=0.0, duration=None)
    assert sr == 16000
    assert mono_16k.ndim == 1
    assert abs(mono_16k.shape[0] - 16000) <= 2

    stereo_16k, sr2 = _process(stereo_44k, 44100, 16000, mono=False, offset=0.0, duration=None)
    assert sr2 == 16000
    assert stereo_16k.shape == (mono_16k.shape[0], 2)


def test_aigc_visual_artifacts_generated_when_artifact_dir_provided(tmp_path: Path) -> None:
    from services.image_forensics.spec_clip_adapter import _save_aigc_visuals_if_requested

    rgb = np.random.default_rng(7).integers(0, 255, size=(256, 256, 3), dtype=np.uint8)
    vis = _save_aigc_visuals_if_requested(
        rgb,
        0.92,
        {"artifact_dir": tmp_path, "stem": "test_spec_clip"},
        include_fft=True,
    )
    assert vis.get("mask_uri") and vis.get("heatmap_uri") and vis.get("overlay_uri")
    assert any(u.endswith("_fft2d.png") for u in vis.get("artifacts", []))
    assert (tmp_path / "test_spec_clip_overlay.png").exists()
    assert (tmp_path / "test_spec_clip_fft2d.png").exists()
