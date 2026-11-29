"""Regression tests for v2.0 models, provenance chain, face-ROI video CI, and ensemble masks."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

from schemas.forensic_result import Modality, ToolResult
from services.audio_forensics.lfcc_resnet import (
    LFCCAudioAdapter,
    LFCCPhaseResNet,
    extract_3ch_spec_phase,
)
from services.core.registry import get_adapter, registered_names
from services.core.utils import imread, imwrite
from services.image_forensics.compression_history import CompressionHistoryAdapter
from services.image_forensics.ensemble_mask import build_ensemble_localization
from services.image_forensics.fas_net import FASCompositeLoss, FASNet
from services.image_forensics.spec_clip_adapter import (
    SpecCLIPHead,
    extract_spectral_npr_vector,
)
from services.video_forensics.deepfakebench_adapter import DeepfakeBenchAdapter


def test_new_operators_registered_in_catalog() -> None:
    names = set(registered_names())
    assert {"fasnet", "spec_clip", "lfcc_audio"}.issubset(names)
    assert get_adapter("fasnet") is not None
    assert get_adapter("spec_clip") is not None
    assert get_adapter("lfcc_audio") is not None


def test_fasnet_forward_and_composite_loss() -> None:
    model = FASNet(pretrained_backbone=False, decoder_dim=64)
    model.eval()
    rgb = torch.rand(2, 3, 128, 128)
    with torch.no_grad():
        out = model(rgb)
    assert out["mask_logits"].shape == (2, 1, 128, 128)
    assert out["edge_logits"].shape == (2, 1, 128, 128)
    assert out["cls_logit"].shape == (2, 1)

    criterion = FASCompositeLoss()
    gt_mask = torch.zeros(2, 1, 128, 128)
    gt_mask[0, 0, 32:64, 32:64] = 1.0
    gt_label = torch.tensor([1.0, 0.0])
    loss, parts = criterion(out, gt_mask, gt_label)
    assert torch.isfinite(loss)
    assert set(parts.keys()) == {"bce", "dice", "edge", "cls", "total"}


def test_spec_clip_spectral_vector_and_head() -> None:
    rgb = torch.rand(3, 3, 224, 224)
    spec_vec = extract_spectral_npr_vector(rgb)
    assert spec_vec.shape == (3, 96)
    assert torch.isfinite(spec_vec).all()

    head = SpecCLIPHead()
    head.eval()
    clip_dummy = torch.randn(3, 3840)
    with torch.no_grad():
        logits = head(clip_dummy, spec_vec)
    assert logits.shape == (3, 1)
    assert torch.isfinite(logits).all()


def test_lfcc_phase_resnet_and_short_audio_guard() -> None:
    wav = torch.randn(2, 32000) * 0.1
    feat = extract_3ch_spec_phase(wav)
    assert feat.shape[0] == 2 and feat.shape[1] == 3 and feat.shape[2] == 256

    net = LFCCPhaseResNet()
    net.eval()
    with torch.no_grad():
        logits = net(wav)
    assert logits.shape == (2, 1)

    adapter = get_adapter("lfcc_audio")
    short_res = adapter.run({"samples": np.zeros(800, dtype=np.float32), "sample_rate": 16000})
    assert short_res.status == "inconclusive"


def test_provenance_chain_100pct_on_jpeg_png_webp(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    rgb = rng.integers(20, 235, size=(160, 160, 3), dtype=np.uint8)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    jpg_p = tmp_path / "cam.jpg"
    png_p = tmp_path / "lossless.png"
    webp_p = tmp_path / "social.webp"
    imwrite(jpg_p, bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
    imwrite(png_p, bgr)
    imwrite(webp_p, bgr, [int(cv2.IMWRITE_WEBP_QUALITY), 80])

    comp = CompressionHistoryAdapter()
    for p in (jpg_p, png_p, webp_p):
        loaded = cv2.cvtColor(imread(p), cv2.COLOR_BGR2RGB)
        res = comp.run({"image": loaded, "source_path": str(p)})
        m = res.metrics
        assert m.get("provenance_concluded") is True
        chain = m.get("provenance_chain")
        assert isinstance(chain, list) and len(chain) == 4
        assert m.get("encoder_signature")


def test_deepfakebench_face_roi_crop() -> None:
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    img[100:260, 220:380] = 200
    face_dict = [{"x": 220, "y": 100, "w": 160, "h": 160}]
    crop = DeepfakeBenchAdapter._crop_face_roi(img, face_dict, margin=1.30)
    assert crop.shape[0] == crop.shape[1]
    assert 190 <= crop.shape[0] <= 220
    assert crop.mean() > 80.0


def test_ensemble_localization_mask_fusion(tmp_path: Path) -> None:
    img = np.full((128, 128, 3), 120, dtype=np.uint8)
    m1 = np.zeros((128, 128), dtype=np.uint8)
    m2 = np.zeros((128, 128), dtype=np.uint8)
    m1[40:88, 40:88] = 230
    m2[44:90, 42:86] = 210
    p1 = tmp_path / "trufor_m.png"
    p2 = tmp_path / "mvss_m.png"
    imwrite(p1, m1)
    imwrite(p2, m2)

    r1 = ToolResult(tool="trufor", modality=Modality.IMAGE, status="ok", backend="native", fake_score=0.9, reliability_score=0.85, mask_uri=str(p1))
    r2 = ToolResult(tool="mvssnet", modality=Modality.IMAGE, status="ok", backend="native", fake_score=0.88, reliability_score=0.80, mask_uri=str(p2))
    info = build_ensemble_localization([r1, r2], img, tmp_path, stem="ens")
    assert info.get("mask_uri")
    assert info.get("overlay_uri")
    assert (tmp_path / "ens_mask.png").exists()
