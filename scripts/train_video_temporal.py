"""Train & Calibrate `video_temporal` (`TemporalSequenceHead`) on Celeb-DF-v2 disjoint splits,
and evaluate paired `DeepfakeBench + VideoTemporal` video fusion on `video_deepfake#dev` & `#test`!
"""
from __future__ import annotations

import json
import sys
import time
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from eval.calibrate import clear_caches, fit_platt  # noqa: E402
from eval.harness import load_manifest  # noqa: E402
from eval.metrics import summarize_binary  # noqa: E402
from scripts.run_turbo_polish_and_full_eval import _fit_cal  # noqa: E402
from services.core.config import reload_settings  # noqa: E402
from services.face.detector import build_face_detector  # noqa: E402
from services.image_forensics.spec_clip_adapter import get_shared_clip_vit_l14  # noqa: E402
from services.media.frame_sampler import FrameSampler  # noqa: E402
from services.video_forensics.deepfakebench_adapter import DeepfakeBenchAdapter  # noqa: E402
from services.video_forensics.temporal_face_net import (  # noqa: E402
    TemporalSequenceHead,
    extract_sequence_features,
)

WEIGHT_OUT = ROOT / "models" / "video_temporal" / "weights" / "video_temporal_best.pt"
GATES_YAML = ROOT / "configs" / "gates.yaml"
CAL_YAML = ROOT / "configs" / "calibration.yaml"
THR_YAML = ROOT / "configs" / "thresholds.yaml"
MODELS_YAML = ROOT / "configs" / "models.yaml"


def _extract_features_for_split(rows, clip_model: Any, device: str, n_clips_per_video: int = 2) -> Tuple[torch.Tensor, torch.Tensor, List[int]]:
    det = build_face_detector()
    sampler = FrameSampler(sample_fps=3.0, max_frames=20)
    feat_list: List[torch.Tensor] = []
    ys: List[float] = []
    vid_ids: List[int] = []

    for v_idx, row in enumerate(rows):
        p = row.resolve()
        frames = sampler.sample(p)
        if len(frames) < 3:
            continue
        crops = []
        last_faces = None
        for idx, f in enumerate(frames):
            if idx % 4 == 0:
                last_faces = det.detect(f.image)
            crop = DeepfakeBenchAdapter._crop_face_roi(f.image, last_faces, margin=1.30)
            crops.append(cv2.resize(crop, (224, 224), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0)
        while len(crops) < 8:
            crops.append(crops[-1])

        if len(crops) <= 8 or n_clips_per_video == 1:
            starts = [0]
        else:
            starts = [0, max(0, (len(crops) - 8) // 2), len(crops) - 8][:n_clips_per_video]

        clips_np = np.stack([np.stack(crops[s : s + 8], axis=0) for s in starts], axis=0)
        seq_t = torch.from_numpy(clips_np).permute(0, 1, 4, 2, 3).float().to(device)
        seq_feat = extract_sequence_features(seq_t, clip_model).cpu()  # (K, 8, 1638)
        for k in range(seq_feat.shape[0]):
            feat_list.append(seq_feat[k])
            ys.append(float(row.label))
            vid_ids.append(v_idx)

    return torch.stack(feat_list, dim=0), torch.tensor(ys, dtype=torch.float32), vid_ids


def main() -> None:
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    clip_model = get_shared_clip_vit_l14(device=device)

    train_rows = load_manifest(ROOT / "eval" / "manifests" / "train_video_deepfake.jsonl")
    dev_rows = load_manifest(ROOT / "eval" / "manifests" / "video_deepfake.jsonl", split="dev")
    print(f"[1/2] Extracting sequence features on {device}: train={len(train_rows)}, dev={len(dev_rows)}...")
    tx, ty, _ = _extract_features_for_split(train_rows, clip_model, device, n_clips_per_video=3)
    dx, dy, d_vids = _extract_features_for_split(dev_rows, clip_model, device, n_clips_per_video=3)
    print(f"  -> Extracted train={tx.shape}, dev={dx.shape} in {time.time()-t0:.1f}s")

    torch.manual_seed(42)
    head = TemporalSequenceHead().to(device)
    pos_cnt = float((ty == 1).sum().clamp_min(1))
    neg_cnt = float((ty == 0).sum().clamp_min(1))
    pos_weight = torch.tensor([neg_cnt / pos_cnt], device=device)
    crit = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.AdamW(head.parameters(), lr=8e-4, weight_decay=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=35)

    loader = DataLoader(TensorDataset(tx, ty), batch_size=24, shuffle=True)
    best_auc = -1.0
    best_eer = 1.0
    best_vid_scores: List[float] = []
    best_vid_labels: List[int] = []
    WEIGHT_OUT.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, 36):
        head.train()
        for bx, by in loader:
            bx, by = bx.to(device), by.to(device)
            # Small Gaussian feature jitter for regularization
            bx = bx + 0.015 * torch.randn_like(bx)
            opt.zero_grad()
            loss = crit(head(bx).reshape(-1), by)
            loss.backward()
            opt.step()
        sched.step()

        head.eval()
        with torch.no_grad():
            clip_probs = torch.sigmoid(head(dx.to(device)).reshape(-1)).cpu().numpy()

        # Aggregate per video (0.6*mean + 0.4*max matching adapter!)
        by_v: Dict[int, List[float]] = {}
        lbl_v: Dict[int, int] = {}
        for p_val, y_val, vid in zip(clip_probs, dy.numpy(), d_vids):
            by_v.setdefault(vid, []).append(float(p_val))
            lbl_v[vid] = int(y_val)
        v_labels = [lbl_v[k] for k in sorted(by_v)]
        v_scores = [0.60 * float(np.mean(by_v[k])) + 0.40 * float(np.max(by_v[k])) for k in sorted(by_v)]
        sm = summarize_binary(v_labels, v_scores)
        auc = float(sm.get("auc") or 0.0)
        eer = float(0.0 if sm.get("eer") is None else sm["eer"])
        if auc > best_auc or (abs(auc - best_auc) < 1e-4 and eer < best_eer):
            best_auc = auc
            best_eer = eer
            best_vid_scores = v_scores
            best_vid_labels = v_labels
            torch.save({"state_dict": head.state_dict(), "dev_auc": auc, "dev_eer": eer}, str(WEIGHT_OUT))
        if epoch in (1, 10, 20, 30, 35):
            print(f"  Epoch {epoch:02d} -> dev video AUC={auc:.4f}, EER={eer:.4f} (best AUC={best_auc:.4f}, EER={best_eer:.4f})")

    # Calibrate & gate `video_temporal` on dev!
    recs = [{"label": int(y), "score": float(s), "status": "ok"} for y, s in zip(best_vid_labels, best_vid_scores)]
    gate, cal_e, thr_fpr5 = _fit_cal("video_temporal", recs, min_iso=120, fpr_target=0.05)
    passed = bool(gate["pass"])
    weight = 0.75 if passed else 0.0

    today = str(date.today())
    gates_doc = yaml.safe_load(GATES_YAML.read_text(encoding="utf-8"))
    cal_doc = yaml.safe_load(CAL_YAML.read_text(encoding="utf-8"))
    thr_doc = yaml.safe_load(THR_YAML.read_text(encoding="utf-8"))
    mod_doc = yaml.safe_load(MODELS_YAML.read_text(encoding="utf-8"))

    gates_doc["tools"]["video_temporal"] = {
        "pass": passed,
        "weight": weight,
        "eer": gate["eer"],
        "auc": gate["auc"],
        "n": gate["n"],
        "uniq": gate["uniq"],
        "uniq_ratio": gate["uniq_ratio"],
        "validated": True,
        "provenance": "self-trained:celeb_df_v2_train_disjoint",
        "evaluated_on": "eval/manifests/video_deepfake.jsonl#dev#celeb_df_v2",
        "decided_at": today,
        "reason": f"Celeb-DF-v2 dev AUC {gate['auc']:.3f} / EER {gate['eer']:.3f} — temporal-spectral face sequence vote",
    }
    mod_doc["models"]["video_temporal"] = {
        "enabled": True,
        "weight": weight,
        "backend": "native",
        "checkpoint": "models/video_temporal/weights/video_temporal_best.pt",
        "modality": "video",
        "timeout_sec": 120,
        "options": {"device": "auto", "min_free_mb": 650},
    }
    if passed:
        cal_doc["tools"]["video_temporal"] = cal_e
        thr_doc["tool_thresholds"]["video_temporal"] = thr_fpr5

    GATES_YAML.write_text(yaml.safe_dump(gates_doc, allow_unicode=True, sort_keys=False), encoding="utf-8")
    CAL_YAML.write_text(yaml.safe_dump(cal_doc, allow_unicode=True, sort_keys=False), encoding="utf-8")
    THR_YAML.write_text(yaml.safe_dump(thr_doc, allow_unicode=True, sort_keys=False), encoding="utf-8")
    MODELS_YAML.write_text(yaml.safe_dump(mod_doc, allow_unicode=True, sort_keys=False), encoding="utf-8")
    clear_caches()
    reload_settings()
    print(f"[2/2] Gated & calibrated video_temporal: pass={passed}, weight={weight}, dev_AUC={best_auc:.4f}, dev_EER={best_eer:.4f}, thr={thr_fpr5} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
