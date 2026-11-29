"""Subject-Disjoint Fine-Tuning of DeepfakeBench Xception on Celeb-DF-v2 (`train` split).

Extracts 1.3x face-ROI crops from `eval/manifests/train_video_deepfake.jsonl`
(subjects id0..id23, strictly disjoint from dev id24..id37, test id38..id51,
and holdout id52..id59!) and fine-tunes the upper Xception blocks + classifier
with compression & color perturbations, validating strictly on `holdout`.

Saves `models/deepfakebench/training/weights/xception_celebdf_ft.pth`.
"""
from __future__ import annotations

import copy
import json
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.harness import load_manifest  # noqa: E402
from eval.metrics import summarize_binary  # noqa: E402
from services.face.detector import build_face_detector  # noqa: E402
from services.media.frame_sampler import FrameSampler  # noqa: E402
from services.video_forensics.deepfakebench_adapter import DeepfakeBenchAdapter  # noqa: E402


def extract_video_face_crops(video_path: Path, sampler: FrameSampler, detector: any, max_crops: int = 10) -> List[np.ndarray]:
    try:
        frames = sampler.sample(video_path)
    except Exception:
        return []
    if not frames:
        return []
    idxs = np.linspace(0, len(frames) - 1, min(max_crops, len(frames))).round().astype(int).tolist()
    crops = []
    last_faces = []
    for pos, i in enumerate(idxs):
        img = frames[i].image
        if pos % 2 == 0 or not last_faces:
            last_faces = detector.detect(img)
        crop = DeepfakeBenchAdapter._crop_face_roi(img, last_faces, margin=1.30)
        crop256 = cv2.resize(crop, (256, 256), interpolation=cv2.INTER_LINEAR)
        crops.append(crop256.astype(np.uint8))
    return crops


class VideoFaceCropDataset(Dataset):
    def __init__(self, samples: List[Tuple[np.ndarray, int]], augment: bool = True) -> None:
        self.samples = samples
        self.augment = augment

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        rgb, label = self.samples[idx]
        im = rgb.copy()
        if self.augment:
            if random.random() < 0.5:
                im = np.ascontiguousarray(im[:, ::-1, :])
            if random.random() < 0.4:
                bgr = cv2.cvtColor(im, cv2.COLOR_RGB2BGR)
                ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), random.randint(55, 92)])
                if ok:
                    dec = cv2.imdecode(buf, cv2.IMREAD_COLOR)
                    if dec is not None:
                        im = cv2.cvtColor(dec, cv2.COLOR_BGR2RGB)
            if random.random() < 0.3:
                alpha = random.uniform(0.88, 1.12)
                im = np.clip(im.astype(np.float32) * alpha, 0, 255).astype(np.uint8)
        arr = (im.astype(np.float32) / 255.0 - 0.5) / 0.5
        return torch.from_numpy(arr.transpose(2, 0, 1)), int(label)


@torch.inference_mode()
def evaluate_videos(model: nn.Module, video_crops: List[Tuple[List[np.ndarray], int]], device: str) -> Dict[str, float]:
    model.eval()
    v_scores, v_labels = [], []
    for crops, lbl in video_crops:
        if not crops:
            continue
        batch = np.stack([((c.astype(np.float32) / 255.0 - 0.5) / 0.5).transpose(2, 0, 1) for c in crops], axis=0)
        ten = torch.from_numpy(batch).float().to(device)
        out = model({"image": ten})
        probs = out["prob"].detach().float().cpu().numpy().reshape(-1)
        win = min(5, probs.size)
        seg = np.convolve(probs, np.ones(win) / win, mode="valid") if probs.size >= 3 else probs
        score = 0.65 * float(np.mean(seg)) + 0.35 * float(np.percentile(seg, 75))
        v_scores.append(score)
        v_labels.append(lbl)
    m = summarize_binary(v_labels, v_scores)
    return {
        "auc": 0.0 if m.get("auc") is None else float(m["auc"]),
        "eer": 1.0 if m.get("eer") is None else float(m["eer"]),
        "n": len(v_labels),
    }


def main() -> None:
    t0 = time.time()
    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[Video Deepfake Fine-Tune] device={device}")

    repo = ROOT / "models" / "deepfakebench"
    base_ckpt = repo / "training" / "weights" / "xception_best.pth"
    for entry in (str(repo / "training"), str(repo)):
        if entry not in sys.path:
            sys.path.insert(0, entry)

    model = DeepfakeBenchAdapter._build_model(repo, base_ckpt).to(device)
    sampler = FrameSampler(sample_fps=3.0, max_frames=20)
    detector = build_face_detector()

    train_mf = ROOT / "eval" / "manifests" / "train_video_deepfake.jsonl"
    eval_mf = ROOT / "eval" / "manifests" / "video_deepfake.jsonl"
    train_rows = [json.loads(l) for l in train_mf.read_text(encoding="utf-8").splitlines() if l.strip()]
    holdout_rows = load_manifest(eval_mf, split="holdout")

    print(f"  Extracting face crops from train ({len(train_rows)} videos) & holdout ({len(holdout_rows)} videos)...")
    train_samples: List[Tuple[np.ndarray, int]] = []
    for r in train_rows:
        crops = extract_video_face_crops(ROOT / r["path"], sampler, detector, max_crops=10)
        for c in crops:
            train_samples.append((c, int(r["label"])))

    holdout_videos: List[Tuple[List[np.ndarray], int]] = []
    for r in holdout_rows:
        crops = extract_video_face_crops(ROOT / r.path, sampler, detector, max_crops=16)
        if crops:
            holdout_videos.append((crops, int(r.label)))

    print(f"  Extracted {len(train_samples)} train face crops and {len(holdout_videos)} holdout videos in {time.time()-t0:.1f}s")
    base_m = evaluate_videos(model, holdout_videos, device)
    print(f"  Zero-shot FF++ Xception on Celeb-DF-v2 holdout: {base_m}")

    # Freeze early entry flow so low-level edge filters don't overfit; fine-tune middle/exit blocks + fc
    trainable_params = []
    for name, p in model.named_parameters():
        if any(k in name for k in ("conv1", "bn1", "conv2", "bn2", "block1", "block2", "block3")):
            p.requires_grad_(False)
        else:
            p.requires_grad_(True)
            trainable_params.append(p)

    ema_model = copy.deepcopy(model)
    optimizer = torch.optim.AdamW(trainable_params, lr=1.2e-4, weight_decay=2e-4)
    epochs = 8
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    tr_loader = DataLoader(VideoFaceCropDataset(train_samples, augment=True), batch_size=24, shuffle=True, drop_last=True)

    best_auc = base_m["auc"]
    best_m = base_m
    best_state = copy.deepcopy(model.state_dict())

    for epoch in range(1, epochs + 1):
        model.train()
        tot_loss = 0.0
        n_b = 0
        for imgs, y in tr_loader:
            imgs = imgs.to(device)
            y = y.to(device)
            out = model({"image": imgs, "label": y})
            logits = out["cls"]
            loss = nn.functional.cross_entropy(logits, y, label_smoothing=0.04)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, 1.5)
            optimizer.step()
            with torch.no_grad():
                for pe, p in zip(ema_model.parameters(), model.parameters()):
                    pe.data.mul_(0.94).add_(p.data, alpha=0.06)
                for be, b in zip(ema_model.buffers(), model.buffers()):
                    be.data.copy_(b.data)
            tot_loss += float(loss.item())
            n_b += 1
        scheduler.step()

        val_m = evaluate_videos(ema_model, holdout_videos, device)
        print(f"  Epoch {epoch}/{epochs} | loss={tot_loss/max(1,n_b):.4f} | Celeb-DF-v2 holdout: {val_m}")
        if val_m["auc"] > best_auc or (abs(val_m["auc"] - best_auc) < 1e-4 and val_m["eer"] < best_m["eer"]):
            best_auc = val_m["auc"]
            best_m = val_m
            best_state = copy.deepcopy(ema_model.state_dict())

    out_ckpt = repo / "training" / "weights" / "xception_celebdf_ft.pth"
    torch.save(best_state, out_ckpt)
    summary = {"baseline_holdout": base_m, "best_holdout": best_m, "checkpoint": str(out_ckpt), "elapsed_sec": round(time.time() - t0, 1)}
    (ROOT / "eval" / "reports" / "video_deepfake_training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[Video Deepfake Fine-Tune DONE] {summary}")


if __name__ == "__main__":
    main()
