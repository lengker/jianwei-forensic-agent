"""Train SpecCLIP AIGC Detector (`models/spec_clip/weights/spec_clip_best.pt`).

Trains `SpecCLIPHead` (Multi-layer CLIP ViT-L/14 intermediate + final embeddings
fused with 96-D 2D-FFT radial/azimuthal spectrum & multi-scale NPR residual features)
on the strictly SHA-256-disjoint `eval/manifests/train_aigc.jsonl` corpus, with
online JPEG Q50-Q95 & resize compression perturbations so the detector stays
accurate on both clean and social-recompressed synthetic images.

Validation is performed strictly on `genimage_tiny#holdout` (never `test`).
"""
from __future__ import annotations

import copy
import io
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
from PIL import Image
from torch.utils.data import DataLoader, Dataset, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.metrics import summarize_binary  # noqa: E402
from services.image_forensics.spec_clip_adapter import (  # noqa: E402
    SpecCLIPHead,
    extract_multilayer_clip_features,
    extract_spectral_npr_vector,
    get_shared_clip_vit_l14,
)


def _jpeg_augment(rgb: np.ndarray, q: int) -> np.ndarray:
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(q)])
    if not ok:
        return rgb
    dec = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return cv2.cvtColor(dec, cv2.COLOR_BGR2RGB) if dec is not None else rgb


class AIGCCropDataset(Dataset):
    def __init__(self, rows: List[Dict], augment: bool = False, seed: int = 42) -> None:
        self.rows = rows
        self.augment = augment
        self.seed = seed

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        row = self.rows[idx]
        p = ROOT / row["path"]
        with Image.open(p) as im:
            rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
        rng = random.Random(self.seed + idx * 7919)
        h, w = rgb.shape[:2]
        if min(h, w) < 224:
            sc = 224.0 / max(1, min(h, w))
            rgb = cv2.resize(rgb, (max(224, int(round(w * sc))), max(224, int(round(h * sc)))), interpolation=cv2.INTER_CUBIC)
            h, w = rgb.shape[:2]

        if self.augment:
            if rng.random() < 0.5:
                rgb = np.ascontiguousarray(rgb[:, ::-1, :])
            # Random crop vs resize view
            if rng.random() < 0.75:
                top = rng.randint(0, max(0, h - 224))
                left = rng.randint(0, max(0, w - 224))
                crop = rgb[top : top + 224, left : left + 224]
            else:
                crop = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_AREA)
            # Apply JPEG Q50-Q95 perturbation on 45% of views for compression invariance
            if rng.random() < 0.45:
                crop = _jpeg_augment(crop, rng.randint(50, 95))
        else:
            top = (h - 224) // 2
            left = (w - 224) // 2
            crop = rgb[top : top + 224, left : left + 224]

        t01 = torch.from_numpy(crop.astype(np.float32) / 255.0).permute(2, 0, 1)
        return t01, int(row["label"])


@torch.inference_mode()
def precompute_features(
    clip_model: any,
    rows: List[Dict],
    device: str,
    *,
    augment: bool,
    seed: int,
    batch_size: int = 48,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    ds = AIGCCropDataset(rows, augment=augment, seed=seed)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)
    mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=device).view(1, 3, 1, 1)

    clip_feats, spec_feats, labels = [], [], []
    for raw_01, y in dl:
        raw_01 = raw_01.to(device, non_blocking=True)
        clip_in = (raw_01 - mean) / std
        cf = extract_multilayer_clip_features(clip_model, clip_in)
        sf = extract_spectral_npr_vector(raw_01)
        clip_feats.append(cf.cpu())
        spec_feats.append(sf.cpu())
        labels.append(y.float())
    return torch.cat(clip_feats, dim=0), torch.cat(spec_feats, dim=0), torch.cat(labels, dim=0)


def main() -> None:
    t0 = time.time()
    torch.manual_seed(42)
    np.random.seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[SpecCLIP Train] device={device}")

    train_mf = ROOT / "eval" / "manifests" / "train_aigc.jsonl"
    train_rows = [json.loads(l) for l in train_mf.read_text(encoding="utf-8").splitlines() if l.strip()]

    eval_mf = ROOT / "eval" / "manifests" / "images_aigc.jsonl"
    holdout_rows = [
        json.loads(l)
        for l in eval_mf.read_text(encoding="utf-8").splitlines()
        if l.strip()
        and json.loads(l).get("source") == "genimage_tiny"
        and json.loads(l).get("split") == "holdout"
        and json.loads(l).get("subset") == "clean"
    ]
    print(f"  train_rows={len(train_rows)}, holdout_rows={len(holdout_rows)}")

    clip_model = get_shared_clip_vit_l14(device)
    print("  Extracting clean + augmented multi-layer CLIP & spectral features...")
    cf1, sf1, y1 = precompute_features(clip_model, train_rows, device, augment=False, seed=101)
    cf2, sf2, y2 = precompute_features(clip_model, train_rows, device, augment=True, seed=202)
    cf_tr = torch.cat([cf1, cf2], dim=0)
    sf_tr = torch.cat([sf1, sf2], dim=0)
    y_tr = torch.cat([y1, y2], dim=0)

    cf_val, sf_val, y_val = precompute_features(clip_model, holdout_rows, device, augment=False, seed=999)
    print(f"  Feature bank ready in {time.time() - t0:.1f}s: train={cf_tr.shape}, holdout={cf_val.shape}")

    head = SpecCLIPHead().to(device)
    ema_head = copy.deepcopy(head)
    optimizer = torch.optim.AdamW(head.parameters(), lr=8e-4, weight_decay=2e-3)
    epochs = 45
    tr_loader = DataLoader(TensorDataset(cf_tr, sf_tr, y_tr), batch_size=128, shuffle=True)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    best_auc = -1.0
    best_eer = 1.0
    best_state = None
    for epoch in range(1, epochs + 1):
        head.train()
        total_loss = 0.0
        for b_cf, b_sf, b_y in tr_loader:
            b_cf = b_cf.to(device)
            b_sf = b_sf.to(device)
            b_y = b_y.to(device)
            # Label smoothing 0.03 prevents overconfident outlier false alarms on real photos
            y_smooth = b_y * 0.94 + 0.03
            # Feature dropout noise for regularization
            if random.random() < 0.5:
                b_cf = b_cf + 0.015 * torch.randn_like(b_cf)
            logits = head(b_cf, b_sf).squeeze(-1)
            loss = nn.functional.binary_cross_entropy_with_logits(logits, y_smooth)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                for p_ema, p in zip(ema_head.parameters(), head.parameters()):
                    p_ema.data.mul_(0.96).add_(p.data, alpha=0.04)
            total_loss += float(loss.item()) * len(b_y)
        scheduler.step()

        if epoch % 5 == 0 or epoch == epochs:
            ema_head.eval()
            with torch.inference_mode():
                val_logits = ema_head(cf_val.to(device), sf_val.to(device)).squeeze(-1)
                val_probs = torch.sigmoid(val_logits).cpu().numpy().tolist()
            m = summarize_binary(y_val.int().tolist(), val_probs)
            auc = float(m["auc"])
            eer = float(m["eer"])
            print(f"  Epoch {epoch:02d}/{epochs} | loss={total_loss/len(y_tr):.4f} | holdout AUC={auc:.4f} EER={eer:.4f}")
            if auc > best_auc or (abs(auc - best_auc) < 1e-4 and eer < best_eer):
                best_auc = auc
                best_eer = eer
                best_state = copy.deepcopy(ema_head.state_dict())

    out_ckpt = ROOT / "models" / "spec_clip" / "weights" / "spec_clip_best.pt"
    out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": best_state,
            "holdout_auc": best_auc,
            "holdout_eer": best_eer,
            "train_samples": int(len(train_rows)),
            "provenance": "self-trained:genimage_train+modern_aigc_train",
        },
        out_ckpt,
    )
    print(f"[SpecCLIP Train DONE] saved -> {out_ckpt} (holdout AUC={best_auc:.4f}, EER={best_eer:.4f}, elapsed={time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
