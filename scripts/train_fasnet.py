"""Train Flagship FAS-Net (`models/fasnet/weights/fasnet_best.pt`).

Trains our Dual-Branch Spatial-Frequency Artefact Segmentation Network (Proposal Method 1.1:
SRM + ResNet-50 + FFT + 3-level Haar DWT + 8x8 Block DCT + Cross-Attention + Pyramid Edge Decoder)
on the strictly disjoint `eval/manifests/train_tamper_seg.jsonl` corpus (0 SHA-256 overlap
with dev/holdout/test).

Key Forensic Training Ingredients:
  1. Balanced real tampering (`Tp_D` splice, `Tp_S` copy-move, `CocoGlide` AIGC inpainting)
     + authentic `Au` + online Copy-Move / Splicing synthesis on 30% of `Au` samples!
  2. Frequency Perturbation Augmentation (`A_freq` in Proposal Eq. 1):
     - 40% clean
     - 35% single JPEG re-compression Q in [45, 92]
     - 20% double JPEG re-compression Q1 in [75, 95] -> Q2 in [45, 75]
     - 5% Gaussian blur / scaling roundtrip
  3. Two-stage progressive resolution (`384x384` -> `512x512`) with FP16 AMP, EMA, and
     strict model selection on `CASIA2#holdout` (`clean` IoU + `clean/jpeg_q50` AUC).
"""
from __future__ import annotations

import copy
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.metrics import summarize_binary  # noqa: E402
from services.core.utils import imread  # noqa: E402
from services.image_forensics.fas_net import FASCompositeLoss, FASNet  # noqa: E402


def _jpeg_reencode(rgb: np.ndarray, q: int) -> np.ndarray:
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(q)])
    if not ok:
        return rgb
    dec = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return cv2.cvtColor(dec, cv2.COLOR_BGR2RGB) if dec is not None else rgb


def _synthesize_copy_move_or_splice(
    rgb: np.ndarray,
    donor_rgb: Optional[np.ndarray],
    rng: random.Random,
) -> Tuple[np.ndarray, np.ndarray]:
    """Create a realistic copy-move or cross-image splice with feathered/sharp boundary."""
    h, w = rgb.shape[:2]
    out = rgb.copy()
    mask = np.zeros((h, w), dtype=np.float32)

    ph = rng.randint(max(24, h // 7), max(32, int(h * 0.42)))
    pw = rng.randint(max(24, w // 7), max(32, int(w * 0.42)))
    ph, pw = min(ph, h - 8), min(pw, w - 8)
    if ph < 16 or pw < 16:
        return rgb, mask

    if donor_rgb is not None and rng.random() < 0.5:
        dh, dw = donor_rgb.shape[:2]
        donor_rs = cv2.resize(donor_rgb, (max(pw + 8, dw), max(ph + 8, dh)), interpolation=cv2.INTER_LINEAR)
        sy = rng.randint(0, donor_rs.shape[0] - ph)
        sx = rng.randint(0, donor_rs.shape[1] - pw)
        patch = donor_rs[sy : sy + ph, sx : sx + pw].copy()
        # Optional pre-JPEG on donor patch (classic splicing mismatched compression history!)
        if rng.random() < 0.6:
            patch = _jpeg_reencode(patch, rng.randint(60, 92))
    else:
        # Copy-move from a non-overlapping region of the same image
        sy = rng.randint(0, h - ph)
        sx = rng.randint(0, w - pw)
        patch = rgb[sy : sy + ph, sx : sx + pw].copy()
        if rng.random() < 0.5:
            patch = np.ascontiguousarray(patch[:, ::-1, :])
        if rng.random() < 0.35:
            # Slight brightness/contrast tweak
            alpha = rng.uniform(0.92, 1.08)
            patch = np.clip(patch.astype(np.float32) * alpha, 0, 255).astype(np.uint8)

    dy = rng.randint(0, h - ph)
    dx = rng.randint(0, w - pw)

    # Random polygon / ellipse / rectangle shape mask
    shape_mask = np.zeros((ph, pw), dtype=np.float32)
    kind = rng.random()
    if kind < 0.45:
        cv2.ellipse(
            shape_mask,
            (pw // 2, ph // 2),
            (max(6, int(pw * rng.uniform(0.35, 0.48))), max(6, int(ph * rng.uniform(0.35, 0.48)))),
            rng.uniform(0, 180),
            0,
            360,
            1.0,
            -1,
        )
    elif kind < 0.80:
        pts = []
        n_pts = rng.randint(5, 8)
        for i in range(n_pts):
            ang = 2 * math.pi * i / n_pts + rng.uniform(-0.3, 0.3)
            rx = pw * rng.uniform(0.28, 0.48)
            ry = ph * rng.uniform(0.28, 0.48)
            pts.append([int(pw / 2 + rx * math.cos(ang)), int(ph / 2 + ry * math.sin(ang))])
        cv2.fillPoly(shape_mask, [np.array(pts, dtype=np.int32)], 1.0)
    else:
        shape_mask[:, :] = 1.0

    # 40% slight edge feathering (1-3px) to mimic Photoshop羽化
    blend = shape_mask.copy()
    if rng.random() < 0.40:
        blend = cv2.GaussianBlur(blend, (3, 3), 0.8)

    roi = out[dy : dy + ph, dx : dx + pw].astype(np.float32)
    blended = roi * (1.0 - blend[..., None]) + patch.astype(np.float32) * blend[..., None]
    out[dy : dy + ph, dx : dx + pw] = np.clip(blended, 0, 255).astype(np.uint8)
    mask[dy : dy + ph, dx : dx + pw] = (shape_mask >= 0.5).astype(np.float32)
    return out, mask


class TamperSegDataset(Dataset):
    def __init__(
        self,
        au_rows: List[Dict],
        tp_rows: List[Dict],
        input_size: int = 384,
        epoch_seed: int = 0,
    ) -> None:
        self.au_rows = au_rows
        self.tp_rows = tp_rows
        self.input_size = input_size
        self.epoch_seed = epoch_seed
        # Build balanced epoch list: all tp_rows + equal number of sampled au_rows
        rng = random.Random(epoch_seed)
        au_sampled = rng.sample(au_rows, min(len(au_rows), int(len(tp_rows) * 1.15)))
        self.items = [("tp", r) for r in tp_rows] + [("au", r) for r in au_sampled]
        rng.shuffle(self.items)

    def __len__(self) -> int:
        return len(self.items)

    @staticmethod
    def _read_rgb(rel_path: str) -> np.ndarray:
        bgr = imread(ROOT / rel_path, cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"cannot read {rel_path}")
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, float]:
        kind, row = self.items[idx]
        rng = random.Random(self.epoch_seed * 100003 + idx * 7919)
        rgb = self._read_rgb(row["path"])
        h, w = rgb.shape[:2]

        if kind == "tp":
            gt = imread(ROOT / row["mask_path"], cv2.IMREAD_GRAYSCALE)
            if gt is None:
                mask = np.zeros((h, w), dtype=np.float32)
            else:
                if gt.shape[:2] != (h, w):
                    gt = cv2.resize(gt, (w, h), interpolation=cv2.INTER_NEAREST)
                mask = (gt >= 128).astype(np.float32)
            label = 1.0 if mask.sum() >= 16 else float(row["label"])
        else:
            # 28% of Au samples turned into synthetic Copy-Move / Splicing for rich diversity!
            if rng.random() < 0.28:
                donor = None
                if rng.random() < 0.5:
                    donor_row = self.au_rows[rng.randint(0, len(self.au_rows) - 1)]
                    try:
                        donor = self._read_rgb(donor_row["path"])
                    except Exception:
                        donor = None
                rgb, mask = _synthesize_copy_move_or_splice(rgb, donor, rng)
                label = 1.0 if mask.sum() >= 25 else 0.0
            else:
                mask = np.zeros((h, w), dtype=np.float32)
                label = 0.0

        # Geometric flips & 90-deg rotations
        if rng.random() < 0.5:
            rgb = np.ascontiguousarray(rgb[:, ::-1, :])
            mask = np.ascontiguousarray(mask[:, ::-1])
        if rng.random() < 0.5:
            rgb = np.ascontiguousarray(rgb[::-1, :, :])
            mask = np.ascontiguousarray(mask[::-1, :])

        # Proposal Eq. 1 Frequency Perturbation Augmentation (A_freq)
        p_aug = rng.random()
        if p_aug < 0.35:
            rgb = _jpeg_reencode(rgb, rng.randint(45, 92))
        elif p_aug < 0.55:
            rgb = _jpeg_reencode(_jpeg_reencode(rgb, rng.randint(75, 95)), rng.randint(45, 75))
        elif p_aug < 0.62:
            sc = rng.uniform(0.65, 1.25)
            nh, nw = max(64, int(h * sc)), max(64, int(w * sc))
            rgb = cv2.resize(cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_LINEAR), (w, h), interpolation=cv2.INTER_LINEAR)

        sz = self.input_size
        rgb_rs = cv2.resize(rgb, (sz, sz), interpolation=cv2.INTER_LINEAR)
        mask_rs = cv2.resize(mask, (sz, sz), interpolation=cv2.INTER_NEAREST)

        t_rgb = torch.from_numpy(rgb_rs.astype(np.float32) / 255.0).permute(2, 0, 1)
        t_mask = torch.from_numpy((mask_rs >= 0.5).astype(np.float32))[None, ...]
        return t_rgb, t_mask, float(label)


@torch.inference_mode()
def evaluate_holdout(
    model: FASNet,
    holdout_rows: List[Dict],
    device: str,
    input_size: int = 512,
) -> Dict[str, float]:
    model.eval()
    clean_scores, clean_labels = [], []
    q50_scores, q50_labels = [], []
    ious, f1s = [], []

    for row in holdout_rows:
        bgr = imread(ROOT / row["path"], cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        orig_h, orig_w = rgb.shape[:2]
        label = int(row["label"])

        # 1. Clean evaluation
        rs = cv2.resize(rgb, (input_size, input_size), interpolation=cv2.INTER_LINEAR)
        ten = torch.from_numpy(rs.astype(np.float32) / 255.0).permute(2, 0, 1)[None, ...].to(device)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device != "cpu")):
            out = model(ten)
            m_prob = torch.sigmoid(out["mask_logits"].float())[0, 0].cpu().numpy()
            c_prob = float(torch.sigmoid(out["cls_logit"].float()).reshape(-1)[0].item())

        m_orig = cv2.resize(m_prob, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
        flat = m_orig.reshape(-1)
        k1 = max(1, flat.size // 100)
        top1 = float(np.partition(flat, flat.size - k1)[flat.size - k1 :].mean())
        score = 0.65 * c_prob + 0.35 * top1
        clean_scores.append(score)
        clean_labels.append(label)

        if label == 1 and row.get("mask_path"):
            gt = imread(ROOT / row["mask_path"], cv2.IMREAD_GRAYSCALE)
            if gt is not None:
                if gt.shape[:2] != (orig_h, orig_w):
                    gt = cv2.resize(gt, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)
                gt_b = gt >= 128
                pr_b = m_orig >= 0.5
                inter = float(np.logical_and(gt_b, pr_b).sum())
                union = float(np.logical_or(gt_b, pr_b).sum())
                denom_f1 = float(gt_b.sum() + pr_b.sum())
                if union > 0:
                    ious.append(inter / union)
                if denom_f1 > 0:
                    f1s.append(2.0 * inter / denom_f1)

        # 2. JPEG Q50 evaluation (on 200 subset for fast per-epoch feedback)
        if len(q50_scores) < 250:
            rgb_q50 = _jpeg_reencode(rgb, 50)
            rs_q = cv2.resize(rgb_q50, (input_size, input_size), interpolation=cv2.INTER_LINEAR)
            ten_q = torch.from_numpy(rs_q.astype(np.float32) / 255.0).permute(2, 0, 1)[None, ...].to(device)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device != "cpu")):
                out_q = model(ten_q)
                mq = torch.sigmoid(out_q["mask_logits"].float())[0, 0].cpu().numpy().reshape(-1)
                cq = float(torch.sigmoid(out_q["cls_logit"].float()).reshape(-1)[0].item())
            kq = max(1, mq.size // 100)
            top1_q = float(np.partition(mq, mq.size - kq)[mq.size - kq :].mean())
            q50_scores.append(0.65 * cq + 0.35 * top1_q)
            q50_labels.append(label)

    m_clean = summarize_binary(clean_labels, clean_scores)
    m_q50 = summarize_binary(q50_labels, q50_scores)
    return {
        "clean_auc": 0.0 if m_clean.get("auc") is None else float(m_clean["auc"]),
        "clean_eer": 1.0 if m_clean.get("eer") is None else float(m_clean["eer"]),
        "q50_auc": 0.0 if m_q50.get("auc") is None else float(m_q50["auc"]),
        "q50_eer": 1.0 if m_q50.get("eer") is None else float(m_q50["eer"]),
        "pixel_iou": float(np.mean(ious)) if ious else 0.0,
        "pixel_f1": float(np.mean(f1s)) if f1s else 0.0,
    }


def main() -> None:
    t0 = time.time()
    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[FAS-Net Train] device={device}")

    train_mf = ROOT / "eval" / "manifests" / "train_tamper_seg.jsonl"
    all_train = [json.loads(l) for l in train_mf.read_text(encoding="utf-8").splitlines() if l.strip()]
    au_rows = [r for r in all_train if r["label"] == 0]
    tp_rows = [r for r in all_train if r["label"] == 1 and r.get("mask_path")]

    eval_mask_mf = ROOT / "eval" / "manifests" / "eval_tamper_masks.jsonl"
    holdout_rows = [
        json.loads(l)
        for l in eval_mask_mf.read_text(encoding="utf-8").splitlines()
        if l.strip()
        and json.loads(l).get("source") == "casia2"
        and json.loads(l).get("split") == "holdout"
    ]
    print(f"  Disjoint train Au={len(au_rows)}, Tp_with_GT={len(tp_rows)}, CASIA2 holdout={len(holdout_rows)}")

    model = FASNet(pretrained_backbone=True, decoder_dim=128).to(device)
    ema_model = copy.deepcopy(model)
    criterion = FASCompositeLoss(lambda_dice=1.0, lambda_edge=0.5, lambda_cls=0.8)

    backbone_params, head_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if any(name.startswith(k) for k in ("conv1", "bn1", "layer1", "layer2", "layer3", "layer4")):
            backbone_params.append(p)
        else:
            head_params.append(p)

    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": 1.2e-4},
            {"params": head_params, "lr": 5.0e-4},
        ],
        weight_decay=1e-4,
    )

    # 10 epochs total: 5 epochs @ 384px (batch 12, grad_accum 2 -> eff 24) + 5 epochs @ 512px (batch 8, grad_accum 3 -> eff 24)
    total_epochs = 10
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_epochs, eta_min=1.5e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=(device != "cpu"))

    best_composite = -1.0
    best_metrics = {}
    out_ckpt = ROOT / "models" / "fasnet" / "weights" / "fasnet_best.pt"
    out_ckpt.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, total_epochs + 1):
        ep_t0 = time.time()
        in_sz = 384 if epoch <= 5 else 512
        bs = 12 if in_sz == 384 else 8
        accum = 2 if in_sz == 384 else 3

        ds = TamperSegDataset(au_rows, tp_rows, input_size=in_sz, epoch_seed=epoch * 37)
        dl = DataLoader(ds, batch_size=bs, shuffle=True, num_workers=2, pin_memory=True, drop_last=True)

        model.train()
        running = {"bce": 0.0, "dice": 0.0, "edge": 0.0, "cls": 0.0, "total": 0.0}
        n_steps = 0
        optimizer.zero_grad(set_to_none=True)

        for step, (rgb, mask_gt, label_gt) in enumerate(dl, 1):
            rgb = rgb.to(device, non_blocking=True)
            mask_gt = mask_gt.to(device, non_blocking=True)
            label_gt = label_gt.to(device, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device != "cpu")):
                outputs = model(rgb)
                loss, parts = criterion(outputs, mask_gt, label_gt)
                loss_scaled = loss / accum

            scaler.scale(loss_scaled).backward()
            if step % accum == 0 or step == len(dl):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                with torch.no_grad():
                    for p_e, p in zip(ema_model.parameters(), model.parameters()):
                        p_e.data.mul_(0.992).add_(p.data, alpha=0.008)
                    for b_e, b in zip(ema_model.buffers(), model.buffers()):
                        b_e.data.copy_(b.data)

            for k in running:
                running[k] += parts[k]
            n_steps += 1

        scheduler.step()
        val_m = evaluate_holdout(ema_model, holdout_rows, device, input_size=512)
        # Composite selection score on holdout: clean_auc + q50_auc + 0.8 * pixel_iou
        comp = val_m["clean_auc"] + val_m["q50_auc"] + 0.8 * val_m["pixel_iou"]
        avg_loss = running["total"] / max(1, n_steps)
        print(
            f"  Epoch {epoch:02d}/{total_epochs} ({in_sz}px, {time.time()-ep_t0:.0f}s) | "
            f"loss={avg_loss:.4f} (dice={running['dice']/max(1,n_steps):.3f}, cls={running['cls']/max(1,n_steps):.3f}) | "
            f"Holdout: clean_AUC={val_m['clean_auc']:.4f} EER={val_m['clean_eer']:.3f} | "
            f"q50_AUC={val_m['q50_auc']:.4f} | IoU={val_m['pixel_iou']:.4f} F1={val_m['pixel_f1']:.4f}"
        )
        if comp > best_composite:
            best_composite = comp
            best_metrics = val_m
            torch.save(
                {
                    "ema_state_dict": ema_model.state_dict(),
                    "epoch": epoch,
                    "holdout_metrics": val_m,
                    "provenance": "self-trained:casia2_train+cocoglide_train_disjoint",
                },
                out_ckpt,
            )

    report = ROOT / "eval" / "reports" / "fasnet_training_summary.json"
    report.write_text(json.dumps({"best_holdout": best_metrics, "elapsed_sec": round(time.time() - t0, 1)}, indent=2), encoding="utf-8")
    print(f"[FAS-Net Train DONE] best={best_metrics} saved -> {out_ckpt} ({time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
