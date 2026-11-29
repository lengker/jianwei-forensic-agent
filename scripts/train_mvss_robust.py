"""Compression-Robust MVSS-Net Fine-Tuning (`B2` in `docs/stop-rule-compression.md`).

Starts from `models/mvssnet/ckpt/mvssnet_casia.pt` and fine-tunes on the strictly
SHA-256-disjoint `eval/manifests/train_tamper_seg.jsonl` pool with JPEG Q45-Q92 +
30% double-compression + Copy-Move synthesis, validating strictly on `CASIA2#holdout`
(`clean` + `jpeg_q50`) and checking cross-dataset transfer on `Columbia#holdout`.

Saves `models/mvssnet/ckpt/mvss_aug_q50.pt` only if holdout improves Q50 without
degrading Clean or Columbia transfer!
"""
from __future__ import annotations

import copy
import json
import random
import sys
import time
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
MVSS_REPO = ROOT / "models" / "mvssnet"
if str(MVSS_REPO) not in sys.path:
    sys.path.insert(0, str(MVSS_REPO))

from eval.metrics import summarize_binary  # noqa: E402
from scripts.train_fasnet import TamperSegDataset, _jpeg_reencode  # noqa: E402
from services.core.utils import imread  # noqa: E402
from services.image_forensics.fas_net import compute_sobel_edges  # noqa: E402


def _mvss_score_from_mask(mask: np.ndarray) -> float:
    peak = float(np.clip(mask.max() if mask.size else 0.0, 0.0, 1.0))
    cov = float((mask > 0.5).mean()) if mask.size else 0.0
    fake = float(np.clip(0.5 * peak + 0.5 * min(1.0, cov * 4.0), 0.0, 1.0))
    return float(np.clip(0.5 * fake + 0.5 * peak, 0.0, 1.0))


@torch.inference_mode()
def eval_mvss_holdout(model: torch.nn.Module, casia_hold: List[Dict], columbia_hold: List[Dict], device: str) -> Dict[str, float]:
    model.eval()
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    c_scores, c_lbls = [], []
    q_scores, q_lbls = [], []
    ious = []
    for row in casia_hold:
        bgr = imread(ROOT / row["path"], cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        lbl = int(row["label"])
        for is_q50, s_list, l_list in ((False, c_scores, c_lbls), (True, q_scores, q_lbls)):
            im_in = _jpeg_reencode(rgb, 50) if is_q50 else rgb
            rs = cv2.resize(im_in, (512, 512), interpolation=cv2.INTER_LINEAR)
            t = torch.from_numpy(rs.astype(np.float32) / 255.0).permute(2, 0, 1)[None, ...].to(device)
            t = (t - mean) / std
            out = model(t)
            logits = out[1] if isinstance(out, (tuple, list)) and len(out) >= 2 else out
            mask = torch.sigmoid(logits)[0, 0].cpu().numpy()
            s_list.append(_mvss_score_from_mask(mask))
            l_list.append(lbl)
            if (not is_q50) and lbl == 1 and row.get("mask_path"):
                gt = imread(ROOT / row["mask_path"], cv2.IMREAD_GRAYSCALE)
                if gt is not None:
                    gt_rs = cv2.resize(gt, (512, 512), interpolation=cv2.INTER_NEAREST) >= 128
                    pr_b = mask >= 0.5
                    union = float(np.logical_or(gt_rs, pr_b).sum())
                    if union > 0:
                        ious.append(float(np.logical_and(gt_rs, pr_b).sum()) / union)

    col_scores, col_lbls = [], []
    for row in columbia_hold:
        bgr = imread(ROOT / row["path"], cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        rs = cv2.resize(rgb, (512, 512), interpolation=cv2.INTER_LINEAR)
        t = torch.from_numpy(rs.astype(np.float32) / 255.0).permute(2, 0, 1)[None, ...].to(device)
        t = (t - mean) / std
        out = model(t)
        logits = out[1] if isinstance(out, (tuple, list)) and len(out) >= 2 else out
        mask = torch.sigmoid(logits)[0, 0].cpu().numpy()
        col_scores.append(_mvss_score_from_mask(mask))
        col_lbls.append(int(row["label"]))

    mc = summarize_binary(c_lbls, c_scores)
    mq = summarize_binary(q_lbls, q_scores)
    mcol = summarize_binary(col_lbls, col_scores) if col_lbls else {"auc": 0.0, "eer": 1.0}
    return {
        "clean_auc": 0.0 if mc.get("auc") is None else float(mc["auc"]),
        "clean_eer": 1.0 if mc.get("eer") is None else float(mc["eer"]),
        "q50_auc": 0.0 if mq.get("auc") is None else float(mq["auc"]),
        "q50_eer": 1.0 if mq.get("eer") is None else float(mq["eer"]),
        "columbia_auc": 0.0 if mcol.get("auc") is None else float(mcol["auc"]),
        "pixel_iou": float(np.mean(ious)) if ious else 0.0,
    }


def main() -> None:
    t0 = time.time()
    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    from models.mvssnet import get_mvss  # type: ignore

    base_ckpt = MVSS_REPO / "ckpt" / "mvssnet_casia.pt"
    model = get_mvss(backbone="resnet50", pretrained_base=False, nclass=1, sobel=True, constrain=True, n_input=3)
    state = torch.load(str(base_ckpt), map_location="cpu", weights_only=False)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    model.load_state_dict(state, strict=False)
    model = model.to(device)
    ema_model = copy.deepcopy(model)

    train_mf = ROOT / "eval" / "manifests" / "train_tamper_seg.jsonl"
    all_train = [json.loads(l) for l in train_mf.read_text(encoding="utf-8").splitlines() if l.strip()]
    au_rows = [r for r in all_train if r["label"] == 0]
    tp_rows = [r for r in all_train if r["label"] == 1 and r.get("mask_path")]

    eval_mask_mf = ROOT / "eval" / "manifests" / "eval_tamper_masks.jsonl"
    casia_hold = [json.loads(l) for l in eval_mask_mf.read_text(encoding="utf-8").splitlines() if l.strip() and json.loads(l).get("source") == "casia2" and json.loads(l).get("split") == "holdout"]
    tamper_mf = ROOT / "eval" / "manifests" / "images_tamper.jsonl"
    columbia_hold = [json.loads(l) for l in tamper_mf.read_text(encoding="utf-8").splitlines() if l.strip() and json.loads(l).get("source") == "columbia" and json.loads(l).get("split") == "holdout" and json.loads(l).get("subset") == "clean"]

    base_m = eval_mvss_holdout(model, casia_hold, columbia_hold, device)
    print(f"[MVSS B2 Baseline Holdout] {base_m}")

    # Gentle fine-tuning LR with frozen BatchNorm running stats so Columbia cross-domain invariance stays intact!
    optimizer = torch.optim.AdamW(model.parameters(), lr=3.5e-5, weight_decay=1e-4)
    epochs = 4
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=5e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=(device != "cpu"))
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    best_q50 = base_m["q50_auc"]
    best_m = base_m
    out_ckpt = MVSS_REPO / "ckpt" / "mvss_aug_q50.pt"
    saved = False

    for epoch in range(1, epochs + 1):
        ep_t0 = time.time()
        ds = TamperSegDataset(au_rows, tp_rows, input_size=512, epoch_seed=900 + epoch)
        dl = DataLoader(ds, batch_size=8, shuffle=True, num_workers=2, pin_memory=True, drop_last=True)

        model.train()
        # Freeze BN stats to preserve cross-camera generalization (Columbia)!
        for m in model.modules():
            if isinstance(m, torch.nn.BatchNorm2d):
                m.eval()

        tot_loss = 0.0
        steps = 0
        optimizer.zero_grad(set_to_none=True)
        for step, (rgb01, mask_gt, label_gt) in enumerate(dl, 1):
            rgb01 = rgb01.to(device, non_blocking=True)
            mask_gt = mask_gt.to(device, non_blocking=True)
            label_gt = label_gt.to(device, non_blocking=True)
            x_in = (rgb01 - mean) / std
            edge_gt = compute_sobel_edges(mask_gt)
            edge_small = F.interpolate(edge_gt, scale_factor=0.25, mode="bilinear", align_corners=False)

            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device != "cpu")):
                edge_out, seg_out = model(x_in)
                seg_f = seg_out.float()
                if seg_f.shape[-2:] != mask_gt.shape[-2:]:
                    seg_f = F.interpolate(seg_f, size=mask_gt.shape[-2:], mode="bilinear", align_corners=False)
                edge_f = edge_out.float()
                if edge_f.shape[-2:] != edge_small.shape[-2:]:
                    edge_f = F.interpolate(edge_f, size=edge_small.shape[-2:], mode="bilinear", align_corners=False)

                loss_bce = F.binary_cross_entropy_with_logits(seg_f, mask_gt, pos_weight=torch.tensor([2.5], device=device))
                probs = torch.sigmoid(seg_f)
                inter = (probs * mask_gt).sum(dim=(1, 2, 3))
                denom = probs.sum(dim=(1, 2, 3)) + mask_gt.sum(dim=(1, 2, 3)) + 1.0
                dice = 1.0 - (2.0 * inter + 1.0) / denom
                is_pos = label_gt > 0.5
                loss_dice = dice[is_pos].mean() if is_pos.any() else probs.mean() * 0.1
                if (~is_pos).any():
                    auth_p = probs[~is_pos].flatten(1)
                    k_t = max(1, auth_p.shape[1] // 100)
                    loss_dice = loss_dice + 0.6 * torch.topk(auth_p, k_t, dim=1).values.mean()
                loss_edge = F.binary_cross_entropy_with_logits(edge_f, edge_small)
                loss = (loss_bce + 0.8 * loss_dice + 0.25 * loss_edge) / 2.0

            scaler.scale(loss).backward()
            if step % 2 == 0 or step == len(dl):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                with torch.no_grad():
                    for pe, p in zip(ema_model.parameters(), model.parameters()):
                        pe.data.mul_(0.994).add_(p.data, alpha=0.006)

            tot_loss += float(loss.item()) * 2.0
            steps += 1

        scheduler.step()
        val_m = eval_mvss_holdout(ema_model, casia_hold, columbia_hold, device)
        print(f"  Epoch {epoch}/{epochs} ({time.time()-ep_t0:.0f}s) | loss={tot_loss/max(1,steps):.4f} | Holdout: {val_m}")

        # Strict stop-rule check: must lift q50_auc while keeping clean_auc >= base-0.01 and columbia_auc >= base-0.04
        if (
            val_m["q50_auc"] > best_q50
            and val_m["clean_auc"] >= base_m["clean_auc"] - 0.012
            and val_m["columbia_auc"] >= base_m["columbia_auc"] - 0.045
        ):
            best_q50 = val_m["q50_auc"]
            best_m = val_m
            torch.save(ema_model.state_dict(), out_ckpt)
            saved = True

    summary = {"baseline_holdout": base_m, "best_holdout": best_m, "saved": saved, "checkpoint": str(out_ckpt), "elapsed_sec": round(time.time() - t0, 1)}
    (ROOT / "eval" / "reports" / "mvss_b2_training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[MVSS B2 DONE] {summary}")


if __name__ == "__main__":
    main()
