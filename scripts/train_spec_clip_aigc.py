"""Train SpecCLIP v3 AIGC & CGI Detector (`models/spec_clip/weights/spec_clip_best.pt`).

Cross-domain real-world hardened training:
- Strictly SHA-256-disjoint training split ONLY (zero `test` split samples):
  1. `train_aigc.jsonl` (`genimage_train` + `modern_aigc_train` oversampled 3x for Flux/MJ/SDXL)
  2. `train_tamper_seg.jsonl`: 850 diverse `casia2_train` authentic camera photos (`label=0`) +
     262 `cocoglide_train` diffusion-synthesized images (`label=1`)
  3. `train_video_deepfake.jsonl`: 180 authentic human portrait frames from `celeb_df_v2` (`label=0`)
     to inoculate against false positives on phone selfies / portraits
  4. Procedural CGI / smooth 3D cutout renders (`label=1`, 180 samples) derived strictly from `train`
- Aspect-ratio-preserving crops (matching `SpecCLIPAdapter._prepare_crops`) + WeChat/social
  JPEG Q55-Q98, WebP Q75-Q95, and mild mobile ISP bilateral denoise augmentations.
"""
from __future__ import annotations

import copy
import json
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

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


def _jpeg_or_webp_augment(rgb: np.ndarray, rng: random.Random) -> np.ndarray:
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    if rng.random() < 0.20:
        q = rng.randint(72, 95)
        ok, buf = cv2.imencode(".webp", bgr, [int(cv2.IMWRITE_WEBP_QUALITY), int(q)])
    else:
        q = rng.randint(55, 98)
        ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(q)])
    if not ok:
        return rgb
    dec = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return cv2.cvtColor(dec, cv2.COLOR_BGR2RGB) if dec is not None else rgb


def _aspect_safe_resize_crop(rgb: np.ndarray, rng: random.Random, global_view: bool) -> np.ndarray:
    h, w = rgb.shape[:2]
    if min(h, w) < 224:
        sc = 224.0 / max(1, min(h, w))
        rgb = cv2.resize(
            rgb,
            (max(224, int(round(w * sc))), max(224, int(round(h * sc)))),
            interpolation=cv2.INTER_CUBIC,
        )
        h, w = rgb.shape[:2]

    if global_view and min(h, w) > 256:
        target_short = rng.randint(240, 288)
        sc = float(target_short) / float(min(h, w))
        gh = max(224, int(round(h * sc)))
        gw = max(224, int(round(w * sc)))
        rgb = cv2.resize(rgb, (gw, gh), interpolation=cv2.INTER_AREA)
        h, w = rgb.shape[:2]

    top = rng.randint(0, max(0, h - 224))
    left = rng.randint(0, max(0, w - 224))
    return rgb[top : top + 224, left : left + 224]


def _make_cgi_cutout_synthetic(rgb: np.ndarray, rng: random.Random) -> np.ndarray:
    """Synthesize smooth CGI/cartoon shading + matted cutout background strictly from train sample."""
    h, w = rgb.shape[:2]
    if min(h, w) > 384:
        sc = 320.0 / min(h, w)
        rgb = cv2.resize(rgb, (max(224, int(w * sc)), max(224, int(h * sc))), interpolation=cv2.INTER_AREA)
        h, w = rgb.shape[:2]
    # Repeated bilateral filtering strips sensor PRNU/CFA and creates smooth 3D-render-like gradients
    smooth = rgb.copy()
    for _ in range(3):
        smooth = cv2.bilateralFilter(smooth, d=9, sigmaColor=45, sigmaSpace=25)
    # Boost saturation slightly like 3D cartoon / synthetic render
    hsv = cv2.cvtColor(smooth, cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * rng.uniform(1.15, 1.45), 0, 255)
    smooth = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)
    if rng.random() < 0.65:
        # Matted cutout onto pure white / solid studio background
        yy, xx = np.ogrid[:h, :w]
        cy, cx = h * rng.uniform(0.45, 0.58), w * rng.uniform(0.42, 0.58)
        ry, rx = h * rng.uniform(0.34, 0.46), w * rng.uniform(0.32, 0.45)
        dist = np.sqrt(((yy - cy) / max(1.0, ry)) ** 2 + ((xx - cx) / max(1.0, rx)) ** 2)
        alpha = np.clip((1.05 - dist) * 14.0, 0.0, 1.0)[..., None]
        bg_val = 255.0 if rng.random() < 0.8 else float(rng.randint(235, 255))
        bg = np.full_like(smooth, bg_val, dtype=np.float32)
        comp = (smooth.astype(np.float32) * alpha + bg * (1.0 - alpha)).astype(np.uint8)
        return comp
    return smooth


class MemoryOrPathCropDataset(Dataset):
    def __init__(self, items: List[Dict[str, Any]], augment: bool = False, seed: int = 42) -> None:
        self.items = items
        self.augment = augment
        self.seed = seed

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        item = self.items[idx]
        rng = random.Random(self.seed + idx * 7919)
        if "rgb" in item:
            rgb = item["rgb"].copy()
        else:
            p = ROOT / item["path"]
            with Image.open(p) as im:
                rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)

        label = int(item["label"])
        if item.get("synth_cgi"):
            rgb = _make_cgi_cutout_synthetic(rgb, rng)
            label = 1

        if self.augment:
            if rng.random() < 0.5:
                rgb = np.ascontiguousarray(rgb[:, ::-1, :])
            # Mild mobile ISP denoise on 15% of authentic photos so front-camera selfies stay clean
            if label == 0 and rng.random() < 0.15:
                rgb = cv2.bilateralFilter(rgb, d=5, sigmaColor=16, sigmaSpace=12)
            # WeChat / social long-side resize (800-1440px) before crop on 35% of large images
            h, w = rgb.shape[:2]
            if max(h, w) > 960 and rng.random() < 0.35:
                target_long = rng.randint(800, 1360)
                sc = float(target_long) / float(max(h, w))
                rgb = cv2.resize(
                    rgb,
                    (max(224, int(round(w * sc))), max(224, int(round(h * sc)))),
                    interpolation=cv2.INTER_AREA,
                )
            crop = _aspect_safe_resize_crop(rgb, rng, global_view=(rng.random() < 0.45))
            if rng.random() < 0.55:
                crop = _jpeg_or_webp_augment(crop, rng)
        else:
            h, w = rgb.shape[:2]
            if min(h, w) < 224:
                sc = 224.0 / max(1, min(h, w))
                rgb = cv2.resize(
                    rgb,
                    (max(224, int(round(w * sc))), max(224, int(round(h * sc)))),
                    interpolation=cv2.INTER_CUBIC,
                )
                h, w = rgb.shape[:2]
            if item.get("eval_global") and min(h, w) > 256:
                sc = 256.0 / float(min(h, w))
                rgb = cv2.resize(
                    rgb,
                    (max(224, int(round(w * sc))), max(224, int(round(h * sc)))),
                    interpolation=cv2.INTER_AREA,
                )
                h, w = rgb.shape[:2]
            cy, cx = (h - 224) // 2, (w - 224) // 2
            crop = rgb[cy : cy + 224, cx : cx + 224]

        t01 = torch.from_numpy(crop.astype(np.float32) / 255.0).permute(2, 0, 1)
        return t01, label


@torch.inference_mode()
def precompute_features(
    clip_model: Any,
    items: List[Dict[str, Any]],
    device: str,
    *,
    augment: bool,
    seed: int,
    batch_size: int = 48,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    ds = MemoryOrPathCropDataset(items, augment=augment, seed=seed)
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


def _extract_real_portrait_frames(max_videos: int = 60, frames_per_video: int = 3) -> List[Dict[str, Any]]:
    mf = ROOT / "eval" / "manifests" / "train_video_deepfake.jsonl"
    if not mf.exists():
        return []
    rows = [json.loads(l) for l in mf.read_text(encoding="utf-8").splitlines() if l.strip()]
    real_vids = [r for r in rows if int(r.get("label", 1)) == 0][:max_videos]
    out: List[Dict[str, Any]] = []
    for r in real_vids:
        vp = ROOT / r["path"]
        if not vp.exists():
            continue
        cap = cv2.VideoCapture(str(vp))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if total <= 0:
            cap.release()
            continue
        idxs = np.linspace(0, max(0, total - 1), num=frames_per_video, dtype=int)
        for idx in idxs:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, bgr = cap.read()
            if ok and bgr is not None:
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                out.append({"rgb": rgb, "label": 0, "source": "celeb_real_portrait"})
        cap.release()
    return out


def main() -> None:
    t0 = time.time()
    rng = random.Random(42)
    torch.manual_seed(42)
    np.random.seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[SpecCLIP v3 Hardened Train] device={device}")

    # 1. Core AIGC train manifest (oversample modern_aigc_train 3x)
    train_mf = ROOT / "eval" / "manifests" / "train_aigc.jsonl"
    base_rows = [json.loads(l) for l in train_mf.read_text(encoding="utf-8").splitlines() if l.strip()]
    modern_rows = [r for r in base_rows if r.get("source") == "modern_aigc_train"]
    train_items: List[Dict[str, Any]] = list(base_rows) + modern_rows * 2

    # 2. Diverse real camera photos (CASIA2 train Au) + CocoGlide diffusion train positives
    seg_mf = ROOT / "eval" / "manifests" / "train_tamper_seg.jsonl"
    if seg_mf.exists():
        seg_rows = [json.loads(l) for l in seg_mf.read_text(encoding="utf-8").splitlines() if l.strip()]
        casia_real = [r for r in seg_rows if r.get("source") == "casia2_train" and int(r["label"]) == 0]
        rng.shuffle(casia_real)
        coco_fake = [r for r in seg_rows if r.get("source") == "cocoglide_train" and int(r["label"]) == 1]
        train_items.extend(casia_real[:850])
        train_items.extend(coco_fake)
        # Procedural CGI / 3D smooth render / white-background cutout positives from train real pool
        for r in casia_real[850:1030]:
            train_items.append({"path": r["path"], "label": 1, "synth_cgi": True, "source": "synth_cgi_train"})

    # 3. Authentic human portrait frames from train_video_deepfake (label=0)
    portrait_items = _extract_real_portrait_frames(max_videos=60, frames_per_video=3)
    train_items.extend(portrait_items)

    n_pos = sum(1 for x in train_items if int(x["label"]) == 1)
    n_neg = sum(1 for x in train_items if int(x["label"]) == 0)
    print(f"  Total hardened train pool: {len(train_items)} (pos={n_pos}, neg={n_neg}, portraits={len(portrait_items)})")

    # 4. Multi-domain holdout/dev validation (strictly zero `test` samples!)
    eval_mf = ROOT / "eval" / "manifests" / "images_aigc.jsonl"
    holdout_gen = [
        json.loads(l)
        for l in eval_mf.read_text(encoding="utf-8").splitlines()
        if l.strip()
        and json.loads(l).get("source") == "genimage_tiny"
        and json.loads(l).get("split") == "holdout"
        and json.loads(l).get("subset") == "clean"
    ]
    mod_mf = ROOT / "eval" / "manifests" / "modern_aigc.jsonl"
    dev_modern = [
        json.loads(l)
        for l in mod_mf.read_text(encoding="utf-8").splitlines()
        if l.strip() and json.loads(l).get("split") == "dev"
    ] if mod_mf.exists() else []

    tamper_mf = ROOT / "eval" / "manifests" / "eval_tamper_masks.jsonl"
    ood_real_holdout = [
        json.loads(l)
        for l in tamper_mf.read_text(encoding="utf-8").splitlines()
        if l.strip()
        and json.loads(l).get("split") == "holdout"
        and json.loads(l).get("subset") == "clean"
        and int(json.loads(l).get("label", 1)) == 0
    ]
    ood_real_global = [{**r, "eval_global": True} for r in ood_real_holdout[:140]]
    print(
        f"  Validation splits: genimage_holdout={len(holdout_gen)}, "
        f"modern_dev={len(dev_modern)}, ood_real_holdout={len(ood_real_holdout)}"
    )

    clip_model = get_shared_clip_vit_l14(device)
    print("  Extracting clean + social-augmented multi-layer CLIP & spectral features...")
    cf1, sf1, y1 = precompute_features(clip_model, train_items, device, augment=False, seed=101)
    cf2, sf2, y2 = precompute_features(train_items=train_items, clip_model=clip_model, device=device, augment=True, seed=202) if False else precompute_features(clip_model, train_items, device, augment=True, seed=202)
    cf_tr = torch.cat([cf1, cf2], dim=0)
    sf_tr = torch.cat([sf1, sf2], dim=0)
    y_tr = torch.cat([y1, y2], dim=0)

    cf_gen, sf_gen, y_gen = precompute_features(clip_model, holdout_gen, device, augment=False, seed=901)
    cf_mod, sf_mod, y_mod = precompute_features(clip_model, dev_modern, device, augment=False, seed=902)
    cf_ood, sf_ood, _ = precompute_features(clip_model, ood_real_global, device, augment=False, seed=903)
    print(f"  Feature bank ready in {time.time() - t0:.1f}s: train={cf_tr.shape}")

    head = SpecCLIPHead().to(device)
    ema_head = copy.deepcopy(head)
    optimizer = torch.optim.AdamW(head.parameters(), lr=7e-4, weight_decay=2.5e-3)
    epochs = 50
    tr_loader = DataLoader(TensorDataset(cf_tr, sf_tr, y_tr), batch_size=128, shuffle=True)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    # Slight positive weight balance so extra real negatives sharpen FPR without hurting recall
    pos_ratio = float((y_tr > 0.5).float().mean().item())
    neg_ratio = 1.0 - pos_ratio
    pos_weight = torch.tensor([neg_ratio / max(pos_ratio, 1e-4)], device=device)

    best_score = -1.0
    best_metrics: Dict[str, float] = {}
    best_state = None

    for epoch in range(1, epochs + 1):
        head.train()
        total_loss = 0.0
        for b_cf, b_sf, b_y in tr_loader:
            b_cf = b_cf.to(device)
            b_sf = b_sf.to(device)
            b_y = b_y.to(device)
            y_smooth = b_y * 0.95 + 0.025
            if random.random() < 0.5:
                b_cf = b_cf + 0.015 * torch.randn_like(b_cf)
            logits = head(b_cf, b_sf).squeeze(-1)
            loss = nn.functional.binary_cross_entropy_with_logits(
                logits, y_smooth, pos_weight=pos_weight
            )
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
                p_gen = torch.sigmoid(ema_head(cf_gen.to(device), sf_gen.to(device)).squeeze(-1)).cpu().numpy().tolist()
                p_mod = torch.sigmoid(ema_head(cf_mod.to(device), sf_mod.to(device)).squeeze(-1)).cpu().numpy().tolist()
                p_ood = torch.sigmoid(ema_head(cf_ood.to(device), sf_ood.to(device)).squeeze(-1)).cpu().numpy()

            m_gen = summarize_binary(y_gen.int().tolist(), p_gen)
            m_mod = summarize_binary(y_mod.int().tolist(), p_mod) if len(p_mod) else {"auc": 0.0, "eer": 1.0}
            ood_fpr50 = float(np.mean(p_ood >= 0.50))
            ood_mean = float(np.mean(p_ood))
            gen_auc = float(m_gen["auc"])
            gen_eer = float(m_gen["eer"])
            mod_auc = float(m_mod["auc"])
            # Composite objective: GenImage AUC + ModernAIGC AUC - OOD Real false positive penalty
            comp = 0.55 * gen_auc + 0.35 * mod_auc + 0.10 * (1.0 - ood_fpr50) - 0.15 * ood_mean
            print(
                f"  Epoch {epoch:02d}/{epochs} | loss={total_loss/len(y_tr):.4f} | "
                f"GenHoldout AUC={gen_auc:.4f} EER={gen_eer:.4f} | "
                f"ModernDev AUC={mod_auc:.4f} | OOD_Real FPR@0.5={ood_fpr50:.4f} mean={ood_mean:.4f}"
            )
            if comp > best_score:
                best_score = comp
                best_metrics = {
                    "holdout_auc": gen_auc,
                    "holdout_eer": gen_eer,
                    "modern_dev_auc": mod_auc,
                    "ood_real_fpr50": ood_fpr50,
                    "ood_real_mean": ood_mean,
                }
                best_state = copy.deepcopy(ema_head.state_dict())

    out_ckpt = ROOT / "models" / "spec_clip" / "weights" / "spec_clip_best.pt"
    out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": best_state,
            **best_metrics,
            "train_samples": int(len(train_items)),
            "provenance": "self-trained-v3:genimage+modern_aigc+casia_real+celeb_portraits+cocoglide+synth_cgi",
        },
        out_ckpt,
    )
    print(
        f"[SpecCLIP v3 Train DONE] saved -> {out_ckpt} "
        f"({best_metrics}, elapsed={time.time()-t0:.1f}s)"
    )


if __name__ == "__main__":
    main()
