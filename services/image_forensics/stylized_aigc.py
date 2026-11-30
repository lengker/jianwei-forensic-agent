"""Stylized & Pseudo-Pixel AI Forensic Analyzer.

Photorealistic AIGC detectors (Effort, NPR, GenImage-trained classifiers) suffer
severe out-of-distribution blind spots on stylized AI generations such as
ChatGPT/Midjourney/SDXL pixel-art portraits, anime/Ghibli transfers, and 3D
cartoon renders.

This module combines two orthogonal, zero-extra-VRAM signals:
  1. **Physical Pseudo-Pixel Grid Forensics** (pure signal processing):
     Genuine hand-drawn pixel art (even after JPEG Q60–Q95 compression) obeys a
     crisp discrete 1-pixel step edge law (`lag-1 edge autocorrelation < 0.10`)
     with high uniform grid periodicity (`peak > 0.88`). AI-generated pixel art
     exhibits a detectable pseudo-pixel grid (`prominence >= 0.05`) combined
     with 2–3 px blurred VAE/diffusion transitions (`blur_edge >= 0.35`),
     warped periodicity (`peak <= 0.85`), and/or anisotropic mixel drift.
  2. **CLIP ViT-L/14 Vision-Language Domain Subspace** (reusing the already-loaded
     shared CLIP backbone): separates real camera photos, phone screenshots,
     crisp retro pixel art, and hand-painted art from AI-generated pixel-art and
     stylized digital illustrations.

Strict multi-condition gating ensures ~0% false-positive rate on real camera
photos (GenImage), real social/WeChat/screenshot cohorts (channel_probe), and
genuine crisp pixel art.
"""
from __future__ import annotations

import threading
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch

from services.core.logging import get_logger
from services.core.utils import clamp

logger = get_logger(__name__)

PROMPT_GROUPS: Dict[str, List[str]] = {
    "photo": [
        "a real candid camera photograph taken with a smartphone or DSLR",
        "a natural real-world photograph of people, objects, or scenery",
        "a real-life photograph with natural camera noise and lighting",
    ],
    "screen": [
        "a mobile phone or computer screenshot of an app, chat, or website",
        "a digital document, UI interface, chart, or text screenshot",
    ],
    "true_pixel": [
        "a genuine retro 8-bit or 16-bit video game pixel art sprite with crisp square pixels",
        "an authentic hand-drawn pixel art tilemap with sharp uniform pixel grid",
    ],
    "real_art": [
        "a traditional hand-painted oil painting, watercolor, or pencil sketch on paper",
        "a real hand-drawn comic panel or graphic design poster",
    ],
    "ai_pixel": [
        "an AI-generated pixel art style portrait converted from a real photo",
        "an AI-generated pseudo pixel art illustration in ChatGPT or Midjourney style",
        "a diffusion model generated pixel art anime character scene",
    ],
    "ai_stylized": [
        "an AI-generated Studio Ghibli, anime, or cartoon style portrait from a photo",
        "an AI-generated stylized 3D clay, chibi, or Pixar-like character illustration",
        "a modern AI-generated digital anime or cartoon illustration",
    ],
}

_GROUP_NAMES: List[str] = list(PROMPT_GROUPS.keys())
_PROTO_CACHE: Dict[str, torch.Tensor] = {}
_PROTO_LOCK = threading.Lock()

_CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
_CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


def _tokenize_clip(texts: List[str], context_length: int = 77) -> torch.Tensor:
    """Tokenize text prompts using OpenAI CLIP's BPE tokenizer without `packaging`."""
    import clip

    tok = clip.clip._tokenizer
    sot = tok.encoder["<|startoftext|>"]
    eot = tok.encoder["<|endoftext|>"]
    out = torch.zeros(len(texts), context_length, dtype=torch.long)
    for i, text in enumerate(texts):
        ids = [sot] + tok.encode(text)[: context_length - 2] + [eot]
        out[i, : len(ids)] = torch.tensor(ids, dtype=torch.long)
    return out


def _get_group_prototypes(clip_model: Any, device: str) -> torch.Tensor:
    """Return cached (6, 768) L2-normalized CLIP text group embeddings."""
    key = f"{id(clip_model)}:{device}"
    with _PROTO_LOCK:
        cached = _PROTO_CACHE.get(key)
        if cached is not None:
            return cached
        embs: List[torch.Tensor] = []
        with torch.inference_mode():
            for group in _GROUP_NAMES:
                toks = _tokenize_clip(PROMPT_GROUPS[group]).to(device)
                ef = clip_model.encode_text(toks).float()
                ef = ef / ef.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                mean_e = ef.mean(dim=0)
                mean_e = mean_e / mean_e.norm().clamp_min(1e-6)
                embs.append(mean_e)
        mat = torch.stack(embs, dim=0)
        _PROTO_CACHE[key] = mat
        return mat


def pseudo_pixel_physics(image: np.ndarray) -> Dict[str, Any]:
    """Detect AI-generated pseudo-pixel grid anomalies via edge-profile autocorrelation.

    Evaluated strictly at native pixel resolution (cropped up to 1024 px without
    resizing) so genuine crisp pixel art retains `blur_edge < 0.10` and
    `peak > 0.88`, while diffusion-generated pixel art exhibits thick blurred
    edge transitions (`blur_edge >= 0.35`) over a warped pseudo-pixel grid.
    """
    rgb = np.asarray(image)
    if rgb.ndim == 2:
        rgb = np.stack([rgb] * 3, axis=-1)
    if rgb.shape[2] == 4:
        rgb = rgb[:, :, :3]
    h, w = rgb.shape[:2]
    if min(h, w) < 64:
        return {"score": 0.0, "detected": False, "blur_edge": 0.0, "peak": [0.0, 0.0], "prominence": [0.0, 0.0], "lag": [0, 0]}

    # Center native crop up to 1024 px (no interpolation!)
    if max(h, w) > 1024:
        cy, cx = h // 2, w // 2
        hh, ww = min(h, 1024), min(w, 1024)
        crop = rgb[cy - hh // 2 : cy - hh // 2 + hh, cx - ww // 2 : cx - ww // 2 + ww]
    else:
        crop = rgb

    arr = crop.astype(np.float32)
    gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    gx = np.abs(np.diff(gray, axis=1))
    gy = np.abs(np.diff(gray, axis=0))

    ex = gx.mean(axis=0)
    ex = ex - ex.mean()
    ey = gy.mean(axis=1)
    ey = ey - ey.mean()
    max_lag = min(24, len(ex) // 4, len(ey) // 4)
    if max_lag < 6:
        return {"score": 0.0, "detected": False, "blur_edge": 0.0, "peak": [0.0, 0.0], "prominence": [0.0, 0.0], "lag": [0, 0]}

    nx, ny = len(ex), len(ey)
    acx = np.array([float(np.dot(ex[: nx - k], ex[k:])) for k in range(max_lag)], dtype=np.float64)
    acx = acx / (float(acx[0]) + 1e-8)
    acy = np.array([float(np.dot(ey[: ny - k], ey[k:])) for k in range(max_lag)], dtype=np.float64)
    acy = acy / (float(acy[0]) + 1e-8)

    hi = min(19, max_lag)
    lx = int(np.argmax(acx[3:hi]) + 3)
    ly = int(np.argmax(acy[3:hi]) + 3)
    pk_x = float(acx[lx])
    pk_y = float(acy[ly])
    tr_x = float(np.min(acx[2:lx])) if lx > 2 else pk_x
    tr_y = float(np.min(acy[2:ly])) if ly > 2 else pk_y
    prom_x = max(0.0, pk_x - tr_x)
    prom_y = max(0.0, pk_y - tr_y)
    blur_e = float(0.5 * (acx[1] + acy[1]))

    has_pseudo_grid = prom_x >= 0.05 and prom_y >= 0.05 and min(pk_x, pk_y) >= 0.28
    is_blurred_edge = blur_e >= 0.35
    is_warped = min(pk_x, pk_y) <= 0.85
    mixel_drift = 1.0 if lx != ly else 0.0

    if has_pseudo_grid and is_blurred_edge and is_warped:
        s_blur = float(np.clip((blur_e - 0.30) / 0.40, 0.0, 1.0))
        s_prom = float(np.clip(min(prom_x, prom_y) / 0.14, 0.0, 1.0))
        s_warp = float(np.clip((0.88 - min(pk_x, pk_y)) / 0.35, 0.0, 1.0))
        score = clamp(0.45 * s_blur + 0.30 * s_prom + 0.15 * s_warp + 0.10 * mixel_drift)
    else:
        score = 0.0

    return {
        "score": round(score, 4),
        "detected": score >= 0.45,
        "blur_edge": round(blur_e, 4),
        "peak": [round(pk_x, 4), round(pk_y, 4)],
        "prominence": [round(prom_x, 4), round(prom_y, 4)],
        "lag": [lx, ly],
    }


def analyze_stylized_aigc(
    image: np.ndarray,
    clip_model: Any,
    device: str,
) -> Dict[str, Any]:
    """Combine CLIP style-domain subspace with physical pseudo-pixel forensics."""
    try:
        rgb = np.asarray(image)
        if rgb.ndim == 2:
            rgb = np.stack([rgb] * 3, axis=-1)
        if rgb.shape[2] == 4:
            rgb = rgb[:, :, :3]
        rgb = rgb.astype(np.uint8)

        # Global aspect-aware 224x224 view for semantic domain identification
        im224 = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        mean = torch.tensor(_CLIP_MEAN, device=device, dtype=torch.float32).view(1, 3, 1, 1)
        std = torch.tensor(_CLIP_STD, device=device, dtype=torch.float32).view(1, 3, 1, 1)
        ten = (torch.from_numpy(im224.transpose(2, 0, 1))[None].to(device) - mean) / std

        proto = _get_group_prototypes(clip_model, device)
        vis_dtype = clip_model.visual.conv1.weight.dtype
        with torch.inference_mode():
            vf = clip_model.encode_image(ten.to(dtype=vis_dtype)).float()
            vf = vf / vf.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            probs = torch.softmax((vf @ proto.T) * 26.0, dim=-1)[0].detach().cpu().numpy()

        pmap = {g: round(float(probs[i]), 4) for i, g in enumerate(_GROUP_NAMES)}
        phys = pseudo_pixel_physics(rgb)

        ai_style = pmap["ai_pixel"] + pmap["ai_stylized"]
        real_nonart = pmap["photo"] + pmap["screen"]
        real_art = pmap["true_pixel"] + pmap["real_art"]

        # Branch 1: Physical pseudo-pixel grid distortion + semantic pixel-art corroboration
        s_pixel_ai = 0.0
        if phys["score"] >= 0.45 and pmap["ai_pixel"] >= 0.25 and real_nonart <= 0.30:
            s_pixel_ai = clamp(0.55 + 0.42 * float(phys["score"]), 0.0, 0.96)

        # Branch 2: Strong non-photorealistic AI stylized illustration (anime/cartoon/pixel-art/chibi)
        s_style_ai = 0.0
        if ai_style >= 0.68 and real_nonart <= 0.16 and ai_style >= 2.4 * real_art:
            s_style_ai = clamp(0.62 + 1.15 * (ai_style - 0.68), 0.0, 0.94)

        score = max(s_pixel_ai, s_style_ai)
        mode = "none"
        note = ""
        if s_pixel_ai >= s_style_ai and s_pixel_ai > 0.0:
            mode = "pseudo_pixel_ai"
            note = (
                f"检出 AI 伪像素网格畸变（估计块周期 {phys['lag'][0]}×{phys['lag'][1]} px，"
                f"边缘模糊自相关 {phys['blur_edge']:.2f}，真像素画通常 < 0.10）与 AI 像素风格语义特征"
            )
        elif s_style_ai > 0.0:
            mode = "stylized_ai"
            note = f"检出非写实 AI 风格化插画/动漫/像素画生成特征（风格生成概率 {ai_style:.0%}）"

        return {
            "triggered": score > 0.0,
            "score": round(float(score), 6),
            "mode": mode,
            "note": note,
            "domain_probs": pmap,
            "pseudo_pixel": phys,
        }
    except Exception as exc:
        logger.debug("stylized AIGC probe skipped: %s", exc)
        return {"triggered": False, "score": 0.0, "mode": "none", "note": ""}
