"""SpecCLIP Adapter: Multi-Layer CLIP ViT-L/14 + 2D FFT Radial Spectrum + NPR Residual AIGC Detector.

Fuses high-level semantic invariance from intermediate & final ViT-L/14 representations
with frequency-domain upsampling artefacts (radial & azimuthal 2D FFT power spectrum +
multi-scale neighbouring pixel residual statistics). Shares the locally cached CLIP ViT-L/14
weights with UnivFD so host RAM / VRAM overhead is minimal.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from schemas.forensic_result import Modality
from services.core.adapters import ForensicModelAdapter
from services.core.logging import get_logger
from services.core.utils import clamp

logger = get_logger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_WEIGHT = PROJECT_ROOT / "models" / "spec_clip" / "weights" / "spec_clip_best.pt"
CLIP_CACHE = PROJECT_ROOT / ".cache" / "clip"

# Process-wide shared frozen CLIP ViT-L/14 instance to avoid loading 1.6 GB twice
_SHARED_CLIP_MODEL: Optional[Any] = None


def get_shared_clip_vit_l14(device: str = "cpu") -> Any:
    global _SHARED_CLIP_MODEL
    if _SHARED_CLIP_MODEL is None:
        import clip

        CLIP_CACHE.mkdir(parents=True, exist_ok=True)
        # Load directly onto target device (FP16 on CUDA = ~850 MB instead of 1.7 GB host RAM peak!)
        model, _ = clip.load("ViT-L/14", device=device, download_root=str(CLIP_CACHE))
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        _SHARED_CLIP_MODEL = model
    elif device != "cpu":
        _SHARED_CLIP_MODEL = _SHARED_CLIP_MODEL.to(device)
    return _SHARED_CLIP_MODEL


def release_shared_clip() -> None:
    global _SHARED_CLIP_MODEL
    _SHARED_CLIP_MODEL = None


def extract_spectral_npr_vector(rgb_batch_01: torch.Tensor) -> torch.Tensor:
    """Compute 96-D deterministic frequency + NPR + chroma-residual descriptor on GPU.

    Args:
        rgb_batch_01: float tensor in [0, 1] of shape (B, 3, H, W), H=W=224.
    Returns:
        (B, 96) float32 feature tensor.
    """
    x = rgb_batch_01.float()
    b, _, h, w = x.shape
    gray = 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]

    # 1. 2D FFT centered log-power radial profile (48 radial bins) + 16 azimuthal bins = 64 dims
    win1 = torch.hann_window(h, device=x.device).view(1, 1, h, 1)
    win2 = torch.hann_window(w, device=x.device).view(1, 1, 1, w)
    spec = torch.fft.fftshift(torch.fft.fft2((gray - gray.mean(dim=(2, 3), keepdim=True)) * win1 * win2), dim=(-2, -1))
    log_mag = torch.log1p(spec.abs()).squeeze(1)  # (B, H, W)

    yy = torch.linspace(-1.0, 1.0, steps=h, device=x.device).view(h, 1).expand(h, w)
    xx = torch.linspace(-1.0, 1.0, steps=w, device=x.device).view(1, w).expand(h, w)
    rad = torch.sqrt(xx * xx + yy * yy).clamp(0.0, 1.4142)
    ang = torch.atan2(yy, xx)  # [-pi, pi]

    radial_bins = []
    edges = torch.linspace(0.0, 1.35, steps=49, device=x.device)
    for i in range(48):
        m = (rad >= edges[i]) & (rad < edges[i + 1])
        cnt = m.sum().clamp_min(1).float()
        radial_bins.append((log_mag * m.unsqueeze(0)).sum(dim=(1, 2)) / cnt)
    radial_vec = torch.stack(radial_bins, dim=1)  # (B, 48)
    # Normalize per-image overall energy while keeping raw high/low ratio
    rad_norm = (radial_vec - radial_vec.mean(dim=1, keepdim=True)) / (radial_vec.std(dim=1, keepdim=True) + 1e-5)

    az_bins = []
    a_edges = torch.linspace(-math.pi, math.pi, steps=17, device=x.device)
    hi_ring = rad >= 0.35
    for i in range(16):
        m = hi_ring & (ang >= a_edges[i]) & (ang < a_edges[i + 1])
        cnt = m.sum().clamp_min(1).float()
        az_bins.append((log_mag * m.unsqueeze(0)).sum(dim=(1, 2)) / cnt)
    az_vec = torch.stack(az_bins, dim=1)
    az_norm = (az_vec - az_vec.mean(dim=1, keepdim=True)) / (az_vec.std(dim=1, keepdim=True) + 1e-5)

    # 2. Multi-scale NPR & high-pass chroma/luma statistics (32 dims)
    stats = []
    for scale in (0.5, 0.25):
        down = F.interpolate(x, scale_factor=scale, mode="nearest")
        up = F.interpolate(down, size=(h, w), mode="nearest")
        npr = (x - up).abs()  # (B, 3, H, W)
        stats.append(npr.mean(dim=(2, 3)))                    # 3
        stats.append(npr.std(dim=(2, 3)))                     # 3
        stats.append(npr.amax(dim=(2, 3)))                    # 3
        stats.append((npr > 0.04).float().mean(dim=(2, 3)))   # 3 -> 12 per scale = 24

    # Cross-channel high-pass correlation & Laplacian energy (8 dims)
    lap_k = torch.tensor([[0.0, -1.0, 0.0], [-1.0, 4.0, -1.0], [0.0, -1.0, 0.0]], device=x.device).view(1, 1, 3, 3)
    rg = x[:, 0:1] - x[:, 1:2]
    bg = x[:, 2:3] - x[:, 1:2]
    lap_g = F.conv2d(gray, lap_k, padding=1).abs()
    lap_rg = F.conv2d(rg, lap_k, padding=1).abs()
    lap_bg = F.conv2d(bg, lap_k, padding=1).abs()
    hi_low_ratio = radial_vec[:, 32:].mean(dim=1, keepdim=True) / (radial_vec[:, :8].mean(dim=1, keepdim=True) + 1e-4)
    mid_low_ratio = radial_vec[:, 12:28].mean(dim=1, keepdim=True) / (radial_vec[:, :8].mean(dim=1, keepdim=True) + 1e-4)
    extra = torch.cat([
        lap_g.mean(dim=(2, 3)),
        lap_g.std(dim=(2, 3)),
        lap_rg.mean(dim=(2, 3)),
        lap_rg.std(dim=(2, 3)),
        lap_bg.mean(dim=(2, 3)),
        lap_bg.std(dim=(2, 3)),
        hi_low_ratio,
        mid_low_ratio,
    ], dim=1)  # (B, 8)

    return torch.cat([rad_norm, az_norm, *stats, extra], dim=1)  # 48 + 16 + 24 + 8 = 96


def extract_multilayer_clip_features(clip_model: Any, clip_norm_tensor: torch.Tensor) -> torch.Tensor:
    """Extract concatenated CLS + patch-std embeddings from ViT-L/14 layers (11, 17, 23) + proj.

    Returns shape (B, 768 + 1024 * 3) = (B, 3840) float32 normalized blocks.
    """
    visual = clip_model.visual
    dtype = visual.conv1.weight.dtype
    x = clip_norm_tensor.to(dtype=dtype)
    x = visual.conv1(x)  # (B, width=1024, grid, grid)
    x = x.reshape(x.shape[0], x.shape[1], -1).permute(0, 2, 1)  # (B, N, 1024)
    cls_tok = visual.class_embedding.to(x.dtype) + torch.zeros(x.shape[0], 1, x.shape[-1], dtype=x.dtype, device=x.device)
    x = torch.cat([cls_tok, x], dim=1)
    x = x + visual.positional_embedding.to(x.dtype)
    x = visual.ln_pre(x)
    x = x.permute(1, 0, 2)  # (L, B, 1024)

    tap_layers = {11, 17, 23}
    tapped: List[torch.Tensor] = []
    for idx, block in enumerate(visual.transformer.resblocks):
        x = block(x)
        if idx in tap_layers:
            # Combine CLS token and mean of patch tokens at intermediate depth
            cls_i = x[0].float()
            patch_mean = x[1:].float().mean(dim=0)
            v = F.normalize(cls_i + 0.5 * patch_mean, dim=-1)
            tapped.append(v)

    x = x.permute(1, 0, 2)
    out = visual.ln_post(x[:, 0, :])
    if visual.proj is not None:
        out = out @ visual.proj
    proj_feat = F.normalize(out.float(), dim=-1)  # (B, 768)
    return torch.cat([proj_feat, *tapped], dim=-1)  # (B, 3840)


class SpecCLIPHead(nn.Module):
    """Lightweight gated fusion head over multi-layer CLIP (3840-D) + Spectral-NPR (96-D)."""

    def __init__(self, clip_dim: int = 3840, spec_dim: int = 96, hidden: int = 256) -> None:
        super().__init__()
        self.clip_branch = nn.Sequential(
            nn.Linear(clip_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(0.20),
        )
        self.spec_branch = nn.Sequential(
            nn.BatchNorm1d(spec_dim),
            nn.Linear(spec_dim, hidden // 2),
            nn.LayerNorm(hidden // 2),
            nn.GELU(),
            nn.Dropout(0.15),
        )
        self.gate = nn.Sequential(
            nn.Linear(hidden + hidden // 2, hidden + hidden // 2),
            nn.Sigmoid(),
        )
        self.classifier = nn.Sequential(
            nn.Linear(hidden + hidden // 2, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(128, 1),
        )

    def forward(self, clip_feat: torch.Tensor, spec_feat: torch.Tensor) -> torch.Tensor:
        hc = self.clip_branch(clip_feat)
        hs = self.spec_branch(spec_feat)
        cat = torch.cat([hc, hs], dim=-1)
        gated = cat * self.gate(cat)
        return self.classifier(gated)


class SpecCLIPAdapter(ForensicModelAdapter):
    """Multi-layer CLIP + Spectral/NPR AIGC generation detector."""

    name = "spec_clip"
    modality = Modality.IMAGE
    default_backend = "native"
    supported_backends = ("native", "heuristic")

    def _checkpoint_path(self) -> Path:
        raw = self.spec.checkpoint if self.spec else None
        path = Path(raw) if raw else DEFAULT_WEIGHT
        if not path.is_absolute():
            path = PROJECT_ROOT / path
        return path

    def _load_native(self) -> Any:
        checkpoint = self._checkpoint_path()
        if not checkpoint.exists():
            raise RuntimeError(f"SpecCLIP head weights missing: {checkpoint}")
        clip_model = get_shared_clip_vit_l14(self.device)
        head = SpecCLIPHead()
        state = torch.load(str(checkpoint), map_location="cpu", weights_only=False)
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        head.load_state_dict(state, strict=True)
        head.eval()
        if self.device != "cpu":
            head = head.to(self.device)
        logger.info("SpecCLIP: loaded native spectral-semantic head from %s", checkpoint)
        return {"clip": clip_model, "head": head}

    def predict(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        frames = payload.get("frames")
        if frames:
            return self._predict_on_frames(frames, payload)
        image = payload.get("image")
        if image is None:
            raise ValueError("spec_clip adapter requires 'image' or 'frames'")
        if self.backend == "native" and self._model is not None:
            try:
                return self._predict_native(image, payload)
            except Exception as exc:
                logger.warning("SpecCLIP native failed (%s); falling back to heuristic", exc)
        return self._predict_heuristic(image, payload)

    def _predict_on_frames(
        self, frames: List[Any], payload: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        from services.image_forensics.frame_budget import aggregate_frame_scores, select_frames

        indices = select_frames(frames, budget=int(self.options.get("frame_budget", 4)))
        per_frame = []
        timeline = []
        peak_img = None
        peak_score = -1.0
        for idx in indices:
            f = frames[idx]
            img = f.image if hasattr(f, "image") else f
            raw = self._predict_native(img) if (self.backend == "native" and self._model is not None) else self._predict_heuristic(img)
            sc = float(raw["fake_score"])
            per_frame.append({"fake_score": sc, "reliability": float(raw["reliability_score"])})
            ts = float(getattr(f, "timestamp", idx / 25.0))
            timeline.append({"time": round(ts, 3), "score": round(sc, 4), "peak": round(sc, 4)})
            if sc > peak_score:
                peak_score = sc
                peak_img = img
        fake, peak, reliability = aggregate_frame_scores(per_frame)
        visuals = (
            _save_aigc_visuals_if_requested(peak_img, self.name, peak, payload)
            if peak_img is not None
            else {}
        )
        return {
            "fake_score": fake,
            "localization_score": peak,
            "reliability_score": reliability,
            "confidence": fake * reliability,
            **visuals,
            "metrics": {
                "per_frame": per_frame,
                "timeline": timeline,
                "n_frames": len(per_frame),
                "native": self.backend == "native",
            },
            "warnings": [],
        }

    @staticmethod
    def _prepare_crops(image: np.ndarray, multi_crop: bool = True) -> List[np.ndarray]:
        rgb = np.asarray(image)
        if rgb.ndim == 2:
            rgb = np.stack([rgb] * 3, axis=-1)
        if rgb.shape[2] == 4:
            rgb = rgb[:, :, :3]
        rgb = rgb.astype(np.uint8)
        h, w = rgb.shape[:2]
        if min(h, w) < 224:
            scale = 224.0 / max(1, min(h, w))
            rgb = cv2.resize(
                rgb,
                (max(224, int(round(w * scale))), max(224, int(round(h * scale)))),
                interpolation=cv2.INTER_CUBIC,
            )
            h, w = rgb.shape[:2]

        # View 1: Native-pixel center 224x224 crop (preserves raw sensor noise, CFA & JPEG grid)
        cy, cx = (h - 224) // 2, (w - 224) // 2
        crops = [rgb[cy : cy + 224, cx : cx + 224]]

        if multi_crop and (h >= 280 or w >= 280):
            # View 2: Aspect-ratio-preserving global view (resize short side -> 256, center 224x224).
            # Avoids non-uniform squashing of 9:16 / 16:9 photos which creates synthetic 2D-FFT artefacts!
            short_side = min(h, w)
            if short_side > 256:
                sc = 256.0 / float(short_side)
                gh = max(224, int(round(h * sc)))
                gw = max(224, int(round(w * sc)))
                iso = cv2.resize(rgb, (gw, gh), interpolation=cv2.INTER_AREA)
            else:
                iso = rgb
            gy, gx = (iso.shape[0] - 224) // 2, (iso.shape[1] - 224) // 2
            crops.append(iso[gy : gy + 224, gx : gx + 224])

            # View 3: Highest-detail native quadrant on high-res photos (catches focal subject vs blank background)
            if h >= 448 and w >= 448:
                quads = [
                    rgb[h // 6 : h // 6 + 224, w // 6 : w // 6 + 224],
                    rgb[h // 6 : h // 6 + 224, w - w // 6 - 224 : w - w // 6],
                    rgb[h - h // 6 - 224 : h - h // 6, (w - 224) // 2 : (w - 224) // 2 + 224],
                ]
                best_q = max(
                    quads,
                    key=lambda q: float(np.std(q.astype(np.float32))),
                )
                crops.append(best_q)
        return crops

    def _predict_native(self, image: np.ndarray, payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        crops = self._prepare_crops(image, multi_crop=bool(self.options.get("multi_crop", True)))
        arr = np.stack([c.astype(np.float32) / 255.0 for c in crops], axis=0)  # (N, 224, 224, 3)
        raw_01 = torch.from_numpy(arr.transpose(0, 3, 1, 2)).to(self.device)
        mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=self.device).view(1, 3, 1, 1)
        std = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=self.device).view(1, 3, 1, 1)
        clip_in = (raw_01 - mean) / std

        clip_model = self._model["clip"]
        head = self._model["head"]
        with torch.inference_mode():
            clip_f = extract_multilayer_clip_features(clip_model, clip_in)
            spec_f = extract_spectral_npr_vector(raw_01)
            logits = head(clip_f, spec_f).reshape(-1)
            probs = torch.sigmoid(logits).detach().cpu().numpy()

        fake = clamp(float(probs.mean()))
        peak = clamp(float(probs.max()))
        from services.image_forensics.stylized_aigc import analyze_stylized_aigc

        stylized = analyze_stylized_aigc(image, clip_model, self.device)
        if stylized.get("triggered"):
            s_score = float(stylized["score"])
            fake = max(fake, s_score)
            peak = max(peak, s_score)

        vis = _save_aigc_visuals_if_requested(
            image,
            fake,
            payload,
            default_stem="spec_clip",
            include_fft=True,
            stylized_mode=str(stylized.get("mode") or "none"),
        )
        metrics: Dict[str, Any] = {
            "spec_clip_prob": round(float(probs.mean()), 6),
            "spec_clip_peak": round(peak, 6),
            "n_views": int(len(crops)),
            "backbone": "clip-vit-l14-multilayer+fft+npr+stylized",
            "native": True,
        }
        if stylized.get("triggered"):
            metrics["stylized_aigc"] = stylized
            metrics["stylized_note"] = stylized.get("note") or ""
        return {
            "fake_score": fake,
            "localization_score": peak,
            "reliability_score": 0.91,
            "confidence": fake * 0.91,
            **vis,
            "metrics": metrics,
            "warnings": [],
        }

    def _predict_heuristic(self, image: np.ndarray, payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        self._fell_back_this_call = True
        rgb = np.asarray(image, dtype=np.float32)
        gray = rgb.mean(axis=2) if rgb.ndim == 3 else rgb
        gray = cv2.resize(gray, (224, 224), interpolation=cv2.INTER_AREA)
        spec = np.fft.fftshift(np.abs(np.fft.fft2(gray)))
        hi = float(spec[0:48, :].mean() + spec[-48:, :].mean())
        lo = float(spec[96:128, 96:128].mean()) + 1e-6
        fake = clamp((hi / lo - 0.05) / 0.25)
        vis = _save_aigc_visuals_if_requested(image, fake, payload, default_stem="spec_clip", include_fft=True)
        return {
            "fake_score": fake,
            "localization_score": fake,
            "reliability_score": 0.30,
            "confidence": fake * 0.30,
            **vis,
            "metrics": {"native": False},
            "warnings": ["SpecCLIP weights unavailable; using spectral heuristic"],
        }


def _save_aigc_visuals_if_requested(
    image: np.ndarray,
    fake_score: float,
    payload: Optional[Dict[str, Any]],
    *,
    default_stem: str = "spec_clip",
    include_fft: bool = False,
    stylized_mode: str = "none",
) -> Dict[str, Any]:
    """Persist spatial NPR-spectral anomaly overlay/heatmap + optional 2D-FFT spectrum card."""
    out_dir = (payload or {}).get("artifact_dir")
    if out_dir is None:
        return {}
    try:
        from services.core.utils import artifact_uri, imwrite
        from services.image_forensics.mask_processor import save_mask_artifacts

        rgb = np.asarray(image)
        if rgb.ndim == 2:
            rgb = np.stack([rgb] * 3, axis=-1)
        if rgb.shape[2] == 4:
            rgb = rgb[:, :, :3]
        if rgb.dtype != np.uint8:
            rgb = np.clip(rgb * 255.0 if float(rgb.max()) <= 1.5 else rgb, 0, 255).astype(np.uint8)
        h, w = rgb.shape[:2]

        # Multi-scale Neighboring Pixel Relationship (NPR) + local high-frequency flatness anomaly
        f_img = rgb.astype(np.float32) / 255.0
        down = cv2.resize(f_img, (max(16, w // 2), max(16, h // 2)), interpolation=cv2.INTER_NEAREST)
        up = cv2.resize(down, (w, h), interpolation=cv2.INTER_NEAREST)
        npr_mag = np.mean(np.abs(f_img - up), axis=2)

        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
        lap = np.abs(cv2.Laplacian(gray, cv2.CV_32F, ksize=3))
        k_win = max(15, (min(h, w) // 12) | 1)
        local_npr = cv2.GaussianBlur(npr_mag, (k_win, k_win), 0)
        local_lap = cv2.GaussianBlur(lap, (k_win, k_win), 0)

        # Normalize locally while weighting by calibrated-like severity so genuine stays calm
        combined = 0.65 * (local_npr / (float(np.percentile(local_npr, 98)) + 1e-5)) + 0.35 * (
            local_lap / (float(np.percentile(local_lap, 98)) + 1e-5)
        )
        if stylized_mode == "pseudo_pixel_ai":
            # Highlight diffused multi-pixel transition halos (mixels) around pseudo-pixel blocks
            gx = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
            gy = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
            grad = np.sqrt(gx * gx + gy * gy)
            soft_band = np.where((grad > 0.03) & (grad < 0.25), grad, 0.0).astype(np.float32)
            local_soft = cv2.GaussianBlur(soft_band, (k_win, k_win), 0)
            soft_norm = local_soft / (float(np.percentile(local_soft, 97)) + 1e-5)
            combined = 0.45 * combined + 0.55 * np.clip(soft_norm, 0.0, 1.0)
        combined = np.clip(combined, 0.0, 1.0)
        # Scale peak intensity softly with model suspicion score
        scale_gain = 0.22 + 0.78 * clamp(float(fake_score))
        spatial_map = np.clip(combined * scale_gain, 0.0, 1.0).astype(np.float32)

        stem = str((payload or {}).get("stem") or default_stem)
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        uris = save_mask_artifacts(spatial_map, Path(out_dir), stem, image=bgr)
        artifacts = list(uris.values())

        if include_fft:
            # 2D Centered Log-Magnitude Power Spectrum (420x420 crisp diagnostic view)
            g_win = cv2.resize(gray - float(gray.mean()), (320, 320), interpolation=cv2.INTER_AREA)
            hann = np.outer(np.hanning(320), np.hanning(320)).astype(np.float32)
            fft_mag = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(g_win * hann))))
            lo_p, hi_p = float(np.percentile(fft_mag, 5)), float(np.percentile(fft_mag, 99.5))
            spec_norm = np.clip((fft_mag - lo_p) / max(1e-5, hi_p - lo_p), 0.0, 1.0)
            spec_color = cv2.applyColorMap((spec_norm * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
            # Subtle Nyquist guide rings for readability
            for rad, col in ((53, (215, 225, 240)), (106, (215, 225, 240)), (150, (235, 190, 140))):
                cv2.circle(spec_color, (160, 160), rad, col, 1, lineType=cv2.LINE_AA)
            cv2.line(spec_color, (0, 160), (320, 160), (180, 195, 215), 1)
            cv2.line(spec_color, (160, 0), (160, 320), (180, 195, 215), 1)
            fft_path = Path(out_dir) / f"{stem}_fft2d.png"
            imwrite(fft_path, spec_color)
            artifacts.append(artifact_uri(fft_path))

        return {
            "mask_uri": uris.get("mask_uri"),
            "heatmap_uri": uris.get("heatmap_uri"),
            "overlay_uri": uris.get("overlay_uri"),
            "artifacts": artifacts,
        }
    except Exception:
        return {}
