"""Video Temporal-Spectral Face Deepfake Detector (`video_temporal`).

Complements spatial frame-wise `DeepfakeBench` (Xception) with an orthogonal
temporal-spectral trajectory model (`TemporalSequenceHead`):
  1. Extracts 8-frame aligned 1.3x Face-ROI sequences (224x224).
  2. Computes per-frame shared CLIP ViT-L/14 semantic embeddings (768-D, zero extra
     VRAM copy via `get_shared_clip_vit_l14`), inter-frame embedding velocity
     `e_{t+1} - e_t` (768-D), 96-D 2D-FFT radial/azimuthal + NPR residuals, and
     6-D pixel-level inter-frame flicker statistics (total 1638-D per frame).
  3. Aggregates temporal dynamics via Bidirectional GRU + self-attention pooling.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn

from schemas.forensic_result import Modality
from services.core.adapters import ForensicModelAdapter
from services.core.logging import get_logger
from services.core.utils import clamp

logger = get_logger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_WEIGHT = PROJECT_ROOT / "models" / "video_temporal" / "weights" / "video_temporal_best.pt"

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


class TemporalSequenceHead(nn.Module):
    """BiGRU + Temporal Self-Attention classifier over (B, T, 1638) frame sequence features."""

    def __init__(self, in_dim: int = 1638, hidden: int = 192) -> None:
        super().__init__()
        self.proj = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Dropout(0.25),
            nn.Linear(in_dim, hidden),
            nn.GELU(),
        )
        self.gru = nn.GRU(hidden, hidden // 2, num_layers=1, batch_first=True, bidirectional=True)
        self.attn = nn.Linear(hidden, 1)
        self.head = nn.Sequential(
            nn.LayerNorm(hidden * 2),
            nn.Dropout(0.30),
            nn.Linear(hidden * 2, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )

    def forward(self, seq_feat: torch.Tensor) -> torch.Tensor:
        """Args: seq_feat of shape (B, T, 1638)."""
        h = self.proj(seq_feat)
        gru_out, _ = self.gru(h)  # (B, T, hidden)
        w = torch.softmax(self.attn(gru_out), dim=1)  # (B, T, 1)
        attn_pool = (gru_out * w).sum(dim=1)
        max_pool = gru_out.amax(dim=1)
        return self.head(torch.cat([attn_pool, max_pool], dim=1))


# Back-compat alias
TemporalFaceNet = TemporalSequenceHead


def extract_sequence_features(seq_rgb_01: torch.Tensor, clip_model: Any) -> torch.Tensor:
    """Extract (B, T, 1638) sequence tensor from (B, T, 3, 224, 224) float [0, 1] clips."""
    from services.image_forensics.spec_clip_adapter import extract_spectral_npr_vector

    b, t, c, h, w = seq_rgb_01.shape
    device = seq_rgb_01.device
    flat = seq_rgb_01.reshape(b * t, c, h, w)

    with torch.inference_mode():
        spec_96 = extract_spectral_npr_vector(flat).reshape(b, t, 96)
        mean = torch.tensor(CLIP_MEAN, device=device, dtype=torch.float32).view(1, 3, 1, 1)
        std = torch.tensor(CLIP_STD, device=device, dtype=torch.float32).view(1, 3, 1, 1)
        normed = (flat - mean) / std
        vis_dtype = clip_model.visual.conv1.weight.dtype
        emb = clip_model.encode_image(normed.to(dtype=vis_dtype)).float()
        emb = emb / emb.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        emb = emb.reshape(b, t, 768)

        if t >= 2:
            vel = emb[:, 1:] - emb[:, :-1]
            emb_delta = torch.cat([vel, vel[:, -1:]], dim=1) * 4.0

            pdiff = (seq_rgb_01[:, 1:] - seq_rgb_01[:, :-1]).abs()  # (B, T-1, 3, H, W)
            pm = pdiff.mean(dim=(2, 3, 4), keepdim=False).unsqueeze(-1)
            ps = pdiff.std(dim=(2, 3, 4), keepdim=False).unsqueeze(-1)
            px = pdiff.amax(dim=(2, 3, 4), keepdim=False).unsqueeze(-1)
            p_rgb = pdiff.mean(dim=(3, 4))  # (B, T-1, 3)
            flick = torch.cat([pm, ps, px, p_rgb], dim=-1)  # (B, T-1, 6)
            flick = torch.cat([flick, flick[:, -1:]], dim=1) * 10.0
        else:
            emb_delta = torch.zeros_like(emb)
            flick = torch.zeros((b, t, 6), device=device, dtype=torch.float32)

    return torch.cat([emb, emb_delta, spec_96, flick], dim=-1).float()


class VideoTemporalAdapter(ForensicModelAdapter):
    name = "video_temporal"
    modality = Modality.VIDEO
    default_backend = "native"
    supported_backends = ("native", "heuristic")

    def _checkpoint_path(self) -> Path:
        raw = self.spec.checkpoint if self.spec else None
        path = Path(raw) if raw else DEFAULT_WEIGHT
        if not path.is_absolute():
            path = PROJECT_ROOT / path
        return path

    def _load_native(self) -> Any:
        ckpt = self._checkpoint_path()
        if not ckpt.exists():
            raise RuntimeError(f"TemporalSequenceHead weights not found: {ckpt}")
        from services.image_forensics.spec_clip_adapter import get_shared_clip_vit_l14

        _ = get_shared_clip_vit_l14(device=self.device)
        head = TemporalSequenceHead()
        state = torch.load(str(ckpt), map_location="cpu", weights_only=False)
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        head.load_state_dict(state, strict=True)
        head.eval()
        if self.device != "cpu":
            head = head.to(self.device)
        logger.info("VideoTemporal: loaded native sequence head from %s", ckpt)
        return head

    def predict(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        frames = payload.get("frames")
        if frames is None:
            frames = payload.get("video")
        if frames is None or len(frames) == 0:
            raise ValueError("video_temporal requires 'frames' or 'video'")
        if self.backend == "native" and self._model is not None:
            try:
                return self._predict_native(frames, payload)
            except Exception as exc:
                logger.warning("VideoTemporal native failed (%s); heuristic fallback", exc)
        return self._predict_heuristic(frames)

    def _predict_native(self, frames: Any, payload: Dict[str, Any]) -> Dict[str, Any]:
        from services.image_forensics.frame_budget import frame_image
        from services.image_forensics.spec_clip_adapter import get_shared_clip_vit_l14
        from services.video_forensics.deepfakebench_adapter import DeepfakeBenchAdapter

        n = len(frames)
        n_clip = 8
        idx = np.linspace(0, n - 1, num=min(n, 20), dtype=int)
        faces_seq = payload.get("faces") or []
        det = None
        if not faces_seq:
            from services.face.detector import build_face_detector

            det = build_face_detector()

        crops: List[np.ndarray] = []
        last_face = None
        for k, i in enumerate(idx):
            img = frame_image(frames[int(i)])
            if int(i) < len(faces_seq) and faces_seq[int(i)]:
                f_entry = faces_seq[int(i)]
            else:
                if det is not None and k % 4 == 0:
                    last_face = det.detect(img)
                f_entry = last_face
            crop = DeepfakeBenchAdapter._crop_face_roi(img, f_entry, margin=1.30)
            resized = cv2.resize(crop, (224, 224), interpolation=cv2.INTER_LINEAR)
            crops.append(resized.astype(np.float32) / 255.0)

        clips: List[np.ndarray] = []
        clip_times: List[float] = []
        raw_times = payload.get("frame_times") or [
            float(getattr(f, "timestamp", i / 25.0)) for i, f in enumerate(frames)
        ]
        sub_times = [float(raw_times[int(i)]) if int(i) < len(raw_times) else float(int(i)) for i in idx]
        if len(crops) <= n_clip:
            pad = crops + [crops[-1]] * (n_clip - len(crops))
            clips.append(np.stack(pad, axis=0))
            clip_times.append(round(float(np.mean(sub_times)) if sub_times else 0.0, 3))
        else:
            for start in (0, max(0, (len(crops) - n_clip) // 2), len(crops) - n_clip):
                clips.append(np.stack(crops[start : start + n_clip], axis=0))
                seg_t = sub_times[start : start + n_clip]
                clip_times.append(round(float(np.mean(seg_t)) if seg_t else 0.0, 3))

        seq_tensor = torch.from_numpy(np.stack(clips, axis=0)).permute(0, 1, 4, 2, 3).float().to(self.device)
        clip_model = get_shared_clip_vit_l14(device=self.device)
        with torch.inference_mode():
            feats = extract_sequence_features(seq_tensor, clip_model)
            probs = torch.sigmoid(self._model(feats).reshape(-1)).detach().cpu().numpy()

        fake = clamp(float(0.60 * np.mean(probs) + 0.40 * np.max(probs)))
        peak = clamp(float(np.max(probs)))
        ci_lo = float(np.min(probs))
        ci_hi = float(np.max(probs))
        timeline = [
            {"time": t, "score": round(clamp(float(p)), 4), "peak": round(clamp(float(p)), 4)}
            for t, p in zip(clip_times, probs)
        ]
        return {
            "fake_score": fake,
            "localization_score": peak,
            "reliability_score": 0.86,
            "confidence": clamp(fake * 0.86),
            "metrics": {
                "clip_scores": [round(float(p), 4) for p in probs],
                "ci95": [round(ci_lo, 4), round(ci_hi, 4)],
                "n_clips": len(clips),
                "timeline": timeline,
                "native": True,
            },
            "warnings": [],
        }

    def _predict_heuristic(self, frames: Any) -> Dict[str, Any]:
        self._fell_back_this_call = True
        from services.image_forensics.frame_budget import frame_image

        imgs = [
            cv2.resize(frame_image(frames[i]), (128, 128)).astype(np.float32) / 255.0
            for i in np.linspace(0, len(frames) - 1, min(len(frames), 8), dtype=int)
        ]
        if len(imgs) < 2:
            return {"fake_score": 0.5, "reliability_score": 0.25, "metrics": {"native": False}}
        diffs = [float(np.mean(np.abs(imgs[i + 1] - imgs[i]))) for i in range(len(imgs) - 1)]
        jitter = float(np.std(diffs) / (np.mean(diffs) + 1e-4))
        fake = clamp(jitter * 0.5)
        return {"fake_score": fake, "reliability_score": 0.35, "metrics": {"jitter": round(jitter, 4), "native": False}}
