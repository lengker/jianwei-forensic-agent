"""UniversalFakeDetect (CLIPDetection) adapter.

CLIP ViT-L/14 + linear head trained on AIGIBench Setting-II. Complements
Effort/NPR on out-of-distribution generative images.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn

from schemas.forensic_result import Modality
from services.core.adapters import ForensicModelAdapter
from services.core.logging import get_logger
from services.core.utils import clamp

logger = get_logger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_WEIGHT = PROJECT_ROOT / "models" / "univfd" / "weights" / "univfd_aigibench.pth"
CLIP_CACHE = PROJECT_ROOT / ".cache" / "clip"


class _UnivFDNet(nn.Module):
    def __init__(self, clip_model: Any) -> None:
        super().__init__()
        self.model = clip_model
        self.fc = nn.Linear(768, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        vis_dtype = self.model.visual.conv1.weight.dtype
        feat = self.model.encode_image(x.to(dtype=vis_dtype)).float()
        feat = feat / feat.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        return self.fc(feat)


class UnivFDAdapter(ForensicModelAdapter):
    name = "univfd"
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
            raise RuntimeError(f"UnivFD weights missing: {checkpoint}")
        from services.image_forensics.spec_clip_adapter import get_shared_clip_vit_l14

        clip_model = get_shared_clip_vit_l14(device=self.device)
        model = _UnivFDNet(clip_model)
        state = torch.load(str(checkpoint), map_location="cpu", weights_only=False)
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        fc_state = {k.replace("module.", ""): v for k, v in state.items() if k.replace("module.", "").startswith("fc.")}
        missing, unexpected = model.load_state_dict(
            fc_state if fc_state else {k.replace("module.", ""): v for k, v in state.items()},
            strict=False,
        )
        logger.info(
            "UnivFD: loaded %s (shared CLIP) missing=%d unexpected=%d",
            checkpoint,
            len(missing),
            len(unexpected),
        )
        model.eval()
        if self.device != "cpu":
            model.fc = model.fc.to(self.device)
        return model

    def predict(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        image = payload.get("image")
        frames = payload.get("frames")
        if frames:
            return self._predict_on_frames(frames)
        if image is None:
            raise ValueError("univfd adapter requires 'image' or 'frames'")
        if self.backend == "native" and self._model is not None:
            try:
                return self._predict_native(image)
            except Exception as exc:
                logger.warning("UnivFD native failed (%s); heuristic fallback", exc)
        return self._predict_heuristic(image)

    def _predict_on_frames(self, frames: List[Any]) -> Dict[str, Any]:
        from services.image_forensics.frame_budget import aggregate_frame_scores, select_frames

        indices = select_frames(frames, budget=int(self.options.get("frame_budget", 4)))
        per_frame = []
        for index in indices:
            frame = frames[index]
            image = frame.image if hasattr(frame, "image") else frame
            raw = (
                self._predict_native(image)
                if self.backend == "native" and self._model is not None
                else self._predict_heuristic(image)
            )
            per_frame.append(
                {
                    "fake_score": float(raw.get("fake_score", 0.0)),
                    "reliability": float(raw.get("reliability_score", 0.0)),
                }
            )
        fake, peak, reliability = aggregate_frame_scores(per_frame)
        return {
            "fake_score": fake,
            "localization_score": peak,
            "reliability_score": reliability,
            "confidence": fake * reliability,
            "metrics": {"per_frame": per_frame, "n_frames": len(per_frame)},
            "warnings": [],
        }

    @staticmethod
    def _translate_duplicate(pil_image: Any, crop_size: int = 256) -> Any:
        from PIL import Image

        if min(pil_image.size) >= crop_size:
            return pil_image
        width, height = pil_image.size
        new_width = width * math.ceil(crop_size / width)
        new_height = height * math.ceil(crop_size / height)
        tiled = Image.new("RGB", (new_width, new_height))
        for x in range(0, new_width, width):
            for y in range(0, new_height, height):
                tiled.paste(pil_image, (x, y))
        return tiled

    def _preprocess(self, image: np.ndarray) -> torch.Tensor:
        import torchvision.transforms as T
        from PIL import Image

        rgb = np.asarray(image)
        if rgb.ndim == 2:
            rgb = np.stack([rgb] * 3, axis=-1)
        if rgb.shape[2] == 4:
            rgb = rgb[:, :, :3]
        pil = Image.fromarray(rgb.astype(np.uint8)).convert("RGB")
        load_size = int(self.options.get("load_size", 256))
        crop_size = int(self.options.get("crop_size", 224))
        pil = self._translate_duplicate(pil, load_size)
        w, h = pil.size
        left, top = (w - crop_size) // 2, (h - crop_size) // 2
        pil = pil.crop((left, top, left + crop_size, top + crop_size))
        transform = T.Compose(
            [
                T.ToTensor(),
                T.Normalize(
                    [0.48145466, 0.4578275, 0.40821073],
                    [0.26862954, 0.26130258, 0.27577711],
                ),
            ]
        )
        return transform(pil).unsqueeze(0)

    def _predict_native(self, image: np.ndarray) -> Dict[str, Any]:
        tensor = self._preprocess(image).to(self.device)
        with torch.inference_mode():
            logit = self._model(tensor).reshape(-1)[0]
            raw_prob = clamp(float(torch.sigmoid(logit).item()))
        fake = raw_prob

        from services.image_forensics.stylized_aigc import analyze_stylized_aigc

        stylized = analyze_stylized_aigc(image, self._model.model, self.device)
        if stylized.get("triggered"):
            fake = max(fake, clamp(float(stylized["score"]) * 0.94))

        metrics: Dict[str, Any] = {
            "univfd_fake_prob": round(raw_prob, 6),
            "checkpoint": "aigibench",
            "backbone": "clip-vit-l14",
        }
        if stylized.get("triggered"):
            metrics["stylized_aigc"] = stylized
            metrics["stylized_note"] = stylized.get("note") or ""
        return {
            "fake_score": fake,
            "localization_score": fake,
            "reliability_score": 0.9,
            "confidence": fake * 0.9,
            "metrics": metrics,
            "warnings": [],
        }

    def _predict_heuristic(self, image: np.ndarray) -> Dict[str, Any]:
        self._fell_back_this_call = True

        # Defer to NPR residual heuristic if UnivFD weights unavailable.
        from services.image_forensics.npr_adapter import NPRAdapter

        proxy = NPRAdapter(spec=self.spec)
        out = proxy._predict_heuristic(image)
        out["warnings"] = ["UnivFD weights unavailable; using residual heuristic"]
        out["reliability_score"] = 0.28
        return out
