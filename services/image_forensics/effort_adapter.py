"""Effort AIGC detector adapter (YZY-stack/Effort-AIGI-Detection).

Detects whether a *whole image* was produced by a generative model
(GANs / diffusion / etc.). This is a different task from pixel-level
tampering localisation (TruFor / MVSS / PSCC).

Native backend
--------------
Uses the Effort detector already vendored inside ``models/deepfakebench``
(``EffortDetector`` = CLIP-ViT-L/14 with SVD residual adapters) and the
GenImage-trained checkpoint under ``models/effort/weights/``.

Heuristic backend
-----------------
A lightweight spectral / texture cue used only when the checkpoint or
CLIP backbone is missing, so the platform still answers.
"""

from __future__ import annotations

import contextlib
import io
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from schemas.forensic_result import Modality
from services.core.adapters import ForensicModelAdapter
from services.core.logging import get_logger
from services.core.utils import clamp

logger = get_logger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEEPFAKEBENCH = PROJECT_ROOT / "models" / "deepfakebench"
TRAINING_DIR = DEEPFAKEBENCH / "training"
DEFAULT_WEIGHT = PROJECT_ROOT / "models" / "effort" / "weights" / "effort_genimage.pth"
DEFAULT_CONFIG = TRAINING_DIR / "config" / "detector" / "effort.yaml"
CLIP_ID = "openai/clip-vit-large-patch14"


def _ensure_hffolder_compat() -> None:
    """Older transformers / CLIP stacks import ``HfFolder`` (removed upstream)."""
    import huggingface_hub as hub

    if hasattr(hub, "HfFolder"):
        return

    class _HfFolder:
        @staticmethod
        def get_token():
            getter = getattr(hub, "get_token", None)
            return getter() if callable(getter) else None

        @staticmethod
        def save_token(token: str) -> None:  # pragma: no cover - API shim
            saver = getattr(hub, "login", None)
            if callable(saver):
                saver(token=token, add_to_git_credential=False)

        @staticmethod
        def delete_token() -> None:  # pragma: no cover
            return None

    hub.HfFolder = _HfFolder  # type: ignore[attr-defined]


# Must run before any ``import transformers`` in this process.
_ensure_hffolder_compat()


class EffortAdapter(ForensicModelAdapter):
    name = "effort"
    modality = Modality.IMAGE
    default_backend = "native"
    supported_backends = ("native", "heuristic")

    def _load_native(self) -> Any:
        checkpoint = self._checkpoint_path()
        if checkpoint is None or not checkpoint.exists():
            raise RuntimeError(
                f"Effort GenImage weights missing ({checkpoint}). "
                "Run: python scripts/fetch_effort_weights.py"
            )
        if not TRAINING_DIR.is_dir():
            raise RuntimeError("DeepfakeBench training tree not vendored")

        import torch
        import torch.nn as nn
        import yaml

        # The upstream detector hard-codes a relative CLIP path; redirect
        # it to the HuggingFace hub id so the project cache on E: is used.
        self._ensure_training_path()
        _ensure_hffolder_compat()
        from detectors.effort_detector import EffortDetector  # type: ignore
        from transformers import CLIPModel

        original = CLIPModel.from_pretrained

        def _from_pretrained(pretrained_model_name_or_path, *args, **kwargs):
            cache_dir = PROJECT_ROOT / ".cache" / "huggingface"
            kwargs.setdefault("cache_dir", str(cache_dir))
            # Prefer the on-disk snapshot under E: (offline-safe).
            snaps = sorted(
                (cache_dir / "models--openai--clip-vit-large-patch14" / "snapshots").glob("*")
            )
            if snaps:
                try:
                    return original(str(snaps[-1]), local_files_only=True, *args, **kwargs)
                except Exception:
                    pass
            return original(CLIP_ID, *args, **kwargs)

        CLIPModel.from_pretrained = staticmethod(_from_pretrained)  # type: ignore

        config_path = Path(self.options.get("config") or DEFAULT_CONFIG)
        with config_path.open("r", encoding="utf-8") as fh:
            cfg = yaml.safe_load(fh)

        try:
            # The vendored EffortDetector prints a per-key trace while it
            # adapts the AIGIBench weights to its own module names. That is
            # ~1000 lines per process in the API log, so it is captured here
            # and only surfaced when the load itself fails.
            buffer = io.StringIO()
            with contextlib.redirect_stdout(buffer):
                model = EffortDetector(cfg)
        except Exception:
            logger.error("Effort: model build output:\n%s", buffer.getvalue()[-4000:])
            raise
        finally:
            CLIPModel.from_pretrained = original  # type: ignore

        raw = torch.load(str(checkpoint), map_location="cpu")
        if isinstance(raw, dict) and "state_dict" in raw:
            raw = raw["state_dict"]
        if not isinstance(raw, dict):
            raise RuntimeError(f"Unexpected Effort checkpoint type: {type(raw)}")
        raw = {k.replace("module.", ""): v for k, v in raw.items()}

        # AIGIBench / Effort-AIGI weights use:
        #   model.vision_model.*  +  fc (Linear 1024→1, sigmoid)
        # DeepfakeBench EffortDetector uses:
        #   backbone.*  +  head (Linear 1024→2, softmax)
        remapped = {}
        fc_weight = fc_bias = None
        for key, value in raw.items():
            if key.startswith("model.vision_model."):
                remapped["backbone." + key[len("model.vision_model.") :]] = value
            elif key.startswith("backbone."):
                remapped[key] = value
            elif key in ("fc.weight", "head.weight"):
                fc_weight = value
            elif key in ("fc.bias", "head.bias"):
                fc_bias = value

        missing, unexpected = model.load_state_dict(remapped, strict=False)
        logger.info(
            "Effort: backbone load missing=%d unexpected=%d remapped=%d",
            len(missing),
            len(unexpected),
            len(remapped),
        )
        if fc_weight is None:
            raise RuntimeError("Effort checkpoint missing fc/head classification weights")

        # Match the GenImage export: single logit + sigmoid.
        out_features = int(fc_weight.shape[0])
        head = nn.Linear(int(fc_weight.shape[1]), out_features)
        with torch.no_grad():
            head.weight.copy_(fc_weight)
            if fc_bias is not None:
                head.bias.copy_(fc_bias)
        model.head = head
        model._effort_binary = out_features == 1  # type: ignore[attr-defined]
        model.eval()
        if self.device != "cpu":
            model = model.to(self.device)
        logger.info(
            "Effort: loaded GenImage checkpoint (%s, head=%s)",
            checkpoint,
            tuple(fc_weight.shape),
        )
        return model

    def _ensure_training_path(self) -> None:
        training = str(TRAINING_DIR)
        if training not in sys.path:
            sys.path.insert(0, training)

    def _checkpoint_path(self) -> Optional[Path]:
        raw = self.spec.checkpoint if self.spec else None
        path = Path(raw) if raw else DEFAULT_WEIGHT
        if not path.is_absolute():
            path = PROJECT_ROOT / path
        return path

    # ------------------------------------------------------------------ #
    def predict(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        image = payload.get("image")
        frames = payload.get("frames")
        if frames:
            return self._predict_on_frames(frames, payload)
        if image is None:
            raise ValueError("effort adapter requires 'image' or 'frames'")
        if self.backend == "native" and self._model is not None:
            try:
                return self._predict_native(image, payload)
            except Exception as exc:
                logger.warning("Effort native inference failed (%s); using heuristic", exc)
        return self._predict_heuristic(image, payload)

    def _predict_on_frames(self, frames: List[Any], payload: Dict[str, Any]) -> Dict[str, Any]:
        from services.image_forensics.frame_budget import (
            aggregate_frame_scores,
            select_frames,
        )

        indices = select_frames(frames, budget=int(self.options.get("frame_budget", 6)))
        per_frame: List[Dict[str, Any]] = []
        for index in indices:
            frame = frames[index]
            image = frame.image if hasattr(frame, "image") else frame
            if self.backend == "native" and self._model is not None:
                try:
                    raw = self._predict_native(image, payload)
                except Exception:
                    raw = self._predict_heuristic(image, payload)
            else:
                raw = self._predict_heuristic(image, payload)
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
        """Tile-pad short images before center-crop (UniversalFakeDetect / Effort)."""
        import math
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

    def _pil_from_array(self, image: np.ndarray) -> Any:
        from PIL import Image

        rgb = np.asarray(image)
        if rgb.ndim == 2:
            rgb = np.stack([rgb] * 3, axis=-1)
        if rgb.shape[2] == 4:
            rgb = rgb[:, :, :3]
        return Image.fromarray(rgb.astype(np.uint8)).convert("RGB")

    def _crop_views(self, pil_image: Any, crop_size: int) -> List[Any]:
        """Center + corner crops so tall/narrow AI images are not missed."""
        from PIL import Image

        w, h = pil_image.size
        if w < crop_size or h < crop_size:
            return [pil_image.resize((crop_size, crop_size), Image.BILINEAR)]
        views = []
        positions = [
            ((w - crop_size) // 2, (h - crop_size) // 2),  # center
            (0, 0),
            (w - crop_size, 0),
            (0, h - crop_size),
            (w - crop_size, h - crop_size),
        ]
        # For very tall images also sample upper/lower thirds (faces often sit high).
        if h >= crop_size * 2:
            positions.extend(
                [
                    ((w - crop_size) // 2, max(0, h // 5 - crop_size // 2)),
                    ((w - crop_size) // 2, max(0, (2 * h) // 5 - crop_size // 2)),
                    ((w - crop_size) // 2, max(0, (3 * h) // 5 - crop_size // 2)),
                ]
            )
        seen = set()
        for left, top in positions:
            left = int(max(0, min(left, w - crop_size)))
            top = int(max(0, min(top, h - crop_size)))
            key = (left, top)
            if key in seen:
                continue
            seen.add(key)
            views.append(pil_image.crop((left, top, left + crop_size, top + crop_size)))
        return views

    def _tensorize(self, pil_crop: Any) -> Any:
        import torchvision.transforms as T

        transform = T.Compose(
            [
                T.ToTensor(),
                T.Normalize(
                    [0.48145466, 0.4578275, 0.40821073],
                    [0.26862954, 0.26130258, 0.27577711],
                ),
            ]
        )
        return transform(pil_crop).unsqueeze(0)

    def _score_tensor(self, tensor: Any) -> float:
        import torch

        data = {"image": tensor, "label": torch.zeros(1, dtype=torch.long, device=self.device)}
        with torch.inference_mode():
            features = self._model.features(data)
            logits = self._model.classifier(features)
            if getattr(self._model, "_effort_binary", False) or logits.shape[-1] == 1:
                prob = torch.sigmoid(logits).reshape(-1)[0].item()
            else:
                prob = torch.softmax(logits, dim=-1)[:, 1].reshape(-1)[0].item()
        return float(prob)

    def _predict_native(self, image: np.ndarray, payload: Dict[str, Any]) -> Dict[str, Any]:
        load_size = int(self.options.get("load_size", 256))
        crop_size = int(self.options.get("crop_size", 224))
        pil = self._translate_duplicate(self._pil_from_array(image), load_size)
        # Official single-crop path.
        scores = []
        w, h = pil.size
        left, top = (w - crop_size) // 2, (h - crop_size) // 2
        center = pil.crop((left, top, left + crop_size, top + crop_size))
        scores.append(self._score_tensor(self._tensorize(center).to(self.device)))

        # Extra crops for extreme aspect ratios / local AI patches.
        if bool(self.options.get("multi_crop", True)):
            for view in self._crop_views(pil, crop_size)[1:]:
                scores.append(self._score_tensor(self._tensorize(view).to(self.device)))

        # Max aggregation: if any crop looks synthetic, surface it.
        fake = clamp(float(max(scores)))
        mean_fake = float(sum(scores) / max(1, len(scores)))
        return {
            "fake_score": fake,
            "localization_score": fake,
            "reliability_score": 0.92,
            "confidence": fake * 0.92,
            "metrics": {
                "effort_fake_prob": round(fake, 6),
                "effort_mean_prob": round(mean_fake, 6),
                "n_crops": len(scores),
                "checkpoint": "genimage",
                "backbone": "clip-vit-large-patch14",
                "preprocess": "translate_duplicate+multicrop224",
            },
            "warnings": [],
        }

    def _predict_heuristic(self, image: np.ndarray, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Spectral / texture cue when Effort weights are unavailable."""
        self._fell_back_this_call = True

        import cv2

        rgb = np.asarray(image, dtype=np.float32)
        if rgb.ndim == 2:
            gray = rgb
        else:
            gray = rgb.mean(axis=2)
        gray = cv2.resize(gray, (256, 256), interpolation=cv2.INTER_AREA)
        spectrum = np.fft.fftshift(np.abs(np.fft.fft2(gray)))
        h, w = spectrum.shape
        cy, cx = h // 2, w // 2
        yy, xx = np.ogrid[:h, :w]
        radius = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
        high = spectrum[radius > min(h, w) * 0.25].mean()
        low = spectrum[radius <= min(h, w) * 0.1].mean() + 1e-6
        ratio = float(high / low)
        # Generative images often show atypical mid/high frequency balance.
        fake = clamp((ratio - 0.15) / 0.55)
        return {
            "fake_score": fake,
            "localization_score": fake,
            "reliability_score": 0.35,
            "confidence": fake * 0.35,
            "metrics": {"freq_ratio": round(ratio, 6)},
            "warnings": ["Effort weights unavailable; using spectral heuristic"],
        }
