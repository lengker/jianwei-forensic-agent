"""NPR AIGC detector adapter (chuangchuangtan/NPR-DeepfakeDetection).

NPR looks at neighbouring-pixel residuals from upsampling — a strong cue for
many GAN / diffusion generators. Used alongside Effort in AIGC mode so the
platform is less likely to miss out-of-distribution AI images.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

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
DEFAULT_WEIGHT = PROJECT_ROOT / "models" / "npr" / "weights" / "npr_aigibench.pth"


def _conv3x3(in_planes: int, out_planes: int, stride: int = 1) -> nn.Conv2d:
    return nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride, padding=1, bias=False)


def _conv1x1(in_planes: int, out_planes: int, stride: int = 1) -> nn.Conv2d:
    return nn.Conv2d(in_planes, out_planes, kernel_size=1, stride=stride, bias=False)


class _Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, inplanes: int, planes: int, stride: int = 1, downsample=None) -> None:
        super().__init__()
        self.conv1 = _conv1x1(inplanes, planes)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = _conv3x3(planes, planes, stride)
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv3 = _conv1x1(planes, planes * self.expansion)
        self.bn3 = nn.BatchNorm2d(planes * self.expansion)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        if self.downsample is not None:
            identity = self.downsample(x)
        return self.relu(out + identity)


class NPRResNet(nn.Module):
    """Truncated ResNet-50 used by NPR (layer1 + layer2 + fc1)."""

    def __init__(self) -> None:
        super().__init__()
        self.inplanes = 64
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=2, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.layer1 = self._make_layer(64, 3)
        self.layer2 = self._make_layer(128, 4, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc1 = nn.Linear(512, 1)

    def _make_layer(self, planes: int, blocks: int, stride: int = 1) -> nn.Sequential:
        downsample = None
        if stride != 1 or self.inplanes != planes * _Bottleneck.expansion:
            downsample = nn.Sequential(
                _conv1x1(self.inplanes, planes * _Bottleneck.expansion, stride),
                nn.BatchNorm2d(planes * _Bottleneck.expansion),
            )
        layers = [_Bottleneck(self.inplanes, planes, stride, downsample)]
        self.inplanes = planes * _Bottleneck.expansion
        for _ in range(1, blocks):
            layers.append(_Bottleneck(self.inplanes, planes))
        return nn.Sequential(*layers)

    @staticmethod
    def _interpolate(img: torch.Tensor, factor: float) -> torch.Tensor:
        return F.interpolate(
            F.interpolate(img, scale_factor=factor, mode="nearest", recompute_scale_factor=True),
            scale_factor=1 / factor,
            mode="nearest",
            recompute_scale_factor=True,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        npr = x - self._interpolate(x, 0.5)
        x = self.relu(self.bn1(self.conv1(npr * 2.0 / 3.0)))
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.avgpool(x).flatten(1)
        return self.fc1(x)


class NPRAdapter(ForensicModelAdapter):
    name = "npr"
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
            raise RuntimeError(f"NPR weights missing: {checkpoint}")
        model = NPRResNet()
        state = torch.load(str(checkpoint), map_location="cpu")
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        state = {k.replace("module.", ""): v for k, v in state.items()}
        missing, unexpected = model.load_state_dict(state, strict=False)
        logger.info(
            "NPR: loaded %s missing=%d unexpected=%d",
            checkpoint,
            len(missing),
            len(unexpected),
        )
        model.eval()
        if self.device != "cpu":
            model = model.to(self.device)
        return model

    def predict(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        image = payload.get("image")
        frames = payload.get("frames")
        if frames:
            return self._predict_on_frames(frames, payload)
        if image is None:
            raise ValueError("npr adapter requires 'image' or 'frames'")
        if self.backend == "native" and self._model is not None:
            try:
                return self._predict_native(image, payload)
            except Exception as exc:
                logger.warning("NPR native failed (%s); heuristic fallback", exc)
        return self._predict_heuristic(image, payload)

    def _predict_on_frames(
        self, frames: List[Any], payload: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        from services.image_forensics.frame_budget import aggregate_frame_scores, select_frames
        from services.image_forensics.spec_clip_adapter import _save_aigc_visuals_if_requested

        indices = select_frames(frames, budget=int(self.options.get("frame_budget", 6)))
        per_frame = []
        timeline = []
        peak_img = None
        peak_score = -1.0
        for index in indices:
            frame = frames[index]
            image = frame.image if hasattr(frame, "image") else frame
            raw = (
                self._predict_native(image)
                if self.backend == "native" and self._model is not None
                else self._predict_heuristic(image)
            )
            sc = float(raw.get("fake_score", 0.0))
            per_frame.append(
                {
                    "fake_score": sc,
                    "reliability": float(raw.get("reliability_score", 0.0)),
                }
            )
            ts = float(getattr(frame, "timestamp", index / 25.0))
            timeline.append({"time": round(ts, 3), "score": round(sc, 4), "peak": round(sc, 4)})
            if sc > peak_score:
                peak_score = sc
                peak_img = image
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
            "metrics": {"per_frame": per_frame, "timeline": timeline, "n_frames": len(per_frame)},
            "warnings": [],
        }

    def _preprocess(self, image: np.ndarray) -> torch.Tensor:
        import cv2

        rgb = np.asarray(image)
        if rgb.ndim == 2:
            rgb = np.stack([rgb] * 3, axis=-1)
        if rgb.shape[2] == 4:
            rgb = rgb[:, :, :3]
        size = int(self.options.get("input_size", 256))
        # NPR / CNNDetection style: keep aspect via center crop after short-side resize.
        h, w = rgb.shape[:2]
        scale = size / min(h, w)
        nh, nw = max(size, int(round(h * scale))), max(size, int(round(w * scale)))
        resized = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
        top = (nh - size) // 2
        left = (nw - size) // 2
        crop = resized[top : top + size, left : left + size]
        tensor = torch.from_numpy(crop.astype(np.float32) / 255.0).permute(2, 0, 1)
        # ImageNet normalize (NPR default)
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        return ((tensor - mean) / std).unsqueeze(0)

    def _predict_native(self, image: np.ndarray, payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        from services.image_forensics.spec_clip_adapter import _save_aigc_visuals_if_requested

        tensor = self._preprocess(image).to(self.device)
        with torch.inference_mode():
            logit = self._model(tensor).reshape(-1)[0]
            fake = clamp(float(torch.sigmoid(logit).item()))
        vis = _save_aigc_visuals_if_requested(image, fake, payload, default_stem="npr", include_fft=False)
        return {
            "fake_score": fake,
            "localization_score": fake,
            "reliability_score": 0.88,
            "confidence": fake * 0.88,
            **vis,
            "metrics": {
                "npr_fake_prob": round(fake, 6),
                "checkpoint": "aigibench",
                "backbone": "npr-resnet50-trunc",
            },
            "warnings": [],
        }

    def _predict_heuristic(self, image: np.ndarray, payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        self._fell_back_this_call = True

        import cv2
        from services.image_forensics.spec_clip_adapter import _save_aigc_visuals_if_requested

        rgb = np.asarray(image, dtype=np.float32)
        gray = rgb.mean(axis=2) if rgb.ndim == 3 else rgb
        gray = cv2.resize(gray, (256, 256), interpolation=cv2.INTER_AREA)
        # Neighbour residual magnitude as a cheap NPR proxy.
        blur = cv2.resize(cv2.resize(gray, (128, 128)), (256, 256), interpolation=cv2.INTER_NEAREST)
        residual = float(np.mean(np.abs(gray - blur)))
        fake = clamp((residual - 2.0) / 12.0)
        vis = _save_aigc_visuals_if_requested(image, fake, payload, default_stem="npr", include_fft=False)
        return {
            "fake_score": fake,
            "localization_score": fake,
            "reliability_score": 0.3,
            "confidence": fake * 0.3,
            **vis,
            "metrics": {"residual_mean": round(residual, 4)},
            "warnings": ["NPR weights unavailable; using residual heuristic"],
        }
