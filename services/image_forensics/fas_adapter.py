"""FAS-Net Adapter: Frequency-domain Artefact Segmentation operator.

Integrates our self-developed Dual-Branch Spatial-Frequency Segmentation Network
(`FASNet`, Proposal Method 1.1) into the unified 6-tuple forensic adapter contract,
supporting both static images and sampled video keyframes with BAA border suppression.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
import torch

from schemas.forensic_result import Modality
from services.core.adapters import ForensicModelAdapter
from services.core.logging import get_logger
from services.core.utils import clamp

logger = get_logger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_WEIGHT = PROJECT_ROOT / "models" / "fasnet" / "weights" / "fasnet_best.pt"


class FASNetAdapter(ForensicModelAdapter):
    """Dual-branch spatial-frequency artefact segmentation & tamper detection adapter."""

    name = "fasnet"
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
            raise RuntimeError(f"FAS-Net weights not found: {checkpoint}")
        from services.image_forensics.fas_net import FASNet

        model = FASNet(pretrained_backbone=False)
        state = torch.load(str(checkpoint), map_location="cpu", weights_only=False)
        if isinstance(state, dict) and "ema_state_dict" in state:
            state = state["ema_state_dict"]
        elif isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        model.load_state_dict(state, strict=True)
        model.eval()
        if self.device != "cpu":
            model = model.to(self.device)
        logger.info("FAS-Net: loaded native spatial-frequency network from %s", checkpoint)
        return model

    def predict(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        frames = payload.get("frames")
        if frames:
            return self._predict_on_frames(frames, payload)
        image = payload.get("image")
        if image is None:
            raise ValueError("fasnet adapter requires 'image' or 'frames'")
        if self.backend == "native" and self._model is not None:
            try:
                return self._predict_native(image, payload)
            except Exception as exc:
                logger.warning("FAS-Net native inference failed (%s); falling back to heuristic", exc)
        return self._predict_heuristic(image, payload)

    def _predict_on_frames(self, frames: List[Any], payload: Dict[str, Any]) -> Dict[str, Any]:
        from services.image_forensics.frame_budget import (
            aggregate_frame_scores,
            frame_image,
            select_frames,
        )

        times = payload.get("frame_times") or list(range(len(frames)))
        budget = int(self.options.get("frame_budget", 6))
        indices = select_frames(frames, budget=budget)
        per_frame: List[Dict[str, Any]] = []
        best_score = -1.0
        best_index = 0
        best_mask = None
        best_img = None
        stem = payload.get("stem", "fasnet")

        for index in indices:
            image = frame_image(frames[index])
            local = {**payload, "artifact_dir": None}
            if self.backend == "native" and self._model is not None:
                try:
                    raw = self._predict_native(image, local)
                except Exception:
                    raw = self._predict_heuristic(image, local)
            else:
                raw = self._predict_heuristic(image, local)
            score = float(raw.get("fake_score", 0.0))
            per_frame.append({
                "time": round(float(times[index]) if index < len(times) else float(index), 3),
                "fake_score": round(score, 6),
                "reliability": round(float(raw.get("reliability_score", 0.0)), 6),
            })
            if score > best_score:
                best_score = score
                best_index = index
                best_mask = raw.get("_mask")
                best_img = image

        fake, peak, reliability = aggregate_frame_scores(per_frame)
        artifacts: List[str] = []
        mask_uri = heatmap_uri = overlay_uri = None
        out_dir = payload.get("artifact_dir")
        if out_dir is not None and best_mask is not None:
            from services.image_forensics.mask_processor import save_mask_artifacts

            uris = save_mask_artifacts(best_mask, Path(out_dir), f"{stem}_frame{best_index}", image=best_img)
            mask_uri = uris.get("mask_uri")
            heatmap_uri = uris.get("heatmap_uri")
            overlay_uri = uris.get("overlay_uri")
            artifacts.extend(uris.values())

        timeline = [{"time": e["time"], "score": e["fake_score"], "peak": e["fake_score"]} for e in per_frame]
        return {
            "fake_score": clamp(fake),
            "localization_score": clamp(peak),
            "reliability_score": clamp(reliability),
            "confidence": clamp(fake * reliability),
            "mask_uri": mask_uri,
            "heatmap_uri": heatmap_uri,
            "overlay_uri": overlay_uri,
            "artifacts": artifacts,
            "timeline": timeline,
            "metrics": {
                "frames_analyzed": len(per_frame),
                "mean_prob": round(fake, 6),
                "peak_prob": round(peak, 6),
                "best_frame_index": best_index,
                "native": self.backend == "native",
            },
        }

    def _predict_native(self, image: np.ndarray, payload: Dict[str, Any]) -> Dict[str, Any]:
        rgb = np.asarray(image, dtype=np.float32)
        if rgb.ndim == 2:
            rgb = np.stack([rgb] * 3, axis=-1)
        if rgb.shape[2] == 4:
            rgb = rgb[:, :, :3]
        if float(rgb.max()) > 1.5:
            rgb = rgb / 255.0

        orig_h, orig_w = int(rgb.shape[0]), int(rgb.shape[1])
        input_size = int(self.options.get("input_size", 512))

        # Resize to square input_size (aligned to 32 for DCT/DWT/ResNet stages) + optional multi-scale TTA
        resized = cv2.resize(rgb, (input_size, input_size), interpolation=cv2.INTER_LINEAR)
        tensor = torch.from_numpy(resized.transpose(2, 0, 1)[None, ...]).float().to(self.device)

        use_tta = bool(self.options.get("tta_hflip", True))
        use_amp = self.device != "cpu" and bool(self.options.get("fp16", True))

        with torch.inference_mode():
            batch = torch.cat([tensor, torch.flip(tensor, dims=[3])], dim=0) if use_tta else tensor
            if use_amp:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    out = self._model(batch)
            else:
                out = self._model(batch)
            probs = torch.sigmoid(out["mask_logits"].float())
            cls_probs = torch.sigmoid(out["cls_logit"].float()).reshape(-1)
            if use_tta:
                mask_prob = 0.5 * (probs[0:1] + torch.flip(probs[1:2], dims=[3]))
                cls_prob = 0.5 * float(cls_probs[0].item() + cls_probs[1].item())
            else:
                mask_prob = probs[0:1]
                cls_prob = float(cls_probs[0].item())

        mask = mask_prob[0, 0].detach().cpu().numpy()
        if mask.shape[:2] != (orig_h, orig_w):
            mask = cv2.resize(mask, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)

        # Method 1.6 BAA: attenuate outer convolution border band
        from services.image_forensics.mask_processor import attenuate_border

        mask, border_info = attenuate_border(mask)
        peak = clamp(float(mask.max()) if mask.size else 0.0)
        flat = mask.reshape(-1)
        top1 = float(np.partition(flat, max(0, flat.size - max(1, flat.size // 100)))[max(0, flat.size - max(1, flat.size // 100)):].mean()) if flat.size else 0.0
        area_ratio = float((mask > 0.5).mean()) if mask.size else 0.0

        # Blend calibrated classification head with top-1% localization confidence
        fake = clamp(0.65 * float(cls_prob) + 0.35 * top1)
        reliability = 0.88 if min(orig_h, orig_w) >= 256 else 0.68

        artifacts: List[str] = []
        mask_uri = heatmap_uri = overlay_uri = None
        out_dir = payload.get("artifact_dir")
        if out_dir is not None:
            from services.image_forensics.mask_processor import save_mask_artifacts

            uris = save_mask_artifacts(mask, Path(out_dir), payload.get("stem", "fasnet"), image=rgb)
            mask_uri = uris.get("mask_uri")
            heatmap_uri = uris.get("heatmap_uri")
            overlay_uri = uris.get("overlay_uri")
            artifacts.extend(uris.values())

        return {
            "fake_score": fake,
            "localization_score": peak,
            "reliability_score": reliability,
            "confidence": clamp(fake * reliability),
            "mask_uri": mask_uri,
            "heatmap_uri": heatmap_uri,
            "overlay_uri": overlay_uri,
            "artifacts": artifacts,
            "warnings": [],
            "metrics": {
                "cls_prob": round(float(cls_prob), 6),
                "top1_mask_prob": round(top1, 6),
                "peak_prob": round(peak, 6),
                "tampered_area_ratio": round(area_ratio, 6),
                "border_margin_px": int(border_info.get("border_margin_px", 0)),
                "branches": "srm+resnet50+fft+dwt+dct8",
                "native": True,
            },
            "_mask": mask,
        }

    def _predict_heuristic(self, image: np.ndarray, payload: Dict[str, Any]) -> Dict[str, Any]:
        self._fell_back_this_call = True
        rgb = np.asarray(image, dtype=np.float32)
        gray = rgb.mean(axis=2) if rgb.ndim == 3 else rgb
        lap = np.abs(cv2.Laplacian(gray, cv2.CV_32F))
        med = float(np.median(lap)) + 1e-6
        mad = float(np.median(np.abs(lap - med))) + 1e-6
        z = np.clip(np.abs(lap - med) / (3.0 * 1.4826 * mad), 0.0, 1.0)
        mask = cv2.GaussianBlur(z.astype(np.float32), (9, 9), 0)
        fake = clamp(float(mask.mean()) * 1.6)
        return {
            "fake_score": fake,
            "localization_score": clamp(float(mask.max())),
            "reliability_score": 0.35,
            "confidence": clamp(fake * 0.35),
            "warnings": ["FAS-Net weights unavailable; using multi-spectral heuristic"],
            "metrics": {"native": False},
            "_mask": mask,
        }
