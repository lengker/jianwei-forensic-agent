"""MVSS-Net adapter (dong03/MVSS-Net).

Multi-view multi-scale supervised segmentation network used as an independent
pixel-level tamper localiser for cross-validation against TruFor.

Native mode requires the upstream repository under ``models/mvssnet`` with a
checkpoint at ``models/mvssnet/weights/mvssnet.pth``.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from schemas.forensic_result import Modality
from services.core.adapters import ForensicModelAdapter
from services.core.logging import get_logger
from services.core.utils import clamp

logger = get_logger(__name__)


class MVSSNetAdapter(ForensicModelAdapter):
    name = "mvssnet"
    modality = Modality.IMAGE
    default_backend = "native"
    supported_backends = ("native", "heuristic")

    def _load_native(self) -> Any:
        repo = self._repo_path()
        if repo is None:
            raise RuntimeError("MVSS-Net repository not vendored at models/mvssnet")
        checkpoint = self._checkpoint_path()
        if checkpoint is None or not checkpoint.exists():
            raise RuntimeError(f"MVSS-Net checkpoint not found ({checkpoint})")

        if str(repo) not in sys.path:
            sys.path.insert(0, str(repo))

        import torch
        from torch import nn

        model = self._build_network(repo)
        state = torch.load(str(checkpoint), map_location="cpu")
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        model.load_state_dict(state, strict=False)
        model.eval()
        if self.device != "cpu":
            model = model.to(self.device)
        logger.info("MVSS-Net: loaded native network from %s", checkpoint)
        return model

    @staticmethod
    def _build_network(repo: Path) -> Any:
        """Build the upstream ``models.mvssnet.get_mvss`` network.

        The upstream ``inference.py`` uses exactly these arguments; the
        released checkpoints match this configuration.
        """
        from models.mvssnet import get_mvss

        return get_mvss(
            backbone="resnet50",
            pretrained_base=True,
            nclass=1,
            sobel=True,
            constrain=True,
            n_input=3,
        )

    def _repo_path(self) -> Optional[Path]:
        raw = self.spec.repo or "models/mvssnet"
        path = Path(raw)
        if not path.is_absolute():
            path = Path(__file__).resolve().parents[2] / path
        return path if path.exists() else None

    def _checkpoint_path(self) -> Optional[Path]:
        raw = self.spec.checkpoint
        if not raw:
            return None
        path = Path(raw)
        if not path.is_absolute():
            path = Path(__file__).resolve().parents[2] / path
        return path

    def predict(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        frames = payload.get("frames")
        if frames:
            return self._predict_on_frames(frames, payload)
        image = payload.get("image")
        if image is None:
            raise ValueError("mvssnet adapter requires 'image' or 'frames'")
        if self.backend == "native" and self._model is not None:
            try:
                return self._predict_native(image, payload)
            except Exception as exc:
                logger.warning("MVSS-Net native inference failed (%s); using heuristic", exc)
        return self._predict_heuristic(image, payload)

    # -- video ------------------------------------------------------------ #
    def _predict_on_frames(self, frames: List[Any], payload: Dict[str, Any]) -> Dict[str, Any]:
        """Run the localiser over sampled frames and aggregate the results.

        MVSS-Net is a *spatial* tamper localiser, so for video it is applied
        frame by frame. Running a ResNet-50 over every sampled frame would
        cost minutes, so the frames are sub-sampled to a fixed budget that
        still spans the whole clip.
        """
        from services.image_forensics.frame_budget import (
            aggregate_frame_scores,
            frame_image,
            select_frames,
        )

        times = payload.get("frame_times") or list(range(len(frames)))
        indices = select_frames(frames)
        per_frame: List[Dict[str, Any]] = []
        best_index = 0
        best_score = -1.0
        best_mask = None
        stem = payload.get("stem", "mvssnet")

        for position, index in enumerate(indices):
            image = frame_image(frames[index])
            local = {**payload, "stem": f"{stem}_f{index}"}
            if self.backend == "native" and self._model is not None:
                try:
                    raw = self._predict_native(image, local)
                except Exception as exc:
                    logger.warning(
                        "MVSS-Net native frame inference failed (%s); using heuristic", exc
                    )
                    raw = self._predict_heuristic(image, local)
            else:
                raw = self._predict_heuristic(image, local)
            per_frame.append(
                {
                    "time": round(
                        float(times[index]) if index < len(times) else float(index), 3
                    ),
                    "fake_score": round(float(raw.get("fake_score", 0.0)), 6),
                    "reliability": round(float(raw.get("reliability_score", 0.0)), 6),
                }
            )
            if raw.get("fake_score", 0.0) > best_score:
                best_score = float(raw.get("fake_score", 0.0))
                best_index = index
                best_mask = raw.get("_mask")
                best_position = position

        fake, peak, reliability = aggregate_frame_scores(per_frame)

        artifacts: List[str] = []
        mask_uri = heatmap_uri = None
        out_dir = payload.get("artifact_dir")
        if out_dir is not None and best_mask is not None:
            from services.image_forensics.mask_processor import save_mask_artifacts

            uris = save_mask_artifacts(
                best_mask, Path(out_dir), f"{stem}_frame{best_index}"
            )
            mask_uri = uris.get("mask_uri")
            heatmap_uri = uris.get("heatmap_uri")
            artifacts.extend(uris.values())

        timeline = [
            {"time": e["time"], "score": e["fake_score"], "peak": e["fake_score"]}
            for e in per_frame
        ]
        return {
            "fake_score": clamp(fake),
            "localization_score": peak,
            "reliability_score": clamp(reliability),
            "confidence": clamp(fake * reliability),
            "mask_uri": mask_uri,
            "heatmap_uri": heatmap_uri,
            "overlay_uri": (locals().get("uris") or {}).get("overlay_uri"),
            "overlay_uri": (locals().get("uris") or {}).get("overlay_uri"),
            "artifacts": artifacts,
            "timeline": timeline,
            "metrics": {
                "mean_prob": round(fake, 6),
                "peak_prob": round(peak, 6),
                "frames_analyzed": len(per_frame),
                "frames_available": len(frames),
                "best_frame_index": best_index,
            },
        }

    def _resolve_scales(self, payload: Dict[str, Any]) -> List[int]:
        """Return input square sizes for this call.

        ``scale_policy`` (payload overrides ``models.yaml``):
          * ``single`` / omitted → ``[512]`` (upstream default)
          * ``multi`` → ``[384, 512, 768]`` (or ``options.multi_scales``)
          * explicit ``scales`` list in payload always wins
        """
        raw = payload.get("scales")
        if raw:
            return [int(s) for s in raw]
        policy = str(
            payload.get("scale_policy") or self.options.get("scale_policy", "single")
        ).strip().lower()
        if policy in ("multi", "multiscale", "multi_scale"):
            cfg = self.options.get("multi_scales") or [384, 512, 768]
            return [int(s) for s in cfg]
        return [int(self.options.get("input_size", 512))]

    def _forward_square(self, rgb01: np.ndarray, size: int, out_hw: tuple) -> np.ndarray:
        """One MVSS forward at ``size×size``; return mask resized to ``out_hw`` (H,W)."""
        import cv2
        import torch

        resized = cv2.resize(rgb01, (size, size), interpolation=cv2.INTER_LINEAR)
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        normalized = (resized - mean) / std
        tensor = torch.from_numpy(normalized.transpose(2, 0, 1)[None, ...]).float().to(self.device)
        with torch.no_grad():
            out = self._model(tensor)
        logits = out[1] if isinstance(out, (tuple, list)) and len(out) >= 2 else out
        if isinstance(logits, (tuple, list)):
            logits = logits[0]
        mask = torch.sigmoid(logits)[0, 0].detach().cpu().numpy()
        return cv2.resize(mask, (out_hw[1], out_hw[0]), interpolation=cv2.INTER_LINEAR)

    @staticmethod
    def _fuse_scale_masks(masks: List[np.ndarray], how: str = "max") -> np.ndarray:
        if len(masks) == 1:
            return masks[0]
        stack = np.stack(masks, axis=0)
        if how == "mean":
            return stack.mean(axis=0).astype(np.float32)
        return stack.max(axis=0).astype(np.float32)

    def _predict_native(self, image: np.ndarray, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Run the upstream MVSS-Net network.

        Upstream contract (``dong03/MVSS-Net``):
          * the network is ``models/mvssnet.py::get_mvss``,
          * the input is a square RGB image normalised with ImageNet stats,
          * the model returns ``(edge, outputs)``; tamper prob = sigmoid(outputs).

        M2-1b: ``scale_policy=multi`` runs several square sizes and max-fuses
        the localisation maps (payload may override). Default remains single 512.
        """
        rgb = np.asarray(image, dtype=np.float32)
        if float(rgb.max()) > 1.5:
            rgb = rgb / 255.0
        out_hw = (int(image.shape[0]), int(image.shape[1]))
        scales = self._resolve_scales(payload)
        fuse_how = str(
            payload.get("scale_fuse") or self.options.get("scale_fuse", "max")
        ).lower()

        masks = [self._forward_square(rgb, size, out_hw) for size in scales]
        mask = self._fuse_scale_masks(masks, how=fuse_how)

        peak = clamp(float(mask.max()) if mask.size else 0.0)
        # Image-level score: the upstream evaluation uses the maximum of the
        # segmentation map, plus the fraction of confidently flagged pixels.
        coverage = float((mask > 0.5).mean()) if mask.size else 0.0
        fake = clamp(0.5 * peak + 0.5 * min(1.0, coverage * 4.0))
        per_peak = [clamp(float(m.max()) if m.size else 0.0) for m in masks]

        artifacts: List[str] = []
        mask_uri = heatmap_uri = None
        out_dir = payload.get("artifact_dir")
        if out_dir is not None:
            from services.image_forensics.mask_processor import save_mask_artifacts

            uris = save_mask_artifacts(mask, Path(out_dir), payload.get("stem", "mvssnet"), image=rgb)
            mask_uri = uris.get("mask_uri")
            heatmap_uri = uris.get("heatmap_uri")
            artifacts.extend(uris.values())

        policy = "multi" if len(scales) > 1 else "single"
        return {
            "fake_score": clamp(0.5 * fake + 0.5 * peak),
            "localization_score": peak,
            "reliability_score": 0.8,
            "confidence": clamp((0.5 * fake + 0.5 * peak) * 0.8),
            "mask_uri": mask_uri,
            "heatmap_uri": heatmap_uri,
            "overlay_uri": (locals().get("uris") or {}).get("overlay_uri"),
            "artifacts": artifacts,
            "metrics": {
                "mean_prob": round(fake, 6),
                "peak_prob": round(peak, 6),
                "scale_policy": policy,
                "scales": list(scales),
                "scale_fuse": fuse_how,
                "per_scale_peak": [round(p, 6) for p in per_peak],
            },
            "_mask": mask,
        }

    @staticmethod
    def _extract_prob(out: Any, shape) -> np.ndarray:
        import torch

        if isinstance(out, (tuple, list)):
            out = out[0]
        if isinstance(out, dict):
            out = out.get("pred", list(out.values())[0])
        if hasattr(out, "sigmoid"):
            out = out.sigmoid()
        arr = out.detach().float().cpu().numpy()
        while arr.ndim > 2:
            arr = arr[0]
        import cv2

        return cv2.resize(arr.astype(np.float32), (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR)

    def _predict_heuristic(self, image: np.ndarray, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Multi-view multi-scale heuristic: colour + noise + saturation views."""
        rgb = np.asarray(image, dtype=np.float32)
        gray = rgb.mean(axis=2)
        hsv = _to_hsv(rgb)

        views = []
        import cv2

        noise = np.abs(gray - cv2.medianBlur(gray.astype(np.uint8), 3).astype(np.float32))
        views.append(_zscore_map(noise))
        views.append(_zscore_map(hsv[:, :, 1]))
        sat_view = _zscore_map(np.std(rgb, axis=2))
        views.append(sat_view)
        views.append(_zscore_map(cv2.Laplacian(gray, cv2.CV_32F)))

        mask = np.clip(np.mean(views, axis=0), 0.0, 1.0)
        mask = cv2.GaussianBlur(mask, (5, 5), 0)
        fake = clamp(float(mask.mean()) * 1.8)
        peak = clamp(float(mask.max()))

        artifacts: List[str] = []
        mask_uri = heatmap_uri = None
        out_dir = payload.get("artifact_dir")
        if out_dir is not None:
            from services.image_forensics.mask_processor import save_mask_artifacts

            uris = save_mask_artifacts(mask, Path(out_dir), payload.get("stem", "mvssnet"), image=rgb)
            mask_uri = uris.get("mask_uri")
            heatmap_uri = uris.get("heatmap_uri")
            artifacts.extend(uris.values())

        return {
            "fake_score": clamp(0.6 * fake + 0.4 * peak),
            "localization_score": peak,
            "reliability_score": 0.45,
            "confidence": clamp(0.6 * fake + 0.4 * peak),
            "mask_uri": mask_uri,
            "heatmap_uri": heatmap_uri,
            "overlay_uri": (locals().get("uris") or {}).get("overlay_uri"),
            "artifacts": artifacts,
            "warnings": ["MVSS-Net native weights unavailable; using multi-view heuristic"],
            "metrics": {"views": 4, "mean_prob": round(float(mask.mean()), 6)},
        }


def _to_hsv(rgb: np.ndarray) -> np.ndarray:
    import cv2

    return cv2.cvtColor(np.clip(rgb, 0, 255).astype(np.uint8), cv2.COLOR_RGB2HSV).astype(np.float32)


def _zscore_map(arr: np.ndarray) -> np.ndarray:
    import cv2

    h, w = arr.shape[:2]
    block = max(16, min(h, w) // 16)
    rows, cols = max(1, h // block), max(1, w // block)
    stats = np.zeros((rows, cols), dtype=np.float64)
    for r in range(rows):
        for c in range(cols):
            tile = arr[r * block: (r + 1) * block, c * block: (c + 1) * block]
            stats[r, c] = float(tile.mean()) if tile.size else 0.0
    med = float(np.median(stats)) + 1e-6
    mad = float(np.median(np.abs(stats - med))) + 1e-6
    z = np.abs(stats - med) / (1.4826 * mad)
    score = np.clip(z / 3.0, 0.0, 1.0)
    return cv2.resize(score.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
