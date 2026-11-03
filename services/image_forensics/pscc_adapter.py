"""PSCC-Net adapter (proteus1991/PSCC-Net).

Progressive spatio-channel correlation network for splicing / copy-move /
removal / inpainting localisation.

Native mode requires the upstream repository under ``models/psccnet``; the
three upstream checkpoints (``HRNet``, ``NLCDetection``, ``DetectionHead``)
are read from ``models/psccnet/checkpoint/``.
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


class _PSCCNet:
    """Container bundling the three upstream PSCC-Net modules.

    Mirrors the upstream ``test.py`` call order: the HRNet backbone produces
    the multi-scale features, the NLC head turns them into a localisation
    mask and the detection head classifies the whole image.
    """

    def __init__(self, backbone: Any, seg_head: Any, cls_head: Any, args: Any) -> None:
        super().__init__()
        self.backbone = backbone
        self.seg_head = seg_head
        self.cls_head = cls_head
        self.args = args

    def eval(self) -> None:
        self.backbone.eval()
        self.seg_head.eval()
        self.cls_head.eval()

    def to(self, device: Any) -> "_PSCCNet":
        self.backbone.to(device)
        self.seg_head.to(device)
        self.cls_head.to(device)
        return self

    def forward(self, image: Any) -> Dict[str, Any]:
        import torch
        import torch.nn.functional as F

        features = self.backbone(image)
        # Upstream ``test.py`` uses the first progressive mask only; the other
        # three are the intermediate scales the head is trained to refine from.
        mask = self.seg_head(features)[0]
        mask = F.interpolate(
            mask,
            size=(image.size(2), image.size(3)),
            mode="bilinear",
            align_corners=True,
        )
        logits = self.cls_head(features)
        return {"mask": mask, "logits": logits}

    def __call__(self, image: Any) -> Dict[str, Any]:
        return self.forward(image)


class PSCCNetAdapter(ForensicModelAdapter):
    name = "psccnet"
    modality = Modality.IMAGE
    default_backend = "native"
    supported_backends = ("native", "heuristic")

    def _load_native(self) -> Any:
        repo = self._repo_path()
        if repo is None:
            raise RuntimeError("PSCC-Net repository not vendored at models/psccnet")

        model = self._build_network(repo)
        model.eval()
        if self.device != "cpu":
            model = model.to(self.device)
        logger.info("PSCC-Net: loaded native network from %s", repo)
        return model

    @staticmethod
    def _build_network(repo: Path) -> Any:
        """Build the upstream PSCC-Net triple.

        Upstream contract (``proteus1991/PSCC-Net``):
          * ``models/seg_hrnet.py::get_seg_model``  -> HRNet backbone,
          * ``models/NLCDetection.py::NLCDetection`` -> localisation head,
          * ``models/detection_head.py::DetectionHead`` -> classification head,
          * the three checkpoints live in ``checkpoint/<Name>_checkpoint``.

        The three modules are wrapped in a small container so the adapter can
        keep the upstream call signature (backbone -> heads).
        """
        import torch

        # The upstream PSCC-Net uses top-level ``models`` / ``utils`` package
        # names, which collide with the other vendored repositories. The
        # modules are therefore imported by file path with a dedicated
        # package prefix instead of being added to ``sys.path``.
        from services.image_forensics._pscc_loader import build_pscc_network

        return build_pscc_network(repo)

    def _repo_path(self) -> Optional[Path]:
        raw = self.spec.repo or "models/psccnet"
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
            raise ValueError("psccnet adapter requires 'image' or 'frames'")
        if self.backend == "native" and self._model is not None:
            try:
                return self._predict_native(image, payload)
            except Exception as exc:
                logger.warning("PSCC-Net native inference failed (%s); using heuristic", exc)
        return self._predict_heuristic(image, payload)

    # -- video ------------------------------------------------------------ #
    def _predict_on_frames(self, frames: List[Any], payload: Dict[str, Any]) -> Dict[str, Any]:
        """Run the localiser over sampled frames and aggregate the results.

        PSCC-Net localises tampering spatially, so for video it is applied
        frame by frame. The HRNet backbone is expensive, so the frames are
        sub-sampled to a fixed budget that still spans the whole clip.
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
        stem = payload.get("stem", "psccnet")

        for index in indices:
            image = frame_image(frames[index])
            local = {**payload, "stem": f"{stem}_f{index}"}
            if self.backend == "native" and self._model is not None:
                try:
                    raw = self._predict_native(image, local)
                except Exception as exc:
                    logger.warning(
                        "PSCC-Net native frame inference failed (%s); using heuristic", exc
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

    def _predict_native(self, image: np.ndarray, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Run the upstream PSCC-Net triple.

        Upstream contract (``proteus1991/PSCC-Net`` ``utils/load_vdata.py``):
          * the input is an RGB image scaled to [0, 1] (no mean/std
            normalisation), shaped (1, 3, H, W),
          * the localisation head returns a (1, 1, H, W) mask of tampering
            logits,
          * the detection head returns a 2-class logit vector where class 1
            means *forged*.
        """
        import torch

        rgb = np.asarray(image, dtype=np.float32) / 255.0
        tensor = torch.from_numpy(rgb.transpose(2, 0, 1)[None, ...]).float().to(self.device)

        with torch.no_grad():
            out = self._model(tensor)

        mask_logits = out["mask"]
        mask = torch.sigmoid(mask_logits)[0, 0].detach().cpu().numpy()

        import cv2

        if mask.shape != image.shape[:2]:
            mask = cv2.resize(
                mask.astype(np.float32),
                (image.shape[1], image.shape[0]),
                interpolation=cv2.INTER_LINEAR,
            )

        # Whole-image classification: softmax over (authentic, forged).
        fake = 0.0
        logits = out.get("logits")
        if logits is not None:
            arr = logits.detach().float().cpu().numpy().reshape(-1)
            if arr.size >= 2:
                fake = float(1.0 / (1.0 + np.exp(-(float(arr[1]) - float(arr[0])))))

        peak = clamp(float(mask.max()) if mask.size else 0.0)
        coverage = float((mask > 0.5).mean()) if mask.size else 0.0
        spread = float(mask.std()) if mask.size else 0.0

        # The localisation head of this checkpoint is low-contrast: on many
        # images it returns a nearly flat map around ~0.5. "Everything above
        # 0.5" is not a finding, so a flat map yields no localisation evidence
        # instead of claiming the whole image was manipulated.
        localised = spread >= 0.01
        if not localised:
            coverage = 0.0

        # A completely flat map right at 0.5 also means the weights did not load
        # (this is exactly what the ``module.`` prefix bug produced). Refuse to
        # vote rather than emit a constant.
        if spread < 1e-5:
            return {
                "fake_score": 0.5,
                "localization_score": 0.0,
                "reliability_score": 0.0,
                "confidence": 0.0,
                "status": "inconclusive",
                "warnings": [
                    f"PSCC-Net 定位图完全无变化（std={spread:.2e}），判定为不可用"
                ],
                "metrics": {
                    "classification_fake": 0.0,
                    "peak_prob": round(peak, 6),
                    "tampered_area_ratio": 0.0,
                    "mask_std": round(spread, 8),
                    "native": True,
                },
            }

        artifacts: List[str] = []
        mask_uri = heatmap_uri = None
        out_dir = payload.get("artifact_dir")
        if out_dir is not None:
            from services.image_forensics.mask_processor import save_mask_artifacts

            uris = save_mask_artifacts(mask, Path(out_dir), payload.get("stem", "psccnet"), image=rgb)
            mask_uri = uris.get("mask_uri")
            heatmap_uri = uris.get("heatmap_uri")
            artifacts.extend(uris.values())

        # The classifier carries the decision; the localiser only contributes
        # when it actually produced a contrast map.
        loc = clamp(peak) if localised else 0.0
        score = clamp(0.8 * fake + 0.2 * loc) if localised else clamp(fake)

        return {
            "fake_score": score,
            "localization_score": loc,
            "reliability_score": 0.8 if localised else 0.72,
            "confidence": clamp(score * (0.8 if localised else 0.72)),
            "mask_uri": mask_uri,
            "heatmap_uri": heatmap_uri,
            "overlay_uri": (locals().get("uris") or {}).get("overlay_uri"),
            "artifacts": artifacts,
            "warnings": [] if localised else ["定位图对比度过低，仅给出整图分类判断"],
            "metrics": {
                "classification_fake": round(fake, 6),
                "peak_prob": round(peak, 6),
                "tampered_area_ratio": round(coverage, 6),
                "mask_std": round(spread, 6),
                "localised": localised,
                "native": True,
            },
            "_mask": mask,
        }

    @staticmethod
    def _extract_prob(out: Any, shape) -> np.ndarray:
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
        """Progressive correlation heuristic: detect duplicated blocks (copy-move)
        and boundary-inconsistent regions (splicing)."""
        import cv2

        rgb = np.asarray(image, dtype=np.float32)
        gray = rgb.mean(axis=2)
        h, w = gray.shape

        dup = self._duplicate_block_map(gray)
        boundary = self._boundary_map(gray)

        mask = np.clip(0.6 * dup + 0.4 * boundary, 0.0, 1.0)
        mask = cv2.GaussianBlur(mask, (5, 5), 0)
        fake = clamp(float(mask.mean()) * 1.6)
        peak = clamp(float(mask.max()))

        artifacts: List[str] = []
        mask_uri = heatmap_uri = None
        out_dir = payload.get("artifact_dir")
        if out_dir is not None:
            from services.image_forensics.mask_processor import save_mask_artifacts

            uris = save_mask_artifacts(mask, Path(out_dir), payload.get("stem", "psccnet"), image=rgb)
            mask_uri = uris.get("mask_uri")
            heatmap_uri = uris.get("heatmap_uri")
            artifacts.extend(uris.values())

        return {
            "fake_score": clamp(0.55 * fake + 0.45 * peak),
            "localization_score": peak,
            "reliability_score": 0.45,
            "confidence": clamp(0.55 * fake + 0.45 * peak),
            "mask_uri": mask_uri,
            "heatmap_uri": heatmap_uri,
            "overlay_uri": (locals().get("uris") or {}).get("overlay_uri"),
            "artifacts": artifacts,
            "warnings": ["PSCC-Net native weights unavailable; using correlation heuristic"],
            "metrics": {
                "duplicate_score": round(float(dup.mean()), 6),
                "boundary_score": round(float(boundary.mean()), 6),
            },
        }

    @staticmethod
    def _duplicate_block_map(gray: np.ndarray) -> np.ndarray:
        """Hash overlapping blocks to find near-duplicate (copy-move) regions."""
        import cv2

        h, w = gray.shape
        bs = max(16, min(h, w) // 12)
        step = max(4, bs // 2)
        hashes: Dict[bytes, List[Tuple[int, int]]] = {}
        small = cv2.resize(gray, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
        sh, sw = small.shape
        for y in range(0, max(1, sh - bs // 2), step):
            for x in range(0, max(1, sw - bs // 2), step):
                block = small[y: y + bs // 2, x: x + bs // 2]
                if block.size == 0:
                    continue
                key = block.astype(np.float32).round().astype(np.int16).tobytes()
                hashes.setdefault(key, []).append((x * 2, y * 2))

        dup_map = np.zeros((h, w), dtype=np.float32)
        matches = 0
        for positions in hashes.values():
            if len(positions) < 2:
                continue
            matches += len(positions) * (len(positions) - 1) // 2
            for i in range(len(positions)):
                for j in range(i + 1, len(positions)):
                    (x1, y1), (x2, y2) = positions[i], positions[j]
                    cv2.rectangle(dup_map, (x1, y1), (x1 + bs, y1 + bs), 1.0, -1)
                    cv2.rectangle(dup_map, (x2, y2), (x2 + bs, y2 + bs), 1.0, -1)
        dup_map = cv2.GaussianBlur(dup_map, (7, 7), 0)
        dup_map = np.clip(dup_map, 0, 1)
        if matches == 0:
            dup_map = np.zeros_like(dup_map)
        return dup_map

    @staticmethod
    def _boundary_map(gray: np.ndarray) -> np.ndarray:
        """Highlight hard splice boundaries (sharp local gradient ridges)."""
        import cv2

        grad = cv2.magnitude(
            cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3),
            cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3),
        )
        med = np.median(grad) + 1e-6
        mad = np.median(np.abs(grad - med)) + 1e-6
        z = (grad - med) / (1.4826 * mad)
        boundary = np.clip(z / 6.0, 0, 1).astype(np.float32)
        return cv2.GaussianBlur(boundary, (3, 3), 0)
