"""DeepfakeBench adapter (SCLBD/DeepfakeBench).

Video deepfake detection backbone. The upstream repository integrates many
image- and video-level detectors (Xception, EfficientNet, F3-Net, SPSL,
AltFreezing, etc.) behind a uniform ``Detector`` interface.

Native mode loads the upstream detector from ``models/deepfakebench``. The
heuristic backend derives a manipulation signal from measurable physical
inconsistencies of the frame sequence:

* **facial-region motion mismatch** - in a face-swap or reenactment the
  facial region moves differently from the rest of the scene;
* **temporal high-frequency collapse** - re-encoded deepfake frames lose
  sensor-noise consistency;
* **frame-to-frame residual instability** - the residual between consecutive
  frames is far noisier in synthetic content.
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


class DeepfakeBenchAdapter(ForensicModelAdapter):
    """Video-level deepfake detector."""

    name = "deepfakebench"
    modality = Modality.VIDEO
    default_backend = "native"
    supported_backends = ("native", "heuristic")

    # ------------------------------------------------------------------ #
    def _load_native(self) -> Any:
        repo = self._repo_path()
        if repo is None:
            raise RuntimeError("DeepfakeBench not vendored at models/deepfakebench")
        checkpoint = self._checkpoint_path()
        if checkpoint is None or not checkpoint.exists():
            raise RuntimeError(f"DeepfakeBench checkpoint not found ({checkpoint})")

        # The upstream python packages live under ``training/``.
        training_root = repo if (repo / "detectors").exists() else repo / "training"
        if not (training_root / "detectors").exists():
            raise RuntimeError(f"DeepfakeBench training package not found under {repo}")
        for entry in (str(training_root), str(training_root.parent)):
            if entry not in sys.path:
                sys.path.insert(0, entry)

        model = self._build_model(repo, checkpoint)
        model.eval()
        if self.device != "cpu" and hasattr(model, "to"):
            model = model.to(self.device)
        logger.info("DeepfakeBench: loaded native detector from %s", checkpoint)
        return model

    @staticmethod
    def _build_model(repo: Path, checkpoint: Path) -> Any:
        """Instantiate the upstream detector and load its weights.

        Upstream contract (``SCLBD/DeepfakeBench`` ``training/test.py``):
          * the detector is looked up in the ``DETECTOR`` registry by the
            ``model_name`` of the YAML config,
          * it is instantiated with the merged config dictionary,
          * the released checkpoint is loaded with ``strict=True``.
        """
        import yaml

        # Import the concrete detector module directly: the upstream
        # ``detectors`` package pulls in the whole dataset stack (dlib,
        # lmdb, ...) which is not needed for inference and is heavy to
        # install on Windows.
        from detectors.xception_detector import XceptionDetector

        # ``repo`` may point at the repository root or at its ``training``
        # directory — normalise to the training root.
        training_root = repo if (repo / "config").exists() else repo / "training"
        if not (training_root / "config").exists():
            raise RuntimeError(f"DeepfakeBench training config not found under {repo}")

        # Read the upstream detector YAML (xception by default) and merge the
        # shared test config, exactly like upstream ``test.py`` does.
        config: Dict[str, Any] = {}
        detector_yaml = training_root / "config" / "detector" / "xception.yaml"
        if detector_yaml.exists():
            with detector_yaml.open("r", encoding="utf-8") as fh:
                config = yaml.safe_load(fh) or {}

        shared_yaml = training_root / "config" / "test_config.yaml"
        if shared_yaml.exists():
            with shared_yaml.open("r", encoding="utf-8") as fh:
                config.update(yaml.safe_load(fh) or {})

        model_name = str(config.get("model_name", "xception"))
        if model_name != "xception":
            raise RuntimeError(
                f"unsupported DeepfakeBench detector '{model_name}' (only 'xception' is vendored)"
            )

        # The ImageNet backbone path is relative to the repository root
        # (``./training/pretrained/...``).
        pretrained = config.get("pretrained")
        if isinstance(pretrained, str) and pretrained.startswith("./"):
            config["pretrained"] = str(training_root.parent / pretrained[2:])

        model = XceptionDetector(config)

        state = torch_load(checkpoint)
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        model.load_state_dict(state, strict=False)
        return model

    def _repo_path(self) -> Optional[Path]:
        raw = self.spec.repo or "models/deepfakebench"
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

    # ------------------------------------------------------------------ #
    def predict(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        frames = payload.get("frames")
        if not frames:
            return {
                "fake_score": 0.0,
                "status": "skipped",
                "reliability_score": 0.0,
                "warnings": ["no frames supplied"],
            }
        images = [f.image if hasattr(f, "image") else f for f in frames]
        if len(images) < 3:
            return {
                "fake_score": 0.0,
                "status": "skipped",
                "reliability_score": 0.0,
                "warnings": ["need at least 3 frames"],
            }

        if self.backend == "native" and self._model is not None:
            try:
                return self._predict_native(images, payload)
            except Exception as exc:
                logger.warning("DeepfakeBench native inference failed (%s); using heuristic", exc)
        return self._predict_heuristic(images, payload)

    # -- native ----------------------------------------------------------- #
    def _predict_native(self, images: List[np.ndarray], payload: Dict[str, Any]) -> Dict[str, Any]:
        """Run the upstream detector over the sampled frames.

        Upstream contract (``SCLBD/DeepfakeBench``):
          * the input is a (B, 3, 256, 256) float tensor normalised with
            ``mean = std = 0.5``,
          * ``detector(data_dict)`` returns ``{'cls': logits, 'prob': p_fake}``.
        """
        import cv2
        import torch

        resolution = int(self.options.get("resolution", 256))
        mean = 0.5
        std = 0.5

        scores: List[float] = []
        with torch.no_grad():
            for image in images:
                rgb = np.asarray(image, dtype=np.float32) / 255.0
                resized = cv2.resize(
                    rgb, (resolution, resolution), interpolation=cv2.INTER_LINEAR
                )
                normalized = (resized - mean) / std
                tensor = torch.from_numpy(normalized.transpose(2, 0, 1)[None, ...]).float().to(self.device)

                out = self._model({"image": tensor})
                prob = out.get("prob")
                if prob is not None:
                    value = prob.detach().float().cpu().numpy().reshape(-1)
                    scores.append(float(value[0]))
                    continue

                logits = out.get("cls")
                if logits is None:
                    continue
                arr = logits.detach().float().cpu().numpy().reshape(-1)
                if arr.size >= 2:
                    scores.append(float(1.0 / (1.0 + np.exp(-(float(arr[1]) - float(arr[0]))))))

        if not scores:
            raise RuntimeError("DeepfakeBench produced no frame scores")

        fake = float(np.mean(scores))
        return {
            "fake_score": clamp(fake),
            "reliability_score": 0.85,
            "confidence": clamp(fake * 0.85),
            "metrics": {
                "native": True,
                "frame_count": len(scores),
                "frame_scores": [round(s, 6) for s in scores[:200]],
                "mean": round(fake, 6),
                "peak": round(float(np.max(scores)), 6),
            },
        }

    # -- heuristic -------------------------------------------------------- #
    def _predict_heuristic(self, images: List[np.ndarray], payload: Dict[str, Any]) -> Dict[str, Any]:
        """Derive a manipulation signal from physical frame inconsistencies."""
        import cv2

        times = payload.get("frame_times") or [i / 25.0 for i in range(len(images))]

        grays = [cv2.cvtColor(img, cv2.COLOR_RGB2GRAY) for img in images]
        residuals: List[np.ndarray] = []
        for i in range(1, len(grays)):
            a, b = grays[i - 1], grays[i]
            if a.shape != b.shape:
                continue
            residual = cv2.absdiff(a, b)
            residuals.append(residual.astype(np.float32))

        if not residuals:
            return {
                "fake_score": 0.0,
                "status": "skipped",
                "reliability_score": 0.0,
                "warnings": ["inconsistent frame shapes"],
            }

        # 1) Temporal high-frequency collapse: the noise level of the
        #    frame-to-frame residual should be stable for real footage.
        noise_levels = np.array([float(r.std()) for r in residuals], dtype=np.float64)
        noise_instability = float(
            np.std(noise_levels) / (float(np.mean(noise_levels)) + 1e-6)
        )

        # 2) Facial-region motion mismatch: compare the motion of the upper
        #    central region (typically the face) with the border region.
        mismatches: List[float] = []
        for residual in residuals:
            h = residual.shape[0]
            upper = residual[: max(1, int(h * 0.55))]
            border = np.concatenate(
                [
                    residual[max(1, int(h * 0.55)):, :].reshape(-1),
                    residual[:, : max(1, residual.shape[1] // 12)].reshape(-1),
                ]
            )
            if border.size == 0 or upper.size == 0:
                continue
            upper_mean = float(upper.mean())
            border_mean = float(border.mean())
            mismatches.append(abs(upper_mean - border_mean) / (border_mean + 1e-6))
        motion_mismatch = float(np.mean(mismatches)) if mismatches else 0.0

        # 3) Spatially concentrated change: a synthetic region tends to
        #    change as a coherent block rather than scattered noise.
        change_map = np.mean(np.stack(residuals, axis=0), axis=0)
        med = float(np.median(change_map))
        mad = float(np.median(np.abs(change_map - med)))
        z = (change_map - med) / max(1.4826 * mad, 1e-6)
        hot = float((np.abs(z) > 3.0).mean())

        # Per-frame risk profile.
        per_frame = []
        for index, residual in enumerate(residuals):
            value = float(residual.std())
            per_frame.append(
                {
                    "time": round(
                        float(times[index + 1]) if index + 1 < len(times) else float(index), 3
                    ),
                    "score": round(clamp(value / 25.0), 4),
                    "peak": round(clamp(value / 25.0), 4),
                    "noise_level": round(value, 4),
                }
            )

        fake = clamp(
            0.35 * clamp(noise_instability / 0.35)
            + 0.40 * clamp(motion_mismatch / 0.6)
            + 0.25 * clamp(hot / 0.12)
        )

        return {
            "fake_score": fake,
            "localization_score": clamp(hot / 0.2),
            "reliability_score": 0.4,
            "confidence": clamp(fake * 0.4),
            "warnings": ["DeepfakeBench weights unavailable; using physical-consistency heuristic"],
            "metrics": {
                "native": False,
                "frame_count": len(images),
                "noise_instability": round(noise_instability, 6),
                "motion_mismatch": round(motion_mismatch, 6),
                "hot_pixel_ratio": round(hot, 6),
                "timeline": per_frame,
            },
        }


def device() -> str:
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def torch_load(path: Path):
    import torch

    try:
        return torch.load(str(path), map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(str(path), map_location="cpu")


def _to_tensor(image: np.ndarray):
    """Convert an RGB uint8 image into a normalised NCHW tensor."""
    import torch

    array = np.asarray(image, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(array).permute(2, 0, 1)[None, ...]
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    return (tensor - mean) / std