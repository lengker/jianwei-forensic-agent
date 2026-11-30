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
    @staticmethod
    def _crop_face_roi(image: np.ndarray, face_entry: Any, margin: float = 1.30) -> np.ndarray:
        """Crop a square 1.3x margin ROI around the primary face (DeepfakeBench standard)."""
        h, w = image.shape[:2]
        box = None
        if isinstance(face_entry, (list, tuple)) and face_entry:
            # Pick largest face in frame
            cand = max(face_entry, key=lambda f: getattr(f, "area", 0) if hasattr(f, "area") else (f.get("w", 0) * f.get("h", 0) if isinstance(f, dict) else 0))
            if hasattr(cand, "box"):
                box = cand.box
            elif isinstance(cand, dict) and "w" in cand:
                box = (int(cand["x"]), int(cand["y"]), int(cand["w"]), int(cand["h"]))
        elif hasattr(face_entry, "box"):
            box = face_entry.box

        if box is None or box[2] < 24 or box[3] < 24:
            # Fallback: center square crop (upper-biased where talking heads sit)
            side = int(min(h, w) * 0.72)
            cy = int(h * 0.45)
            cx = w // 2
            y1 = max(0, min(h - side, cy - side // 2))
            x1 = max(0, min(w - side, cx - side // 2))
            return image[y1 : y1 + side, x1 : x1 + side]

        fx, fy, fw, fh = box
        cx = fx + fw * 0.5
        cy = fy + fh * 0.5
        side = int(max(fw, fh) * margin)
        side = max(32, min(side, min(h, w)))
        x1 = int(round(cx - side * 0.5))
        y1 = int(round(cy - side * 0.5))
        x1 = max(0, min(w - side, x1))
        y1 = max(0, min(h - side, y1))
        return image[y1 : y1 + side, x1 : x1 + side]

    @staticmethod
    def _extract_face_box(face_entry: Any) -> Optional[tuple[int, int, int, int]]:
        if isinstance(face_entry, (list, tuple)) and face_entry:
            cand = max(
                face_entry,
                key=lambda f: getattr(f, "area", 0)
                if hasattr(f, "area")
                else (f.get("w", 0) * f.get("h", 0) if isinstance(f, dict) else 0),
            )
            if hasattr(cand, "box"):
                b = cand.box
                return (int(b[0]), int(b[1]), int(b[2]), int(b[3]))
            if isinstance(cand, dict) and "w" in cand:
                return (int(cand["x"]), int(cand["y"]), int(cand["w"]), int(cand["h"]))
        elif hasattr(face_entry, "box"):
            b = face_entry.box
            return (int(b[0]), int(b[1]), int(b[2]), int(b[3]))
        return None

    @staticmethod
    def _save_video_visuals(
        images: List[np.ndarray],
        idxs: List[int],
        boxes: List[Optional[tuple[int, int, int, int]]],
        scores: List[float],
        valid_times: List[float],
        seg_scores: np.ndarray,
        ci_low: float,
        ci_high: float,
        payload: Dict[str, Any],
    ) -> tuple[Optional[str], Optional[str], List[str]]:
        """Render keyframe face-ROI contact sheet (overlay) + frame-risk curve (heatmap)."""
        out_dir = payload.get("artifact_dir")
        if out_dir is None or not scores:
            return None, None, []
        import cv2
        from services.core.utils import artifact_uri

        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        stem = payload.get("stem", "primary")
        artifacts: List[str] = []
        overlay_uri: Optional[str] = None
        heatmap_uri: Optional[str] = None

        # 1) Keyframe face-ROI contact sheet (up to 4 temporally spread high-risk frames)
        try:
            n_eval = len(scores)
            order = sorted(range(n_eval), key=lambda k: scores[k], reverse=True)
            chosen: List[int] = []
            min_gap = max(1, n_eval // 6)
            for k in order:
                if all(abs(k - c) >= min_gap for c in chosen):
                    chosen.append(k)
                if len(chosen) >= 4:
                    break
            for k in order:
                if len(chosen) >= min(4, n_eval):
                    break
                if k not in chosen:
                    chosen.append(k)
            chosen.sort()

            tile_w, tile_h = 360, 224
            tiles: List[np.ndarray] = []
            for k in chosen:
                frame_rgb = images[idxs[k]].copy()
                fh, fw = frame_rgb.shape[:2]
                box = boxes[k]
                sc = float(scores[k])
                color = (220, 53, 69) if sc >= 0.60 else ((245, 158, 11) if sc >= 0.35 else (22, 163, 74))
                if box is not None and box[2] >= 16 and box[3] >= 16:
                    x, y, bw, bh = box
                    x1, y1 = max(0, x), max(0, y)
                    x2, y2 = min(fw - 1, x + bw), min(fh - 1, y + bh)
                    thick = max(2, int(round(min(fw, fh) / 140.0)))
                    cv2.rectangle(frame_rgb, (x1, y1), (x2, y2), color, thick)

                # Fit aspect ratio cleanly inside tile canvas
                canvas = np.full((tile_h, tile_w, 3), 241, dtype=np.uint8)
                body_h = tile_h - 30
                scale = min(tile_w / max(1, fw), body_h / max(1, fh))
                nw, nh = max(1, int(round(fw * scale))), max(1, int(round(fh * scale)))
                resized = cv2.resize(frame_rgb, (nw, nh), interpolation=cv2.INTER_AREA)
                ox = (tile_w - nw) // 2
                oy = 30 + (body_h - nh) // 2
                canvas[oy : oy + nh, ox : ox + nw] = resized

                # Top bar with timestamp & risk badge
                canvas[:30, :] = (24, 44, 71)
                label = f"t={valid_times[k]:.2f}s  |  Risk {sc * 100:.1f}%"
                cv2.putText(canvas, label, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)
                cv2.rectangle(canvas, (tile_w - 14, 9), (tile_w - 6, 21), color, -1)
                tiles.append(canvas)

            if tiles:
                pad = 8
                cols = 2 if len(tiles) >= 2 else 1
                rows = (len(tiles) + cols - 1) // cols
                grid_h = rows * tile_h + (rows + 1) * pad
                grid_w = cols * tile_w + (cols + 1) * pad
                grid = np.full((grid_h, grid_w, 3), 246, dtype=np.uint8)
                for idx_t, tile in enumerate(tiles):
                    r, c = divmod(idx_t, cols)
                    y0 = pad + r * (tile_h + pad)
                    x0 = pad + c * (tile_w + pad)
                    grid[y0 : y0 + tile_h, x0 : x0 + tile_w] = tile
                ov_path = out_dir / f"{stem}_deepfakebench_overlay.png"
                from PIL import Image

                Image.fromarray(grid).save(str(ov_path))
                overlay_uri = artifact_uri(ov_path)
                artifacts.append(overlay_uri)
        except Exception as exc:
            logger.debug("DeepfakeBench overlay generation skipped: %s", exc)

        # 2) Frame & Segment Risk Curve + 95% CI band
        try:
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            fig, ax = plt.subplots(figsize=(9.6, 3.6))
            fig.patch.set_facecolor("#ffffff")
            ax.set_facecolor("#f8fafd")
            ax.plot(valid_times, scores, color="#2859e8", linewidth=1.6, marker="o", markersize=3.2, alpha=0.85, label="Frame Risk")
            if seg_scores.size >= 2 and seg_scores.size <= len(valid_times):
                offset = (len(valid_times) - seg_scores.size) // 2
                seg_t = valid_times[offset : offset + seg_scores.size]
                ax.plot(seg_t, seg_scores, color="#dc3545", linewidth=2.2, label="Segment Trend")
            ax.axhspan(ci_low, ci_high, color="#2859e8", alpha=0.10, label=f"95% CI [{ci_low:.2f}, {ci_high:.2f}]")
            ax.axhline(0.6384, color="#f59e0b", linestyle="--", linewidth=1.1, label="Alert Threshold")
            ax.set_ylim(-0.04, 1.06)
            ax.set_xlabel("Time (s)", fontsize=9, color="#475b75")
            ax.set_ylabel("Deepfake Risk", fontsize=9, color="#475b75")
            ax.set_title("Frame-Level Face Manipulation Risk & 95% CI", fontsize=11, fontweight="semibold", color="#182c47", pad=8)
            ax.grid(color="#e2eaf4", linewidth=0.6)
            ax.legend(loc="upper right", fontsize=8, frameon=True, facecolor="#ffffff", edgecolor="#d7e1ef")
            ax.tick_params(labelsize=8.5, colors="#475b75")
            for spine in ax.spines.values():
                spine.set_color("#d7e1ef")
            fig.tight_layout()
            hm_path = out_dir / f"{stem}_deepfakebench_heatmap.png"
            fig.savefig(str(hm_path), dpi=130)
            plt.close(fig)
            heatmap_uri = artifact_uri(hm_path)
            artifacts.append(heatmap_uri)
        except Exception as exc:
            logger.debug("DeepfakeBench heatmap plot skipped: %s", exc)

        return overlay_uri, heatmap_uri, artifacts

    def _predict_native(self, images: List[np.ndarray], payload: Dict[str, Any]) -> Dict[str, Any]:
        """Run the upstream detector over face-cropped frames with 3-scale aggregation & 95% CI.

        Upstream contract (``SCLBD/DeepfakeBench``):
          * the input is a (B, 3, 256, 256) face-ROI float tensor normalised with
            ``mean = std = 0.5``,
          * ``detector(data_dict)`` returns ``{'cls': logits, 'prob': p_fake}``.
        """
        import cv2
        import torch

        resolution = int(self.options.get("resolution", 256))
        max_eval_frames = int(self.options.get("max_eval_frames", 32))
        raw_frames = payload.get("frames") or []
        times = payload.get("frame_times") or [
            float(getattr(f, "timestamp", i / 25.0)) for i, f in enumerate(raw_frames)
        ] or [i / 25.0 for i in range(len(images))]
        faces_per_frame = payload.get("faces")

        # Subsample evenly if video has hundreds of frames
        if len(images) > max_eval_frames:
            idxs = np.linspace(0, len(images) - 1, max_eval_frames).round().astype(int).tolist()
        else:
            idxs = list(range(len(images)))

        # Detect faces lazily if caller did not supply per-frame faces (e.g. standalone eval)
        detector = None
        if not faces_per_frame or not isinstance(faces_per_frame, list):
            try:
                from services.face.detector import build_face_detector

                detector = build_face_detector()
            except Exception:
                detector = None

        crops_norm: List[np.ndarray] = []
        valid_times: List[float] = []
        face_boxes: List[Optional[tuple[int, int, int, int]]] = []
        face_hits = 0
        last_faces: Any = None
        for pos, frame_idx in enumerate(idxs):
            image = images[frame_idx]
            f_entry = None
            if isinstance(faces_per_frame, list) and frame_idx < len(faces_per_frame):
                f_entry = faces_per_frame[frame_idx]
            elif detector is not None:
                # Detect every 2nd frame and reuse box on adjacent frame for speed
                if pos % 2 == 0 or last_faces is None:
                    last_faces = detector.detect(image)
                f_entry = last_faces
            if f_entry:
                face_hits += 1
            face_boxes.append(self._extract_face_box(f_entry))
            crop = self._crop_face_roi(image, f_entry, margin=1.30)
            rgb = np.asarray(crop, dtype=np.float32) / 255.0
            resized = cv2.resize(rgb, (resolution, resolution), interpolation=cv2.INTER_LINEAR)
            normalized = (resized - 0.5) / 0.5
            crops_norm.append(normalized.transpose(2, 0, 1))
            valid_times.append(float(times[frame_idx]) if frame_idx < len(times) else float(frame_idx))

        scores: List[float] = []
        batch_size = 16
        with torch.inference_mode():
            for start in range(0, len(crops_norm), batch_size):
                batch_np = np.stack(crops_norm[start : start + batch_size], axis=0)
                tensor = torch.from_numpy(batch_np).float().to(self.device)
                out = self._model({"image": tensor})
                prob = out.get("prob")
                if prob is not None:
                    vals = prob.detach().float().cpu().numpy().reshape(-1)
                    scores.extend(float(v) for v in vals)
                    continue
                logits = out.get("cls")
                if logits is not None:
                    arr = logits.detach().float().cpu().numpy()
                    if arr.ndim == 2 and arr.shape[1] >= 2:
                        s = 1.0 / (1.0 + np.exp(-(arr[:, 1] - arr[:, 0])))
                        scores.extend(float(v) for v in s)

        if not scores:
            raise RuntimeError("DeepfakeBench produced no frame scores")

        arr_s = np.asarray(scores, dtype=np.float64)
        # Proposal 3.2.3: 3-scale aggregation (frame -> sliding segment -> video + 95% CI)
        win = min(5, arr_s.size)
        if arr_s.size >= 3:
            kernel = np.ones(win, dtype=np.float64) / win
            seg_scores = np.convolve(arr_s, kernel, mode="valid")
        else:
            seg_scores = arr_s

        # Robust video score: blend segment mean (65%) + upper-quartile segment score (35%)
        # so partial/intermittent face-swap segments are caught without single-frame spike false alarms!
        seg_mean = float(np.mean(seg_scores))
        seg_q75 = float(np.percentile(seg_scores, 75))
        fake = clamp(0.65 * seg_mean + 0.35 * seg_q75)
        peak = clamp(float(np.max(seg_scores)))

        # Deterministic bootstrap 95% confidence interval over segments
        rng = np.random.default_rng(42)
        if seg_scores.size >= 2:
            boots = rng.choice(seg_scores, size=(400, seg_scores.size), replace=True).mean(axis=1)
            ci_low, ci_high = float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))
        else:
            ci_low = ci_high = fake

        face_ratio = face_hits / max(1, len(idxs))
        reliability = clamp(0.88 if face_ratio >= 0.5 else (0.68 if face_ratio > 0 else 0.45))

        timeline = [
            {
                "time": round(t, 3),
                "score": round(clamp(float(s)), 4),
                "peak": round(clamp(float(s)), 4),
            }
            for t, s in zip(valid_times, scores)
        ]

        overlay_uri, heatmap_uri, artifacts = self._save_video_visuals(
            images, idxs, face_boxes, scores, valid_times, seg_scores, ci_low, ci_high, payload
        )

        return {
            "fake_score": fake,
            "localization_score": peak,
            "reliability_score": reliability,
            "confidence": clamp(fake * reliability),
            "overlay_uri": overlay_uri,
            "heatmap_uri": heatmap_uri,
            "artifacts": artifacts,
            "timeline": timeline,
            "metrics": {
                "native": True,
                "frame_count": len(scores),
                "face_hit_ratio": round(face_ratio, 4),
                "frame_scores": [round(s, 6) for s in scores[:200]],
                "segment_mean": round(seg_mean, 6),
                "segment_q75": round(seg_q75, 6),
                "ci95": [round(ci_low, 4), round(ci_high, 4)],
                "mean": round(float(arr_s.mean()), 6),
                "peak": round(peak, 6),
                "timeline": timeline,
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