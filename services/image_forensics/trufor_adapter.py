"""TruFor adapter (grip-unina/TruFor).

Native mode
-----------
Expects the upstream repository vendored at ``models/trufor`` exposing a
``TruFor`` class with a ``load_state_dict``-compatible checkpoint:

    models/trufor/
        network/...            # upstream code
        weights/trufor_ph2.pth

The adapter builds the network lazily, runs the RGB+noise input pair that
TruFor expects and decodes the three upstream outputs (map, pred, confidence).

Heuristic mode
--------------
Runs a noise-residual / JPEG-artifact inconsistency analysis producing a
tampering localisation map, an integrity score and a reliability map, so the
platform stays functional before weights are downloaded.
"""

from __future__ import annotations

import os
import sys
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from schemas.forensic_result import Modality
from services.core.adapters import ForensicModelAdapter
from services.core.logging import get_logger
from services.core.utils import artifact_uri, clamp, imwrite

logger = get_logger(__name__)

#: Guards the one-off matplotlib import.
_matplotlib_lock = threading.Lock()
_matplotlib_ready = False

#: Serialises the process-wide working-directory switch that the upstream
#: build requires.
_chdir_lock = threading.RLock()

# Resize policies for the network input (payload / models.yaml ``resize_policy``).
# ``none``            — feed the original RGB (upstream test.py behaviour).
# ``short_side_512``  — scale so min(H,W)=512, then pad to a multiple of 32.
# ``min_side_512``    — only upscale when min(H,W)<512, then pad to ×32.
# ``native_grid8``    — M2-1c: no scale; pad only to a multiple of 8 (JPEG grid).
RESIZE_POLICIES = ("none", "short_side_512", "min_side_512", "native_grid8", "pad32")


def prepare_trufor_input(
    rgb_u8: np.ndarray,
    policy: str = "none",
    *,
    target_short: int = 512,
    align: int = 32,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Prepare an RGB uint8/float image for TruFor; return float[0,1] + meta.

    Meta keys let callers map localisation maps back to the original canvas:
    ``scale``, ``pad`` (top, left, bottom, right), ``orig_hw``, ``input_hw``,
    ``policy``. Mask restore = crop pad → resize to ``orig_hw``.
    """
    import cv2

    arr = np.asarray(rgb_u8)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"TruFor expects HxWx3 RGB, got shape={getattr(arr, 'shape', None)}")
    if arr.dtype != np.float32 and arr.dtype != np.float64:
        rgb = arr.astype(np.float32) / 255.0
    else:
        rgb = arr.astype(np.float32)
        if float(rgb.max()) > 1.5:
            rgb = rgb / 255.0

    policy = str(policy or "none").strip().lower()
    if policy not in RESIZE_POLICIES:
        raise ValueError(f"unknown resize_policy={policy!r}; expected one of {RESIZE_POLICIES}")

    orig_h, orig_w = int(rgb.shape[0]), int(rgb.shape[1])
    min_side = min(orig_h, orig_w)
    scale = 1.0
    work = rgb
    # native_grid8: JPEG 8×8 alignment, no resampling (opposite of short_side_512).
    # Default align kwarg is 32 (SegFormer); when caller did not override, use 8.
    if policy == "native_grid8":
        effective_align = 8 if int(align) == 32 else int(align)
    else:
        effective_align = int(align)

    need_scale = False
    if policy == "short_side_512" and min_side != target_short:
        need_scale = True
    elif policy == "min_side_512" and min_side < target_short:
        need_scale = True

    if need_scale:
        scale = float(target_short) / float(min_side)
        new_w = max(1, int(round(orig_w * scale)))
        new_h = max(1, int(round(orig_h * scale)))
        interp = cv2.INTER_CUBIC if scale > 1.0 else cv2.INTER_AREA
        work = cv2.resize(work, (new_w, new_h), interpolation=interp)

    h, w = int(work.shape[0]), int(work.shape[1])
    # ``none`` stays bit-exact with upstream test.py (arbitrary H×W, no pad).
    # Scaled / grid policies pad so stages (and JPEG blocks) stay aligned.
    #
    # ``pad32`` pads to a multiple of 32 *without* resampling, using a
    # reflect-mode pad. Feeding a size the backbone cannot tile (400 px, say)
    # makes the final feature map get folded back by the resize, which paints a
    # hot band along the right/bottom border: measured on a clean 400×400 image,
    # the rightmost 3 columns averaged 0.278 vs 0.019 in the interior — the
    # vertical glow visible in the localisation heat-map.
    pad_h = pad_w = 0
    if policy != "none":
        pad_h = (effective_align - (h % effective_align)) % effective_align
        pad_w = (effective_align - (w % effective_align)) % effective_align
        if pad_h or pad_w:
            if policy == "pad32":
                # Edge replication, not reflect: a mirrored copy creates a
                # visible seam that the network flags as tampering (measured:
                # reflect padding left the right border at 0.336 vs 0.062 in the
                # interior). Replicating the last row/column keeps the padding
                # statistically featureless.
                work = np.pad(
                    work, ((0, pad_h), (0, pad_w), (0, 0)), mode="edge"
                )
            else:
                work = np.pad(
                    work, ((0, pad_h), (0, pad_w), (0, 0)), mode="constant", constant_values=0.0
                )

    meta: Dict[str, Any] = {
        "policy": policy,
        "orig_hw": [orig_h, orig_w],
        "scaled_hw": [h, w],
        "input_hw": [int(work.shape[0]), int(work.shape[1])],
        "scale": round(scale, 6),
        "pad": [0, 0, pad_h, pad_w],  # top, left, bottom, right
        "target_short": target_short,
        "align": effective_align,
    }
    return work, meta


def restore_trufor_map(amap: np.ndarray, meta: Dict[str, Any]) -> np.ndarray:
    """Map a network-resolution localisation/confidence map back to orig_hw."""
    import cv2

    if amap is None:
        return amap
    pad = meta.get("pad") or [0, 0, 0, 0]
    top, left, bottom, right = (int(x) for x in pad)
    h, w = amap.shape[:2]
    cropped = amap[top : h - bottom if bottom else h, left : w - right if right else w]
    orig_h, orig_w = meta["orig_hw"]
    if cropped.shape[0] == orig_h and cropped.shape[1] == orig_w:
        return cropped.astype(np.float32)
    return cv2.resize(cropped.astype(np.float32), (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)


def _preload_matplotlib() -> None:
    """Import matplotlib once, before any worker thread races for it.

    The upstream TruFor package selects the ``agg`` backend and imports
    ``matplotlib.pyplot`` while it builds the network. Two threads doing
    that at the same time can leave the module half initialised, which
    surfaces as ``partially initialized module 'matplotlib.pyplot' has no
    attribute 'switch_backend'``. Doing it here, once and early, removes
    the race entirely.
    """
    global _matplotlib_ready
    if _matplotlib_ready:
        return
    with _matplotlib_lock:
        if _matplotlib_ready:
            return
        try:
            import matplotlib

            matplotlib.use("agg")
            import matplotlib.pyplot  # noqa: F401
        except Exception as exc:  # pragma: no cover - defensive
            logger.warning("matplotlib preload failed: %s", exc)
        _matplotlib_ready = True


class _FakeArgs:
    """Minimal stand-in for the upstream ``argparse`` namespace.

    ``lib.config.update_config`` only reads ``experiment``, ``gpu`` and
    ``opts``; the adapter needs to select an experiment without running the
    upstream CLI.
    """

    def __init__(self, experiment: str = "trufor_ph3") -> None:
        self.experiment = experiment
        self.gpu = -1
        self.opts: List[str] = []


class TruForAdapter(ForensicModelAdapter):
    name = "trufor"
    modality = Modality.IMAGE
    default_backend = "native"
    supported_backends = ("native", "heuristic")

    # ------------------------------------------------------------------ #
    def _load_native(self) -> Any:
        repo = self._repo_path()
        if repo is None:
            raise RuntimeError("TruFor repository not vendored at models/trufor")

        checkpoint = self._checkpoint_path()
        if checkpoint is None or not checkpoint.exists():
            raise RuntimeError(f"TruFor checkpoint not found ({checkpoint})")

        # The upstream package imports ``matplotlib.pyplot`` while it is
        # being built. When several operators load their models in parallel
        # the concurrent import of matplotlib can deadlock or trip over a
        # partially initialised module, so the backend is selected and the
        # module imported once, up front.
        _preload_matplotlib()

        # Upstream layout (grip-unina/TruFor):
        #   TruFor_train_test/lib/models/cmx/builder_np_conf.py -> EncoderDecoder
        #   TruFor_train_test/lib/config/{trufor_ph2,trufor_ph3}.yaml
        # The network is built through the upstream ``get_model`` helper so the
        # config (backbone, decoders, Noiseprint++ weights) is honoured.
        pkg_root = self._upstream_root(repo)
        if str(pkg_root) not in sys.path:
            sys.path.insert(0, str(pkg_root))

        # The upstream config is selected by experiment name; ``trufor_ph3``
        # is the full detection network (localisation + confidence + detection)
        # and matches the released ``trufor.pth.tar`` checkpoint.
        experiment = str(self.options.get("experiment", "trufor_ph3"))

        # The YAML and the pretrained paths are relative to the upstream
        # package root, so the whole build has to run from there.
        # ``os.chdir`` is process-global, so the switch is serialised: a
        # concurrent operator would otherwise see the wrong working
        # directory and fail to resolve its own relative paths.
        cwd = os.getcwd()
        with _chdir_lock:
            os.chdir(pkg_root)
            try:
                from lib.config import config as trufor_config
                from lib.config import update_config
                from lib.utils import get_model

                update_config(trufor_config, _FakeArgs(experiment=experiment))
                model = get_model(trufor_config)
                state = torch_load(checkpoint)
                if isinstance(state, dict) and "state_dict" in state:
                    state = state["state_dict"]
                model.load_state_dict(state, strict=False)
            finally:
                os.chdir(cwd)

        model.eval()
        if self.device != "cpu":
            model = model.to(self.device)
        logger.info("TruFor: loaded native network from %s", checkpoint)
        return model

    @staticmethod
    def _upstream_root(repo: Path) -> Path:
        """Return the directory that must be on ``sys.path``.

        TruFor keeps its python package in ``TruFor_train_test/``; the config
        refers to the pretrained models with *relative* paths, so the process
        working directory also has to point there while the model is built.
        """
        for candidate in (repo / "TruFor_train_test", repo):
            if (candidate / "lib" / "models" / "cmx" / "builder_np_conf.py").exists():
                return candidate
        raise RuntimeError("TruFor upstream package not found (expected lib/models/cmx/builder_np_conf.py)")

    def _repo_path(self) -> Optional[Path]:
        raw = self.spec.repo or "models/trufor"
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
        if frames:
            return self._predict_on_frames(frames, payload)
        image = payload.get("image")
        if image is None:
            raise ValueError("trufor adapter requires 'image' or 'frames'")
        if self.backend == "native" and self._model is not None:
            try:
                return self._predict_native(image, payload)
            except Exception as exc:
                # The fallback is per call: the native path is retried on
                # the next request instead of being disabled for good.
                logger.warning(
                    "TruFor native inference failed (%s); using heuristic", exc
                )
        return self._predict_heuristic(image, payload)

    # -- video ------------------------------------------------------------ #
    def _predict_on_frames(self, frames: List[Any], payload: Dict[str, Any]) -> Dict[str, Any]:
        """Run the detector over sampled frames and aggregate the results.

        The frame with the strongest localisation response is used for the
        mask so the frontend can highlight the most suspicious moment. The
        frames are sub-sampled to a fixed budget: the SegFormer-B2 backbone
        costs roughly a second per frame, so analysing every sampled frame
        of a long clip would take minutes.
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
        stem = payload.get("stem", "trufor")

        for index in indices:
            image = frame_image(frames[index])
            local = {**payload, "stem": f"{stem}_f{index}"}
            if self.backend == "native" and self._model is not None:
                try:
                    raw = self._predict_native(image, local)
                except Exception as exc:
                    logger.warning(
                        "TruFor native frame inference failed (%s); using heuristic", exc
                    )
                    raw = self._predict_heuristic(image, local)
            else:
                raw = self._predict_heuristic(image, local)
            per_frame.append(
                {
                    "time": round(float(times[index]) if index < len(times) else float(index), 3),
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

            uris = save_mask_artifacts(best_mask, Path(out_dir), stem)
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
                "frame_count": len(per_frame),
                "frames_available": len(frames),
                "mean_frame_score": round(fake, 6),
                "peak_frame_score": round(peak, 6),
                "peak_frame_index": best_index,
            },
        }

    # -- native ----------------------------------------------------------- #
    def _predict_native(self, image: np.ndarray, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Run the upstream TruFor network.

        Upstream contract (``TruFor_train_test/test.py``):
          * input  : RGB float tensor in [0, 1], shape (1, 3, H, W)
          * output : ``pred, conf, det, np`` where
                     - ``pred`` is the (2, H, W) localisation logits,
                     - ``conf`` is the (1, H, W) confidence logits,
                     - ``det`` is the scalar detection logit.

        ``resize_policy`` (payload overrides ``models.yaml`` options):
          * ``none``           — original resolution (default; upstream behaviour)
          * ``short_side_512`` — scale min side to 512, pad to multiple of 32
          * ``min_side_512``   — upscale-only when min side < 512, then pad

        Caveat: Noiseprint++ is computed inside the network from the tensor we
        feed. Resizing before inference therefore changes the noiseprint; that
        is intentional for the M2-1 A/B and is recorded in ``metrics.resize_policy``.
        """
        import torch
        import torch.nn.functional as F

        policy = str(
            payload.get("resize_policy")
            or self.options.get("resize_policy", "none")
        )
        align = int(
            payload.get("resize_align")
            or self.options.get("resize_align", 32)
        )
        rgb, geo = prepare_trufor_input(image, policy, align=align)
        tensor = torch.from_numpy(rgb.transpose(2, 0, 1)[None, ...]).float().to(self.device)

        with torch.no_grad():
            out = self._model(tensor)
        pred, conf, det = self._decode_output(out)

        # Localisation map: softmax over the 2 classes, channel 1 = "tampered".
        mask = None
        if pred is not None:
            probs = F.softmax(pred, dim=1)
            mask = probs[0, 1].detach().cpu().numpy()

        # Confidence map: upstream applies a sigmoid.
        reliability_map = None
        if conf is not None:
            reliability_map = torch.sigmoid(conf)[0, 0].detach().cpu().numpy()

        # Whole-image detection score (upstream returns a raw logit).
        fake = 0.0
        if det is not None:
            fake = float(torch.sigmoid(det.reshape(-1)[0]).item())

        # Network-resolution maps → original canvas (undo pad + scale).
        if mask is not None:
            if mask.shape[:2] != tuple(geo["input_hw"]):
                mask = np.array(
                    F.interpolate(
                        torch.from_numpy(mask)[None, None],
                        size=tuple(geo["input_hw"]),
                        mode="bilinear",
                        align_corners=False,
                    )[0, 0].numpy()
                )
            mask = restore_trufor_map(mask, geo)
        if reliability_map is not None:
            if reliability_map.shape[:2] != tuple(geo["input_hw"]):
                reliability_map = np.array(
                    F.interpolate(
                        torch.from_numpy(reliability_map)[None, None],
                        size=tuple(geo["input_hw"]),
                        mode="bilinear",
                        align_corners=False,
                    )[0, 0].numpy()
                )
            reliability_map = restore_trufor_map(reliability_map, geo)

        # Localisation maps carry a convolution-border bias (measured on clean input:
# the outer band scores 5-15x the interior), which paints a bright frame around
# every heat-map and can push a clean image over the "suspicious" threshold.
        # The unreliable band is attenuated for scoring and display; the raw map
        # is still persisted for downstream analysis.
        mask_raw = None if mask is None else mask.copy()
        border_info: Dict[str, float] = {}
        extra_warnings: List[str] = []
        if mask is not None:
            from services.image_forensics.mask_processor import attenuate_border

            mask, border_info = attenuate_border(mask)
            if border_info.get("border_score_share", 0.0) > 0.5:
                extra_warnings.append(
                    f"定位图 {int(border_info.get('border_margin_px', 0))}px 边框带占全部响应 "
                    f"{border_info['border_score_share']:.0%}，已按不可靠处理（卷积边界效应）"
                )

        # Without a detection head, fall back to the area of the confident
        # localisation response (how much of the image is flagged as tampered).
        if det is None and mask is not None:
            fake = float((mask > 0.5).mean() * 2.0)

        reliability = 0.8
        if reliability_map is not None and reliability_map.size:
            reliability = float(reliability_map.mean())

        # Resolution adequacy is judged on the *network* input (after policy).
        # Upscaling a 256 px photo to 512 removes the thumbnail OOD penalty;
        # we still record the original short side for audit.
        net_min = int(min(geo["input_hw"]))
        orig_min = int(min(geo["orig_hw"]))
        adequacy = 1.0
        if net_min < 384:
            adequacy = max(0.45, net_min / 768.0)
            extra_warnings.append(
                f"输入短边 {net_min}px 低于 TruFor 标定区间（≥384px），可信度按 {adequacy:.2f} 折算"
            )
            reliability = clamp(reliability * adequacy)
        elif policy != "none" and orig_min < 384:
            extra_warnings.append(
                f"原图短边 {orig_min}px，已按 resize_policy={policy} 放大到网络输入 {geo['input_hw']}"
            )

        artifacts: List[str] = []
        mask_uri = heatmap_uri = None
        out_dir = payload.get("artifact_dir")
        if out_dir is not None and mask is not None:
            from services.image_forensics.mask_processor import save_mask_artifacts

            uris = save_mask_artifacts(mask, Path(out_dir), payload.get("stem", "trufor"), image=rgb)
            mask_uri = uris.get("mask_uri")
            heatmap_uri = uris.get("heatmap_uri")
            artifacts.extend(uris.values())

            if reliability_map is not None:
                rel_path = Path(out_dir) / f"{payload.get('stem', 'trufor')}_reliability.png"
                imwrite(rel_path, (np.clip(reliability_map, 0, 1) * 255).astype(np.uint8))
                artifacts.append(artifact_uri(rel_path))

        return {
            "fake_score": clamp(fake),
            "localization_score": clamp(float(mask.max()) if mask is not None and mask.size else fake),
            "reliability_score": clamp(reliability),
            "confidence": clamp(fake * reliability),
            "mask_uri": mask_uri,
            "heatmap_uri": heatmap_uri,
            "overlay_uri": (locals().get("uris") or {}).get("overlay_uri"),
            "artifacts": artifacts,
            "warnings": extra_warnings,
            "metrics": {
                "integrity_score": round(clamp(1.0 - fake), 6),
                "tampered_area_ratio": round(float((mask > 0.5).mean()), 6) if mask is not None else 0.0,
                "reliability_mean": round(reliability, 6),
                "resolution_adequacy": round(adequacy, 3),
                "min_side_px": orig_min,
                "net_min_side_px": net_min,
                "resize_policy": policy,
                "input_hw": list(geo["input_hw"]),
                "orig_hw": list(geo["orig_hw"]),
                "scale": geo["scale"],
                "native": True,
                "border_margin_px": int(border_info.get("border_margin_px", 0)),
                "border_score_share": border_info.get("border_score_share", 0.0),
            },
            "_mask": mask,
            "_mask_raw": mask_raw,
            "_reliability_map": reliability_map,
        }

    @staticmethod
    def _decode_output(out: Any) -> Tuple[Any, Any, Any]:
        """Upstream returns ``(pred, conf, det, np)`` — keep the first three."""
        if isinstance(out, (tuple, list)):
            if len(out) >= 3:
                return out[0], out[1], out[2]
            if len(out) == 2:
                return out[0], out[1], None
            if len(out) == 1:
                return out[0], None, None
        if isinstance(out, dict):
            return out.get("pred"), out.get("confidence"), out.get("det")
        return out, None, None

    # -- heuristic -------------------------------------------------------- #
    def _predict_heuristic(self, image: np.ndarray, payload: Dict[str, Any]) -> Dict[str, Any]:
        rgb = np.asarray(image, dtype=np.float32)
        gray = rgb.mean(axis=2)
        noise_map, reliability_map = self._noise_residual_analysis(gray)
        integrity = self._integrity_score(gray, noise_map)
        fake = clamp(1.0 - integrity)

        artifacts: List[str] = []
        mask_uri = heatmap_uri = None
        out_dir = payload.get("artifact_dir")
        if out_dir is not None:
            from services.image_forensics.mask_processor import save_mask_artifacts

            uris = save_mask_artifacts(noise_map, Path(out_dir), payload.get("stem", "trufor"))
            mask_uri = uris.get("mask_uri")
            heatmap_uri = uris.get("heatmap_uri")
            artifacts.extend(uris.values())
            rel_path = Path(out_dir) / f"{payload.get('stem', 'trufor')}_reliability.png"
            imwrite(rel_path, (np.clip(reliability_map, 0, 1) * 255).astype(np.uint8))
            artifacts.append(artifact_uri(rel_path))

        reliability = clamp(float(reliability_map.mean()))
        return {
            "fake_score": fake,
            "localization_score": clamp(float(noise_map.max())),
            "reliability_score": reliability,
            "confidence": clamp(fake * reliability),
            "mask_uri": mask_uri,
            "heatmap_uri": heatmap_uri,
            "overlay_uri": (locals().get("uris") or {}).get("overlay_uri"),
            "artifacts": artifacts,
            "warnings": ["TruFor native weights unavailable; using noise-residual heuristic"],
            "metrics": {
                "integrity_score": round(integrity, 6),
                "noise_residual_mean": round(float(noise_map.mean()), 6),
                "reliability_mean": round(reliability, 6),
            },
            "_mask": noise_map,
            "_reliability_map": reliability_map,
        }

    @staticmethod
    def _estimate_noise(rgb: np.ndarray) -> np.ndarray:
        """Estimate a noise channel the way TruFor's RGB+Noise input expects."""
        import cv2

        gray = (rgb.mean(axis=2) * 255).astype(np.uint8)
        denoised = cv2.GaussianBlur(gray, (0, 0), 1.0)
        return (gray - denoised).astype(np.float32) / 255.0

    @staticmethod
    def _noise_residual_analysis(gray: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Return (tampering map, reliability map) based on residual statistics."""
        import cv2

        level1 = cv2.medianBlur(gray.astype(np.uint8), 3).astype(np.float32)
        residual = np.abs(gray - level1)
        h, w = gray.shape
        block = max(16, min(h, w) // 16)
        rows, cols = max(1, h // block), max(1, w // block)
        means = np.zeros((rows, cols), dtype=np.float64)
        stds = np.zeros((rows, cols), dtype=np.float64)
        for r in range(rows):
            for c in range(cols):
                tile = residual[r * block: (r + 1) * block, c * block: (c + 1) * block]
                means[r, c] = float(tile.mean()) if tile.size else 0.0
                stds[r, c] = float(tile.std()) if tile.size else 0.0

        flat = means.flatten()
        med = float(np.median(flat)) + 1e-6
        mad = float(np.median(np.abs(flat - med))) + 1e-6
        z = np.abs(means - med) / (1.4826 * mad)
        tamper = np.clip(z / 3.0, 0.0, 1.0)
        tamper = cv2.resize(tamper.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
        tamper = cv2.GaussianBlur(tamper, (5, 5), 0)

        # Reliability is higher where the residual is stable (not saturated).
        sat = np.clip(np.abs(stds - np.median(stds)) / (np.median(stds) + 1e-6), 0, 1)
        reliability = 1.0 - cv2.resize(sat.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
        return tamper, reliability

    @staticmethod
    def _integrity_score(gray: np.ndarray, noise_map: np.ndarray) -> float:
        """Global integrity score in [0, 1] (1 = untouched).

        The dominant cue is the *area* of the image whose noise residual is a
        strong statistical outlier. A genuine photograph has a homogeneous
        sensor-noise field, so only a tiny fraction of the frame is anomalous.
        A spliced / inpainted region introduces a large, contiguous anomalous
        area, so the outlier coverage grows by an order of magnitude.

        Secondary cues (Laplacian energy and edge density) are folded in with
        multiplicative weights so that a single weak cue cannot by itself
        condemn an authentic image.
        """
        import cv2

        # High-confidence anomaly coverage: the key discriminator.
        strong_coverage = float((noise_map > 0.7).mean())
        weak_coverage = float((noise_map > 0.5).mean())

        # 0 coverage -> clean, 0.25 coverage -> heavily manipulated.
        area_term = float(np.clip(1.0 - strong_coverage / 0.25, 0.0, 1.0))

        lap_var = float(cv2.Laplacian(gray, cv2.CV_32F).var())
        lap_term = float(np.clip(0.45 + 0.55 * clamp(lap_var / 500.0), 0.0, 1.0))

        edge_density = float((cv2.Canny(gray.astype(np.uint8), 80, 160) > 0).mean())
        edge_term = float(np.clip(0.55 + 0.45 * clamp(edge_density / 0.06), 0.0, 1.0))

        integrity = area_term * (0.55 + 0.45 * lap_term) * (0.7 + 0.3 * edge_term)
        return float(np.clip(integrity, 0.0, 1.0))


def torch_load(path: Path) -> Any:
    import torch

    try:
        return torch.load(str(path), map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(str(path), map_location="cpu")
