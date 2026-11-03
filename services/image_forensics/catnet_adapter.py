"""CAT-Net adapter (mjkwon2021/CAT-Net) — JPEG-domain forgery localiser.

Fail-loud: missing weights raise; there is **no** silent heuristic that would
invent ~0.5 scores. Until ``gates.yaml`` marks ``pass: true``, models.yaml
keeps ``weight: 0`` (feature-only).

Inference feeds RGB + DCTvol + qtable (not RGB-only).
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
from services.image_forensics._catnet_loader import (
    apply_state_dict,
    load_catnet_state,
    resolve_catnet_checkpoint,
)
from services.image_forensics._catnet_preprocess import (
    build_catnet_inputs,
    jpegio_available,
    jpeglib_available,
)

logger = get_logger(__name__)


class CatNetAdapter(ForensicModelAdapter):
    name = "catnet"
    modality = Modality.IMAGE
    default_backend = "native"
    supported_backends = ("native",)

    def _repo_path(self) -> Optional[Path]:
        raw = self.spec.repo or "models/catnet"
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

    def _load_native(self) -> Any:
        repo = self._repo_path()
        if repo is None:
            raise RuntimeError(
                "CAT-Net repository not vendored at models/catnet — "
                "clone https://github.com/mjkwon2021/CAT-Net.git"
            )
        checkpoint = resolve_catnet_checkpoint(repo, self._checkpoint_path())
        parked = self._isolate_catnet_imports(repo)
        try:
            model = self._build_model(repo)
            state = load_catnet_state(checkpoint)
            apply_state_dict(model, state, name="full_v2")
            model.eval()
            if self.device != "cpu":
                model = model.to(self.device)
        finally:
            self._restore_parked_imports(parked, repo)
        logger.info(
            "CAT-Net: loaded native weights from %s (jpegio=%s jpeglib=%s)",
            checkpoint,
            jpegio_available(),
            jpeglib_available(),
        )
        return model

    @staticmethod
    def _from_catnet_mod(mod: Any) -> bool:
        origin = getattr(mod, "__file__", None) or getattr(mod, "__path__", None)
        if origin is None:
            return False
        if isinstance(origin, (list, tuple)):
            origin = origin[0] if origin else ""
        return "catnet" in str(origin).replace("\\", "/").lower()

    @classmethod
    def _isolate_catnet_imports(cls, repo: Path) -> Dict[str, Any]:
        """TruFor also vendors ``lib`` — park foreign modules, prefer CAT-Net path.

        Returns the parked ``sys.modules`` entries so the caller can restore
        them after the CAT-Net graph is built (otherwise TruFor inference
        later fails with ``No module named 'lib.models.cmx'``).
        """
        repo_s = str(repo.resolve())
        parked: Dict[str, Any] = {}
        for key in list(sys.modules):
            if key == "lib" or key.startswith("lib.") or key == "models" or key.startswith("models."):
                mod = sys.modules.get(key)
                if mod is not None and not cls._from_catnet_mod(mod):
                    parked[key] = sys.modules.pop(key)
        sys.path = [repo_s] + [p for p in sys.path if str(Path(p).resolve()) != repo_s]
        return parked

    @staticmethod
    def _restore_parked_imports(parked: Dict[str, Any], repo: Path) -> None:
        repo_s = str(repo.resolve())
        # Drop CAT-Net bare ``lib``/``models`` so TruFor can reclaim the names.
        for key in list(sys.modules):
            if key == "lib" or key.startswith("lib.") or key == "models" or key.startswith("models."):
                mod = sys.modules.get(key)
                if mod is not None and CatNetAdapter._from_catnet_mod(mod):
                    del sys.modules[key]
        sys.modules.update(parked)
        # Keep CAT-Net on path but behind whatever TruFor already registered.
        sys.path = [p for p in sys.path if str(Path(p).resolve()) != repo_s] + [repo_s]

    def _build_model(self, repo: Path) -> Any:
        errors: List[str] = []
        for builder in (self._try_network_cat, self._try_models_pkg):
            try:
                return builder(repo)
            except Exception as exc:
                errors.append(f"{builder.__name__}: {exc}")
        raise RuntimeError(
            "CAT-Net model builder failed. Expected mjkwon2021/CAT-Net layout. Tried: "
            + "; ".join(errors)
        )

    def _try_network_cat(self, repo: Path) -> Any:
        from lib.config import config, update_config  # type: ignore
        from lib.models.network_CAT import get_seg_model  # type: ignore

        class _Args:
            cfg = str(repo / "experiments" / "CAT_full.yaml")
            opts: list = []

        if not Path(_Args.cfg).exists():
            raise FileNotFoundError(_Args.cfg)
        update_config(config, _Args())
        # Point pretrained paths at repo (optional — init_weights warns if absent;
        # full CAT_full_v2 checkpoint overwrites afterwards).
        rgb = repo / "pretrained_models" / "hrnetv2_w48_imagenet_pretrained.pth"
        dct = repo / "pretrained_models" / "DCT_djpeg.pth.tar"
        config.defrost()
        config.MODEL.PRETRAINED_RGB = str(rgb)
        config.MODEL.PRETRAINED_DCT = str(dct)
        config.freeze()
        return get_seg_model(config)

    def _try_models_pkg(self, repo: Path) -> Any:
        import models  # type: ignore
        from lib.config import config, update_config  # type: ignore

        class _Args:
            cfg = str(repo / "experiments" / "CAT_full.yaml")
            opts: list = []
            experiment = ""

        update_config(config, _Args())
        return eval("models." + config.MODEL.NAME + ".get_seg_model")(config)

    def predict(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        image = payload.get("image")
        if image is None:
            raise ValueError("catnet adapter requires 'image'")
        if self.backend != "native" or self._model is None:
            raise RuntimeError(
                "CAT-Net native weights unavailable — refusing heuristic fallback "
                "(would invent silent scores)"
            )
        return self._predict_native(image, payload)

    def _predict_native(self, image: np.ndarray, payload: Dict[str, Any]) -> Dict[str, Any]:
        import torch

        size = int(self.options.get("input_size", 512))
        quality = payload.get("jpeg_quality")
        if quality is None:
            # Infer from derived subset name jpeg_qNN when present in path/stem.
            quality = self._infer_jpeg_quality(payload)
        quality = int(quality or self.options.get("jpeg_quality", 90))
        source = payload.get("source_path") or payload.get("path")
        image_t, qtable, meta = build_catnet_inputs(
            image,
            source_path=str(source) if source else None,
            input_size=size,
            jpeg_quality=quality,
        )
        image_t = image_t.to(self.device)
        qtable = qtable.to(self.device)

        with torch.no_grad():
            out = self._model(image_t, qtable)

        mask = self._decode_mask(out, image.shape[:2])
        # Softmax maps almost always have a near-1 local peak even on authentic
        # JPEGs; image-level fake score must use a spatial aggregate (mean /
        # high quantile), not max — otherwise AUC collapses.
        peak = clamp(float(mask.max()) if mask.size else 0.0)
        mean_p = clamp(float(mask.mean()) if mask.size else 0.0)
        p90 = clamp(float(np.quantile(mask, 0.90)) if mask.size else 0.0)
        coverage = float((mask > 0.5).mean()) if mask.size else 0.0
        fake = clamp(0.55 * mean_p + 0.35 * p90 + 0.10 * min(1.0, coverage * 4.0))

        artifacts: List[str] = []
        mask_uri = heatmap_uri = None
        out_dir = payload.get("artifact_dir")
        if out_dir is not None and mask is not None:
            from services.image_forensics.mask_processor import save_mask_artifacts

            uris = save_mask_artifacts(mask, Path(out_dir), payload.get("stem", "catnet"))
            mask_uri = uris.get("mask_uri")
            heatmap_uri = uris.get("heatmap_uri")
            artifacts.extend(uris.values())

        true_dct = bool(meta.get("jpegio") or meta.get("jpeglib"))
        return {
            "fake_score": fake,
            "localization_score": peak,
            "reliability_score": 0.75 if true_dct else 0.55,
            "confidence": clamp(fake * (0.75 if true_dct else 0.55)),
            "mask_uri": mask_uri,
            "heatmap_uri": heatmap_uri,
            "artifacts": artifacts,
            "metrics": {
                "peak_prob": round(peak, 6),
                "mean_prob": round(mean_p, 6),
                "p90_prob": round(p90, 6),
                "tampered_area_ratio": round(coverage, 6),
                "native": True,
                "jpeg_domain": True,
                "jpegio": bool(meta.get("jpegio")),
                "jpeglib": bool(meta.get("jpeglib")),
                "fallback": meta.get("fallback"),
            },
            "_mask": mask,
        }

    @staticmethod
    def _infer_jpeg_quality(payload: Dict[str, Any]) -> Optional[int]:
        import re

        for key in ("subset", "source_path", "path", "stem"):
            raw = payload.get(key)
            if not raw:
                continue
            m = re.search(r"jpeg_q(\d{2,3})", str(raw), flags=re.IGNORECASE)
            if m:
                return int(m.group(1))
        return None

    @staticmethod
    def _decode_mask(out: Any, hw: tuple) -> np.ndarray:
        import cv2
        import torch
        import torch.nn.functional as F

        if isinstance(out, (tuple, list)):
            # Some wrappers return (loss, pred)
            out = out[-1] if len(out) > 1 else out[0]
        if isinstance(out, dict):
            out = out.get("pred") or out.get("output") or next(iter(out.values()))
        if not torch.is_tensor(out):
            arr = np.asarray(out, dtype=np.float32)
        else:
            t = out.detach().float()
            if t.ndim == 4 and t.shape[1] == 2:
                t = F.softmax(t, dim=1)[:, 1]
            elif t.ndim == 3 and t.shape[0] == 2:
                t = F.softmax(t, dim=0)[1]
            elif hasattr(t, "sigmoid") and t.ndim >= 2 and t.shape[0 if t.ndim == 3 else 1] != 2:
                t = t.sigmoid()
            arr = t.cpu().numpy()
        while arr.ndim > 2:
            arr = arr[0]
        return cv2.resize(arr.astype(np.float32), (hw[1], hw[0]), interpolation=cv2.INTER_LINEAR)
