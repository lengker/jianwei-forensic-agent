"""Face detection with an OpenCV Haar cascade and an InsightFace fallback."""

from __future__ import annotations

import os
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from services.core.logging import get_logger

logger = get_logger(__name__)


@dataclass
class Face:
    """A detected face region."""

    x: int
    y: int
    w: int
    h: int
    score: float = 0.0
    landmarks: Optional[np.ndarray] = None
    embedding: Optional[np.ndarray] = None

    @property
    def box(self) -> tuple[int, int, int, int]:
        return (self.x, self.y, self.w, self.h)

    @property
    def area(self) -> int:
        return int(self.w * self.h)

    @property
    def center(self) -> tuple[float, float]:
        return (self.x + self.w / 2.0, self.y + self.h / 2.0)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "x": self.x,
            "y": self.y,
            "w": self.w,
            "h": self.h,
            "score": round(float(self.score), 4),
            "area": self.area,
        }


class FaceDetector:
    """Detects faces in RGB images.

    The detector prefers InsightFace (RetinaFace/SCRFD) when the package and
    its model pack are available, and otherwise falls back to the OpenCV Haar
    cascade plus a skin-chrominance heuristic.
    """

    _cascade_lock = threading.Lock()
    _cascade: Any = None
    _insightface: Any = None
    _insightface_failed = False

    def __init__(self, min_confidence: float = 0.4, prefer_insightface: bool = True) -> None:
        self.min_confidence = min_confidence
        self.prefer_insightface = prefer_insightface
    # ------------------------------------------------------------------ #
    def detect(self, image: np.ndarray) -> List[Face]:
        """Return the faces found in an RGB image."""
        if image is None or image.size == 0:
            return []
        if self.prefer_insightface:
            faces = self._detect_insightface(image)
            if faces:
                return faces
        return self._detect_haar(image)

    # ------------------------------------------------------------------ #
    def _detect_insightface(self, image: np.ndarray) -> List[Face]:
        if self._insightface_failed:
            return []
        app = self._load_insightface()
        if app is None:
            return []
        try:
            import cv2

            bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
            results = app.get(bgr)
            faces: List[Face] = []
            for item in results or []:
                bbox = getattr(item, "bbox", None)
                if bbox is None:
                    continue
                x1, y1, x2, y2 = [int(v) for v in bbox]
                score = float(getattr(item, "det_score", 0.9))
                landmarks = getattr(item, "kps", None)
                faces.append(
                    Face(
                        x=x1,
                        y=y1,
                        w=max(0, x2 - x1),
                        h=max(0, y2 - y1),
                        score=score,
                        landmarks=np.asarray(landmarks, dtype=np.float32)
                        if landmarks is not None
                        else None,
                        embedding=getattr(item, "normed_embedding", None),
                    )
                )
            return faces
        except Exception as exc:
            logger.debug("insightface detection failed: %s", exc)
            self._insightface_failed = True
            return []

    @classmethod
    def _load_insightface(cls):
        if cls._insightface is not None or cls._insightface_failed:
            return cls._insightface
        with cls._cascade_lock:
            if cls._insightface is not None or cls._insightface_failed:
                return cls._insightface
            try:
                from insightface.app import FaceAnalysis

                # ``FaceAnalysis`` downloads the ``buffalo_l`` bundle
                # (~290 MB) on first use, which would stall a request for
                # minutes. Only load it when the weights are already cached
                # locally; otherwise fall back to the Haar cascade.
                root = cls._resolve_insightface_root()
                if root is None:
                    logger.info(
                        "InsightFace weights not cached; using the Haar cascade"
                    )
                    cls._insightface_failed = True
                    return None

                providers, ctx_id = cls._insightface_providers()
                app = FaceAnalysis(
                    name="buffalo_l",
                    root=str(root),
                    allowed_modules=["detection"],
                    providers=providers,
                )
                app.prepare(ctx_id=ctx_id, det_size=(640, 640))
                cls._insightface = app
                logger.info("InsightFace ready (providers=%s)", ",".join(providers))
            except Exception as exc:
                logger.info("InsightFace unavailable (%s); using the Haar cascade", exc)
                cls._insightface_failed = True
        return cls._insightface

    @staticmethod
    def _insightface_providers():
        """Pick the ONNX Runtime providers, preferring the GPU.

        The CUDA build of onnxruntime is not always installed, so the GPU
        provider is only requested when it is actually available.
        """
        providers = ["CPUExecutionProvider"]
        ctx_id = -1

        try:
            import onnxruntime

            available = onnxruntime.get_available_providers()
        except Exception:
            available = []

        if "CUDAExecutionProvider" in available:
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
            ctx_id = 0
        elif "DmlExecutionProvider" in available:
            providers = ["DmlExecutionProvider", "CPUExecutionProvider"]
            ctx_id = 0

        return providers, ctx_id

    @staticmethod
    def _resolve_insightface_root() -> Optional[Path]:
        """Locate the InsightFace home directory containing ``models/buffalo_l``."""
        project_cache = Path(__file__).resolve().parents[2] / ".cache" / "insightface"
        candidates = []
        if os.environ.get("INSIGHTFACE_HOME"):
            candidates.append(Path(os.environ["INSIGHTFACE_HOME"]))
        candidates.append(project_cache)
        candidates.append(Path.home() / ".insightface")
        for root in candidates:
            try:
                bundle = root / "models" / "buffalo_l"
                if bundle.is_dir() and (
                    any(bundle.glob("det_*.onnx")) or any(bundle.glob("*_det.onnx"))
                ):
                    return root
            except Exception:
                continue
        return None

    @classmethod
    def _insightface_weights_cached(cls) -> bool:
        """Return True when the ``buffalo_l`` weights are present on disk."""
        return cls._resolve_insightface_root() is not None

    # ------------------------------------------------------------------ #
    @classmethod
    def _load_haar(cls):
        if cls._cascade is not None:
            return cls._cascade
        with cls._cascade_lock:
            if cls._cascade is not None:
                return cls._cascade
            import cv2

            candidates = [
                Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml",
                Path(cv2.data.haarcascades) / "haarcascade_frontalface_alt2.xml",
            ]
            for candidate in candidates:
                if candidate.exists():
                    cascade = cv2.CascadeClassifier(str(candidate))
                    if not cascade.empty():
                        cls._cascade = cascade
                        return cascade
            logger.warning("no OpenCV Haar cascade found")
            return None

    def _detect_haar(self, image: np.ndarray) -> List[Face]:
        import cv2

        cascade = self._load_haar()
        if cascade is None:
            return self._skin_fallback(image)

        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        gray = cv2.equalizeHist(gray)
        rects = cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40)
        )
        faces: List[Face] = []
        for (x, y, w, h) in rects:
            score = self._heuristic_score(image, x, y, w, h)
            if score < self.min_confidence * 0.5:
                continue
            faces.append(Face(x=int(x), y=int(y), w=int(w), h=int(h), score=score))
        if not faces:
            faces = self._skin_fallback(image)
        return faces

    def _skin_fallback(self, image: np.ndarray) -> List[Face]:
        """Detect a dominant skin-tone region when the cascade fails.

        Synthetic, low-resolution or heavily compressed footage often defeats
        the cascade; the chrominance of skin is a robust secondary cue.
        """
        import cv2

        hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
        mask = cv2.inRange(hsv, (0, 30, 60), (25, 255, 255)) | cv2.inRange(
            hsv, (160, 30, 60), (180, 255, 255)
        )
        coverage = float((mask > 0).mean())
        if coverage < 0.02 or coverage > 0.85:
            return []
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return []
        largest = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(largest)
        if w < 32 or h < 32:
            return []
        score = self._heuristic_score(image, x, y, w, h)
        return [Face(x=x, y=y, w=w, h=h, score=min(0.6, score + 0.15))]

    @staticmethod
    def _heuristic_score(image: np.ndarray, x: int, y: int, w: int, h: int) -> float:
        """Score a candidate face box by how face-like its content is."""
        import cv2

        crop = image[max(0, y): y + h, max(0, x): x + w]
        if crop.size == 0:
            return 0.0
        hsv = cv2.cvtColor(crop, cv2.COLOR_RGB2HSV)
        skin = cv2.inRange(hsv, (0, 30, 60), (25, 255, 255)) | cv2.inRange(
            hsv, (160, 30, 60), (180, 255, 255)
        )
        skin_ratio = float((skin > 0).mean())
        gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
        variance = float(gray.var())
        contrast = min(1.0, variance / 800.0)
        return float(max(0.0, min(1.0, 0.7 * skin_ratio + 0.3 * contrast)))


# --------------------------------------------------------------------------- #
# Factory
# --------------------------------------------------------------------------- #
def build_face_detector() -> FaceDetector:
    """Create a detector from the runtime configuration.

    ``runtime.face_detector`` selects the backend:

    ``insightface``
        Require the SCRFD detector; fall back to Haar if the model pack is
        missing.
    ``haarcascade``
        Use the OpenCV cascade and the skin-chrominance heuristic only.
    ``auto``
        Prefer InsightFace when its weights are cached on disk.
    """
    try:
        from services.core.config import get_settings

        runtime = get_settings().runtime or {}
    except Exception:
        runtime = {}

    mode = str(runtime.get("face_detector", "auto")).strip().lower()
    min_confidence = float(runtime.get("face_min_confidence", 0.5))

    if mode == "haarcascade":
        return FaceDetector(min_confidence=min_confidence, prefer_insightface=False)

    if mode == "insightface":
        return FaceDetector(min_confidence=min_confidence, prefer_insightface=True)

    # auto
    prefer = FaceDetector._insightface_weights_cached()
    return FaceDetector(min_confidence=min_confidence, prefer_insightface=prefer)
