"""Video frame sampling with a uniform temporal distribution."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import numpy as np

from services.core.config import get_settings
from services.core.logging import get_logger

logger = get_logger(__name__)


@dataclass
class Frame:
    """A single sampled video frame."""

    image: np.ndarray  # RGB uint8
    timestamp: float
    index: int


class FrameSampler:
    """Samples frames from a video at a configurable rate.

    The default rate is 8 fps, which keeps enough temporal resolution for the
    rPPG and optical-flow operators while bounding the per-frame model cost.
    """

    def __init__(
        self,
        sample_fps: Optional[float] = None,
        max_frames: Optional[int] = None,
    ) -> None:
        settings = get_settings()
        runtime = settings.runtime or {}
        try:
            from services.core.memory_manager import get_memory_manager

            limits = get_memory_manager().policy_limits()
        except Exception:
            limits = {"video_max_side": 1280, "video_max_frames": 300}
        self.sample_fps = float(sample_fps or runtime.get("frame_sample_fps", 8.0))
        cfg_max = int(max_frames or runtime.get("max_frames", 300))
        self.max_frames = min(cfg_max, int(limits.get("video_max_frames", 300))) if max_frames is None else cfg_max
        self.max_side = int(limits.get("video_max_side", 1280))

    # ------------------------------------------------------------------ #
    def sample(self, path: Path, sample_fps: Optional[float] = None) -> List[Frame]:
        """Return a list of evenly spaced frames."""
        path = Path(path)
        rate = float(sample_fps or self.sample_fps)

        capture = self._open(path)
        if capture is None:
            return self._sample_with_pyav(path, rate)

        try:
            source_fps = float(capture.get(cv2_prop_fps()) or 0)
            total = int(capture.get(cv2_prop_frame_count()) or 0)
            step = max(1, int(round(source_fps / rate))) if source_fps > 0 else 1

            frames: List[Frame] = []
            index = 0
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                if index % step == 0:
                    rgb = _bgr_to_rgb(frame, self.max_side)
                    timestamp = (index / source_fps) if source_fps > 0 else float(len(frames))
                    frames.append(Frame(image=rgb, timestamp=round(timestamp, 4), index=index))
                    if len(frames) >= self.max_frames:
                        break
                index += 1
            return frames
        finally:
            capture.release()

    # ------------------------------------------------------------------ #
    def _open(self, path: Path):
        import cv2

        capture = cv2.VideoCapture(str(path))
        if not capture.isOpened():
            logger.warning("cannot open video %s with OpenCV", path)
            return None
        return capture

    def _sample_with_pyav(self, path: Path, rate: float) -> List[Frame]:
        """Fallback sampler based on PyAV."""
        try:
            import av
        except ImportError:
            return []

        frames: List[Frame] = []
        try:
            with av.open(str(path)) as container:
                stream = container.streams.video[0]
                source_fps = float(stream.average_rate or 25.0)
                time_base = float(stream.time_base or 0)
                step = max(1, int(round(source_fps / max(0.1, rate))))

                for index, frame in enumerate(container.decode(stream)):
                    if index % step:
                        continue
                    rgb = frame.to_ndarray(format="rgb24")
                    timestamp = float(frame.pts * time_base) if frame.pts is not None else index / source_fps
                    frames.append(Frame(image=rgb, timestamp=round(timestamp, 4), index=index))
                    if len(frames) >= self.max_frames:
                        break
        except Exception as exc:
            logger.warning("PyAV sampling failed for %s: %s", path, exc)
        return frames


def _bgr_to_rgb(frame, max_side: int = 0) -> np.ndarray:
    import cv2

    if max_side > 0 and max(frame.shape[:2]) > max_side:
        h, w = frame.shape[:2]
        scale = max_side / float(max(h, w))
        frame = cv2.resize(frame, (max(1, int(round(w * scale))), max(1, int(round(h * scale)))), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


def cv2_prop_fps():
    import cv2

    return cv2.CAP_PROP_FPS


def cv2_prop_frame_count():
    import cv2

    return cv2.CAP_PROP_FRAME_COUNT
