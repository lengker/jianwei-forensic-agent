"""Video decoding helpers built on PyAV with an OpenCV fallback."""

from __future__ import annotations

from pathlib import Path
from typing import Iterator, List, Optional, Tuple

import numpy as np

from services.core.logging import get_logger

logger = get_logger(__name__)


def decode_frames(
    path: Path,
    max_frames: int = 300,
    sample_fps: Optional[float] = None,
) -> Iterator[Tuple[float, np.ndarray]]:
    """Yield ``(timestamp, rgb_frame)`` pairs from a video."""
    path = Path(path)
    try:
        import av

        with av.open(str(path)) as container:
            stream = container.streams.video[0]
            source_fps = float(stream.average_rate or 25.0)
            time_base = float(stream.time_base or 0)
            step = max(1, int(round(source_fps / sample_fps))) if sample_fps else 1

            for index, frame in enumerate(container.decode(stream)):
                if step > 1 and index % step:
                    continue
                timestamp = (
                    float(frame.pts * time_base) if frame.pts is not None else index / source_fps
                )
                yield round(timestamp, 4), frame.to_ndarray(format="rgb24")
                if index >= max_frames * step:
                    break
        return
    except Exception as exc:
        logger.debug("PyAV decode failed for %s: %s", path, exc)

    import cv2

    capture = cv2.VideoCapture(str(path))
    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 25.0)
        index = 0
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            yield round(index / fps, 4), cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            index += 1
            if index >= max_frames:
                break
    finally:
        capture.release()


def video_info(path: Path) -> dict:
    """Basic stream information for a video file."""
    path = Path(path)
    info = {
        "duration_sec": 0.0,
        "fps": 0.0,
        "frame_count": 0,
        "width": 0,
        "height": 0,
        "video_codec": "",
        "audio_codec": "",
        "has_audio": False,
    }
    try:
        import av

        with av.open(str(path)) as container:
            info["duration_sec"] = round(float(container.duration or 0) / 1_000_000, 3)
            for stream in container.streams:
                if stream.type == "video" and not info["video_codec"]:
                    info["video_codec"] = stream.codec_context.name
                    info["width"] = stream.codec_context.width
                    info["height"] = stream.codec_context.height
                    info["fps"] = round(float(stream.average_rate or 0), 3)
                    info["frame_count"] = stream.frames
                elif stream.type == "audio" and not info["audio_codec"]:
                    info["audio_codec"] = stream.codec_context.name
                    info["has_audio"] = True
        return info
    except Exception as exc:
        logger.debug("av probe failed: %s", exc)

    import cv2

    capture = cv2.VideoCapture(str(path))
    try:
        info["fps"] = round(float(capture.get(cv2.CAP_PROP_FPS) or 0), 3)
        info["frame_count"] = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        info["width"] = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        info["height"] = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        if info["fps"] and info["frame_count"]:
            info["duration_sec"] = round(info["frame_count"] / info["fps"], 3)
    finally:
        capture.release()
    return info
