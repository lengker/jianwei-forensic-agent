"""Media inspection: identify the media type and extract metadata."""

from __future__ import annotations

import mimetypes
from pathlib import Path
from typing import Dict, Optional

from schemas.forensic_result import MediaMetadata, Modality
from services.core.logging import get_logger
from services.core.utils import sha256_file

logger = get_logger(__name__)

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp", ".gif"}
VIDEO_SUFFIXES = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v", ".mpg", ".mpeg", ".wmv", ".flv"}
AUDIO_SUFFIXES = {".wav", ".mp3", ".flac", ".m4a", ".aac", ".ogg", ".opus", ".wma", ".amr"}

#: Containers whose loss is palette/colour quantisation rather than DCT
#: quantisation. JPEG quality / ghost analysis says nothing useful about them,
#: which is why they get an explicit note instead of "encoding history unknown".
PALETTE_FORMATS = {"GIF", "PNG8", "WEBP"}


def identify_modality(path: Path, content_type: Optional[str] = None) -> Modality:
    """Determine whether a file is an image, a video or an audio file."""
    suffix = Path(path).suffix.lower()
    if suffix in IMAGE_SUFFIXES:
        return Modality.IMAGE
    if suffix in VIDEO_SUFFIXES:
        return Modality.VIDEO
    if suffix in AUDIO_SUFFIXES:
        return Modality.AUDIO

    if content_type:
        if content_type.startswith("image/"):
            return Modality.IMAGE
        if content_type.startswith("video/"):
            return Modality.VIDEO
        if content_type.startswith("audio/"):
            return Modality.AUDIO

    # Fall back to content sniffing.
    try:
        header = Path(path).open("rb").read(32)
    except OSError:
        return Modality.UNKNOWN

    if header[:8] == b"\x89PNG\r\n\x1a\n" or header[:2] == b"\xff\xd8" or header[:6] in (b"GIF87a", b"GIF89a"):
        return Modality.IMAGE
    if header[4:8] == b"ftyp":
        return Modality.VIDEO
    if header[:4] == b"RIFF" and header[8:12] == b"AVI ":
        return Modality.VIDEO
    if header[:4] == b"RIFF" and header[8:12] == b"WAVE":
        return Modality.AUDIO
    if header[:3] == b"ID3" or header[:2] == b"\xff\xfb":
        return Modality.AUDIO
    if header[:4] == b"OggS":
        return Modality.AUDIO
    if header[:4] == b"fLaC":
        return Modality.AUDIO
    return Modality.UNKNOWN


def read_metadata(path: Path, modality: Optional[Modality] = None) -> MediaMetadata:
    """Extract metadata for a media file."""
    path = Path(path)
    modality = modality or identify_modality(path)

    metadata = MediaMetadata(
        modality=modality,
        filename=path.name,
        size_bytes=path.stat().st_size if path.exists() else 0,
        mime_type=mimetypes.guess_type(path.name)[0] or "",
        sha256=sha256_file(path) if path.exists() else "",
    )

    try:
        if modality == Modality.IMAGE:
            _fill_image_metadata(path, metadata)
        elif modality in (Modality.VIDEO, Modality.AV):
            _fill_video_metadata(path, metadata)
        elif modality == Modality.AUDIO:
            _fill_audio_metadata(path, metadata)
    except Exception as exc:
        logger.warning("metadata extraction failed for %s: %s", path, exc)

    return metadata


def _fill_image_metadata(path: Path, metadata: MediaMetadata) -> None:
    from PIL import Image

    with Image.open(path) as img:
        metadata.width, metadata.height = img.size
        metadata.extra["format"] = img.format
        metadata.extra["mode"] = img.mode
        if getattr(img, "is_animated", False):
            metadata.frame_count = getattr(img, "n_frames", 1)

        # Trust the bytes, not the filename. A 227 KB file named *.jpg can be a
        # 400x400 GIF — and then the whole compression history (JPEG quality,
        # ghost analysis) has nothing to look at, so the verdict must say so
        # instead of pretending the encoding history is merely "unknown".
        actual = (img.format or "").upper()
        metadata.container_format = actual
        expected = path.suffix.lstrip(".").upper()
        aliases = {"JPG": "JPEG", "TIF": "TIFF"}
        expected = aliases.get(expected, expected)
        if actual and expected and actual != expected:
            metadata.suffix_mismatch = True
            metadata.format_note = (
                f"文件后缀为 .{path.suffix.lstrip('.')}，实际容器格式为 {actual}"
                + ("（调色板量化，非 JPEG 编码史）" if actual in PALETTE_FORMATS else "")
            )
            metadata.mime_type = f"image/{actual.lower()}"


def _fill_video_metadata(path: Path, metadata: MediaMetadata) -> None:
    import cv2

    capture = cv2.VideoCapture(str(path))
    try:
        metadata.width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        metadata.height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0)
        metadata.fps = round(fps, 3)
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        metadata.frame_count = frame_count
        if fps > 0 and frame_count > 0:
            metadata.duration_sec = round(frame_count / fps, 3)
        metadata.codec = _fourcc_to_str(capture.get(cv2.CAP_PROP_FOURCC))
    finally:
        capture.release()

    # PyAV gives a more reliable view of the audio stream.
    try:
        import av

        with av.open(str(path)) as container:
            metadata.duration_sec = round(float(container.duration or 0) / 1_000_000, 3) or metadata.duration_sec
            for stream in container.streams:
                if stream.type == "audio":
                    metadata.has_audio = True
                    metadata.audio_sample_rate = int(getattr(stream, "rate", 0) or 0)
                    metadata.audio_channels = int(getattr(stream, "channels", 0) or 0)
                    metadata.codec = metadata.codec or getattr(stream, "codec_context", None) and stream.codec_context.name
                    break
    except Exception as exc:
        logger.debug("pyav metadata probe failed: %s", exc)


def _fill_audio_metadata(path: Path, metadata: MediaMetadata) -> None:
    try:
        import soundfile as sf

        info = sf.info(str(path))
        metadata.duration_sec = round(float(info.duration), 3)
        metadata.audio_sample_rate = int(info.samplerate)
        metadata.audio_channels = int(info.channels)
        metadata.codec = info.format
        return
    except Exception as exc:
        logger.debug("soundfile probe failed: %s", exc)

    try:
        import av

        with av.open(str(path)) as container:
            stream = next((s for s in container.streams if s.type == "audio"), None)
            if stream is not None:
                dur = float(container.duration or 0) / 1_000_000.0
                if dur <= 0 and stream.duration and stream.time_base:
                    dur = float(stream.duration * stream.time_base)
                metadata.duration_sec = round(max(0.0, dur), 3)
                metadata.audio_sample_rate = int(getattr(stream, "rate", 0) or 0)
                metadata.audio_channels = int(getattr(stream, "channels", 0) or 0)
                codec_ctx = getattr(stream, "codec_context", None)
                metadata.codec = getattr(codec_ctx, "name", "") or path.suffix.lstrip(".").lower()
                return
    except Exception as exc:
        logger.debug("pyav audio probe failed: %s", exc)

    import wave

    try:
        with wave.open(str(path), "rb") as wf:
            metadata.duration_sec = round(wf.getnframes() / float(wf.getframerate()), 3)
            metadata.audio_sample_rate = wf.getframerate()
            metadata.audio_channels = wf.getnchannels()
            metadata.codec = "wav"
    except Exception as exc:
        logger.debug("wave probe failed: %s", exc)


def _fourcc_to_str(value: float) -> str:
    code = int(value)
    if code <= 0:
        return ""
    return "".join(chr((code >> (8 * i)) & 0xFF) for i in range(4)).strip("\x00 ")
