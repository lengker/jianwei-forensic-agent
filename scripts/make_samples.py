"""Generate synthetic sample media for demos and tests.

Creates:
  data/samples/sample_photo.jpg      - a synthetic "scene"
  data/samples/sample_tampered.jpg   - the scene with a pasted/spliced region
  data/samples/sample_video.mp4      - a short synthetic video with a face-like subject
  data/samples/sample_audio.wav      - a synthetic speech-like signal
"""

from __future__ import annotations

import math
import struct
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "data" / "samples"


def build_photo(width: int = 640, height: int = 480) -> np.ndarray:
    """A smooth synthetic scene (gradient + textured background)."""
    rng = np.random.default_rng(42)
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    r = 120 + 60 * np.sin(xx / 90.0) * np.cos(yy / 120.0)
    g = 100 + 50 * np.sin((xx + yy) / 140.0)
    b = 140 + 40 * np.cos(xx / 70.0)
    image = np.stack([r, g, b], axis=2)
    noise = rng.normal(0, 3.0, size=image.shape)
    image = np.clip(image + noise, 0, 255).astype(np.uint8)
    return image


def build_tampered(photo: np.ndarray) -> np.ndarray:
    """Splice a differently-textured region into the photo."""
    out = photo.copy()
    h, w = out.shape[:2]
    patch = out[80:220, 300:520].copy()
    # Rescale + add distinct noise so the patch statistics differ.
    patch = np.clip(patch.astype(np.float32) * 0.75 + 25, 0, 255).astype(np.uint8)
    rng = np.random.default_rng(7)
    patch = np.clip(patch.astype(np.float32) + rng.normal(0, 8.0, patch.shape), 0, 255).astype(np.uint8)
    out[80:220, 300:520] = patch
    return out


def build_video(path: Path, frames: int = 90, width: int = 320, height: int = 240, fps: int = 25) -> Path:
    """Render a video with a moving ellipse 'face' over a moving background."""
    import cv2

    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"XVID"), fps, (width, height))
    rng = np.random.default_rng(11)
    for i in range(frames):
        img = build_photo(width, height)
        # Moving 'face'.
        cx = int(width / 2 + 40 * math.sin(i / 12.0))
        cy = int(height / 2 + 20 * math.cos(i / 15.0))
        cv2.ellipse(img, (cx, cy), (46, 58), 0, 0, 360, (232, 196, 170), -1)
        cv2.circle(img, (cx - 16, cy - 14), 6, (40, 40, 40), -1)
        cv2.circle(img, (cx + 16, cy - 14), 6, (40, 40, 40), -1)
        cv2.ellipse(img, (cx, cy + 22), (18, 8), 0, 0, 360, (150, 90, 90), -1)
        # Subtle per-frame noise.
        img = np.clip(img.astype(np.float32) + rng.normal(0, 1.5, img.shape), 0, 255).astype(np.uint8)
        writer.write(img)
    writer.release()
    return path


def build_audio(path: Path, seconds: float = 4.0, sample_rate: int = 16000) -> Path:
    """A speech-like signal: harmonic stack + amplitude modulation."""
    path.parent.mkdir(parents=True, exist_ok=True)
    n = int(seconds * sample_rate)
    t = np.arange(n) / sample_rate
    f0 = 130.0
    signal = np.zeros(n, dtype=np.float32)
    for harmonic in range(1, 16):
        signal += (1.0 / harmonic) * np.sin(2 * np.pi * f0 * harmonic * t)
    # Syllabic envelope at ~4 Hz.
    envelope = 0.5 + 0.5 * np.sin(2 * np.pi * 4.0 * t)
    signal = signal * envelope
    signal += 0.01 * np.random.default_rng(3).normal(0, 1, n)
    signal = signal / (np.max(np.abs(signal)) + 1e-6) * 0.7
    pcm = (signal * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return path


def main() -> None:
    from services.core.utils import imwrite

    SAMPLES.mkdir(parents=True, exist_ok=True)

    photo = build_photo()
    imwrite(SAMPLES / "sample_photo.jpg", photo)
    tampered = build_tampered(photo)
    imwrite(SAMPLES / "sample_tampered.jpg", tampered)

    build_video(SAMPLES / "sample_video.mp4")
    build_audio(SAMPLES / "sample_audio.wav")

    print("samples written to", SAMPLES)
    for p in sorted(SAMPLES.iterdir()):
        print(" -", p.name, p.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
