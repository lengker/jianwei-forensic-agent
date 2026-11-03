"""Verify every native forensic backend end-to-end.

Each adapter is loaded and executed with real upstream weights, so a broken
integration is reported here instead of silently falling back to the
heuristic backend during a production run.
"""

from __future__ import annotations

import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from services.core.registry import get_adapter, registered_names  # noqa: E402


def _image() -> np.ndarray:
    rng = np.random.RandomState(0)
    return rng.randint(0, 255, (256, 256, 3), dtype=np.uint8)


def _video(frames: int = 90) -> np.ndarray:
    video = np.zeros((frames, 64, 64, 3), dtype=np.float32)
    for i in range(frames):
        phase = np.sin(2 * np.pi * i / 15.0)
        video[i] = 0.5
        video[i, 20:44, 20:44, 0] = 0.5 + 0.08 * phase
        video[i, 20:44, 20:44, 1] = 0.4 + 0.02 * phase
    return video


def main() -> int:
    image = _image()
    frames = [_image() for _ in range(4)]
    video = _video()
    audio = np.random.RandomState(0).randn(32000).astype(np.float32) * 0.1

    payloads = {
        "trufor": {"image": image, "stem": "trufor"},
        "mvssnet": {"image": image, "stem": "mvssnet"},
        "psccnet": {"image": image, "stem": "psccnet"},
        "fft": {"image": image, "stem": "fft"},
        "wavelet": {"image": image, "stem": "wavelet"},
        "noise": {"image": image, "stem": "noise"},
        "deepfakebench": {"frames": frames, "stem": "deepfakebench"},
        "optical_flow": {"frames": frames, "stem": "optical_flow"},
        "temporal_consistency": {"frames": frames, "stem": "temporal_consistency"},
        "rppg": {"video": video, "fps": 30.0, "stem": "rppg"},
        "pyvhr": {"video": video, "fps": 30.0, "stem": "pyvhr"},
        "aasist": {"samples": audio, "sample_rate": 16000, "stem": "aasist"},
        "spectrogram": {"samples": audio, "sample_rate": 16000, "stem": "spectrogram"},
    }

    names = sys.argv[1:] or sorted(payloads)
    native_ok: list[str] = []
    heuristic: list[str] = []
    failed: list[str] = []

    for name in names:
        adapter = get_adapter(name)
        if adapter is None:
            print("%-22s NOT REGISTERED" % name)
            failed.append(name)
            continue

        try:
            is_native = adapter.load_model()
            result = adapter.run(payloads[name])
            backend = result.backend
            if backend == "native":
                native_ok.append(name)
            else:
                heuristic.append(name)
            print(
                "%-22s backend=%-9s fake=%.4f rel=%.4f %dms"
                % (
                    name,
                    backend,
                    result.fake_score,
                    result.reliability_score,
                    result.latency_ms,
                )
            )
            for warning in result.warnings:
                print("%-22s   warning: %s" % ("", warning))
        except Exception as exc:
            failed.append(name)
            print("%-22s FAILED: %s: %s" % (name, type(exc).__name__, exc))
            traceback.print_exc()

    print("\n--- summary ---")
    print("native   (%d): %s" % (len(native_ok), ", ".join(native_ok)))
    print("heuristic(%d): %s" % (len(heuristic), ", ".join(heuristic)))
    print("failed   (%d): %s" % (len(failed), ", ".join(failed)))
    print("registered: %s" % ", ".join(registered_names()))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
