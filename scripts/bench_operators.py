"""Time each native operator on the GPU and report where the time goes.

The video path runs several spatial localizers over a frame budget. This
script executes them one by one so a slow or stalled operator can be
identified.
"""

from __future__ import annotations

import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from services.core.registry import get_adapter  # noqa: E402

#: A deterministic 640x480 test image.
IMAGE = (np.random.default_rng(7).random((480, 640, 3)) * 255).astype(np.uint8)

#: A short frame sequence for the video operators.
FRAMES = [IMAGE for _ in range(8)]

OPERATORS = ["trufor", "mvssnet", "psccnet", "deepfakebench"]


def main() -> int:
    for name in OPERATORS:
        adapter = get_adapter(name)
        if adapter is None:
            print(f"{name}: not registered")
            continue

        payload = {
            "image": IMAGE,
            "frames": FRAMES,
            "frame_times": [i / 25.0 for i in range(len(FRAMES))],
            "artifact_dir": ROOT / "data" / "artifacts",
            "stem": f"bench_{name}",
        }

        started = time.perf_counter()
        try:
            result = adapter.run(payload)
        except Exception as exc:
            print(f"{name}: FAILED after {time.perf_counter() - started:.1f} s — {exc}")
            continue
        elapsed = time.perf_counter() - started
        print(
            f"{name:<14} {result.status:<10} backend={result.backend:<9} "
            f"device={adapter.device:<6} {elapsed:6.1f} s  "
            f"fake={result.fake_score:.3f}"
        )
        for warning in result.warnings or []:
            print(f"    ! {warning}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
