"""Probe the rPPG native backend with a synthetic face-like video."""

from __future__ import annotations

import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from services.core.registry import get_adapter  # noqa: E402


def main() -> int:
    adapter = get_adapter("rppg")
    assert adapter is not None

    try:
        native = adapter.load_model()
        print("  load_model -> native=%s backend=%s" % (native, adapter.backend))
        if not native:
            return 1

        # 90 frames of 64x64 with a pulsing red channel — a crude stand-in
        # for a face with a heart-beat signal.
        t, h, w = 90, 64, 64
        video = np.zeros((t, h, w, 3), dtype=np.float32)
        for i in range(t):
            phase = np.sin(2 * np.pi * i / 15.0)
            video[i, :, :] = 0.5
            video[i, 20:44, 20:44, 0] = 0.5 + 0.08 * phase
            video[i, 20:44, 20:44, 1] = 0.4 + 0.02 * phase
            video[i, 20:44, 20:44, 2] = 0.4 + 0.02 * phase

        result = adapter.run({"video": video, "fps": 30.0, "stem": "rppg"})
        print(
            "  fake_score=%.4f reliability=%.4f bpm=%.1f snr=%.2f"
            % (
                result.fake_score,
                result.reliability_score,
                result.metrics.get("bpm", 0.0),
                result.metrics.get("snr_db", 0.0),
            )
        )
        print("  native:", result.metrics.get("native"))
        return 0
    except Exception:
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
