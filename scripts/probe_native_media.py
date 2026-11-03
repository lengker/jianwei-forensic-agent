"""Probe the native backends that need real media input (audio / video)."""

from __future__ import annotations

import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from services.core.registry import get_adapter  # noqa: E402


def main() -> int:
    failures = 0
    names = sys.argv[1:] or ["aasist"]

    for name in names:
        adapter = get_adapter(name)
        print("\n=== %s ===" % name)
        if adapter is None:
            print("  NOT REGISTERED")
            failures += 1
            continue

        try:
            native = adapter.load_model()
            print("  load_model -> native=%s backend=%s" % (native, adapter.backend))
            if not native:
                continue

            if adapter.modality.value == "audio":
                # 2 s of 16 kHz noise standing in for a waveform.
                samples = np.random.RandomState(0).randn(32000).astype(np.float32) * 0.1
                payload = {"samples": samples, "sample_rate": 16000, "stem": name}
            elif name == "pyvhr":
                # 90 frames of 64x64 with a pulsing red channel.
                video = np.zeros((90, 64, 64, 3), dtype=np.float32)
                for i in range(90):
                    phase = np.sin(2 * np.pi * i / 15.0)
                    video[i] = 0.5
                    video[i, 20:44, 20:44, 0] = 0.5 + 0.08 * phase
                payload = {"video": video, "fps": 30.0, "stem": name}
            else:
                frames = [
                    np.random.RandomState(i).randint(0, 255, (64, 64, 3), dtype=np.uint8)
                    for i in range(4)
                ]
                payload = {"frames": frames, "stem": name}

            result = adapter.run(payload)
            print(
                "  fake_score=%.4f reliability=%.4f latency=%dms"
                % (result.fake_score, result.reliability_score, result.latency_ms)
            )
            for warning in result.warnings:
                print("  warning: %s" % warning)
        except Exception as exc:
            failures += 1
            print("  FAILED: %s: %s" % (type(exc).__name__, exc))
            traceback.print_exc()

    print("\n%d failure(s)" % failures)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
