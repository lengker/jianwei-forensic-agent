"""Probe whether the vendored upstream models actually load and run.

This is a development helper: it exercises every native backend in isolation
so a broken upstream integration is reported with its real traceback instead
of being silently downgraded to the heuristic fallback.
"""

from __future__ import annotations

import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from services.core.config import get_settings  # noqa: E402
from services.core.registry import get_adapter  # noqa: E402


def main() -> int:
    settings = get_settings()
    names = sys.argv[1:] or [
        "trufor",
        "aasist",
        "rppg",
        "mvssnet",
        "psccnet",
        "deepfakebench",
    ]

    image = np.random.RandomState(0).randint(0, 255, (256, 256, 3), dtype=np.uint8)
    frames = [image for _ in range(4)]

    failures = 0
    for name in names:
        adapter = get_adapter(name)
        if adapter is None:
            print("%-16s NOT REGISTERED" % name)
            failures += 1
            continue

        print("\n=== %s ===" % name)
        try:
            native = adapter.load_model()
            print("  load_model -> native=%s backend=%s" % (native, adapter.backend))
            if not native:
                print("  (heuristic fallback in use)")
                continue

            payload = {"image": image, "frames": frames, "stem": name}
            result = adapter.run(payload)
            print(
                "  fake_score=%.4f reliability=%.4f latency=%dms artifacts=%d"
                % (
                    result.fake_score,
                    result.reliability_score,
                    result.latency_ms,
                    len(result.artifacts),
                )
            )
            for warning in result.warnings:
                print("  warning: %s" % warning)
        except Exception as exc:
            failures += 1
            print("  FAILED: %s: %s" % (type(exc).__name__, exc))
            traceback.print_exc()

    print("\n%d/%d native backends failed" % (failures, len(names)))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
