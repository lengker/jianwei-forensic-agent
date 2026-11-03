"""Run the forensic agent on a video and show every operator outcome.

This reproduces what the Celery worker does, but in the foreground so the
full traceback of a failing operator is visible.
"""

from __future__ import annotations

import json
import logging
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from schemas.forensic_result import MediaMetadata  # noqa: E402
from services.core.logging import setup_logging  # noqa: E402
from services.orchestrator.forensic_agent import ForensicAgent  # noqa: E402

setup_logging()
logging.getLogger().setLevel(logging.INFO)

SAMPLE = ROOT / "data" / "samples" / "sample_video.mp4"


def main() -> int:
    media = MediaMetadata(
        modality="video",
        filename=SAMPLE.name,
        size_bytes=SAMPLE.stat().st_size,
        mime_type="video/mp4",
        width=320,
        height=240,
        duration_sec=3.6,
        fps=25.0,
        frame_count=90,
        has_audio=False,
    )

    started = time.perf_counter()
    agent = ForensicAgent("job-debug-video", media, SAMPLE)
    result = agent.run()
    elapsed = time.perf_counter() - started

    print(f"\n{'=' * 62}")
    print(f"elapsed  {elapsed:.1f} s")
    print(f"status   {result.status}")
    print(f"risk     {result.fusion.risk_level}")
    print(f"{'=' * 62}")

    for tool in result.tool_results:
        print(
            f"  {tool.tool:<14} {tool.status:<12} backend={tool.backend:<10} "
            f"fake={tool.fake_score:.3f} rel={tool.reliability_score:.2f}"
        )
        for warning in tool.warnings or []:
            print(f"      ! {warning}")

    print("\nplan operators:", json.dumps(result.evidence[0].data if result.evidence else {}, ensure_ascii=False)[:200])
    return 0


if __name__ == "__main__":
    sys.exit(main())
