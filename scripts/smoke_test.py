"""End-to-end smoke test of the forensic agent on the sample media."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from services.core.events import get_event_bus
from services.core.logging import setup_logging
from services.core.operator_catalog import register_all  # noqa: F401
from services.media.media_inspector import read_metadata
from services.orchestrator.forensic_agent import ForensicAgent


def run(name: str) -> None:
    path = ROOT / "data" / "samples" / name
    media = read_metadata(path)
    job_id = f"test-{name.replace('.', '-')}"
    bus = get_event_bus()

    events = []
    bus.subscribe(job_id, lambda e: events.append(e))

    agent = ForensicAgent(job_id, media, path)
    result = agent.run()

    print("=" * 78)
    print(f"FILE      : {name}")
    print(f"MODALITY  : {result.media.modality.value}")
    print(f"STATUS    : {result.status.value}  ({result.duration_ms} ms)")
    print(
        f"SCORE     : authenticity={result.fusion.authenticity_score:.3f} "
        f"risk={result.fusion.risk_level.value} conf={result.fusion.authenticity_score_confidence:.3f}"
    )
    print(f"AGREEMENT : {result.fusion.agreement:.3f}")
    print(f"PER-MODAL : {result.fusion.per_modality}")
    print("-" * 78)
    for tool_result in result.tool_results:
        print(
            f"  {tool_result.tool:22s} status={tool_result.status:11s} "
            f"fake={tool_result.fake_score:.3f} rel={tool_result.reliability_score:.2f} "
            f"backend={tool_result.backend:9s} {tool_result.latency_ms:5d}ms"
        )
        for warning in tool_result.warnings[:1]:
            print(f"      ! {warning}")
    print("-" * 78)
    print("EVIDENCE CHAIN")
    for item in result.evidence:
        print(f"  [{item.step}] ({item.level.value:8s}) {item.title}")
        print(f"       {item.description[:150]}")
    if result.conflicts:
        print("-" * 78)
        print("CONFLICTS")
        for conflict in result.conflicts:
            print(f"  - {conflict.description} -> {conflict.resolution}")
    print("-" * 78)
    print(f"EVENTS: {len(events)}  ARTIFACTS: {len(result.artifacts)}  TIMELINE: {len(result.timeline)}")
    print()


if __name__ == "__main__":
    setup_logging()
    for sample in ("sample_photo.jpg", "sample_tampered.jpg", "sample_video.mp4", "sample_audio.wav"):
        try:
            run(sample)
        except Exception as exc:  # pragma: no cover
            import traceback

            print(f"FAILED on {sample}: {exc}")
            traceback.print_exc()
