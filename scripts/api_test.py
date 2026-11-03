"""Exercise the HTTP API end to end against a running server."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import httpx  # noqa: E402

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8077"
SAMPLES = ROOT / "data" / "samples"


def upload_and_wait(client: httpx.Client, path: Path) -> dict:
    with path.open("rb") as fh:
        response = client.post(
            f"{BASE}/upload",
            files={"file": (path.name, fh, "application/octet-stream")},
        )
    response.raise_for_status()
    upload = response.json()
    job_id = upload["job_id"]
    print(f"  uploaded {path.name} -> {job_id} ({upload['modality']})")

    for _ in range(120):
        time.sleep(0.5)
        result = client.get(f"{BASE}/analysis/{job_id}")
        if result.status_code == 200:
            return result.json()
        if result.status_code == 404:
            print("  job not found")
            return {}
    print("  timed out")
    return {}


def main() -> None:
    with httpx.Client(timeout=120) as client:
        print("=== /health ===")
        health = client.get(f"{BASE}/health").json()
        print(f"  status={health['status']} models={len(health['models'])}")

        print("=== /models ===")
        models = client.get(f"{BASE}/models").json()["models"]
        for name, meta in list(models.items())[:5]:
            print(f"  {name:20s} backend={meta['backend']:10s} enabled={meta['enabled']}")

        for name in ("sample_photo.jpg", "sample_tampered.jpg", "sample_video.mp4", "sample_audio.wav"):
            print(f"=== {name} ===")
            result = upload_and_wait(client, SAMPLES / name)
            if not result:
                continue
            fusion = result["fusion"]
            print(
                f"  authenticity={fusion['authenticity_score']:.3f} "
                f"risk={fusion['risk_level']} conf={fusion['authenticity_score_confidence']:.3f} "
                f"evidence={len(result['evidence'])} tools={len(result['tool_results'])}"
            )
            job_id = result["job_id"]

            status = client.get(f"{BASE}/analysis/{job_id}/status").json()
            print(f"  status endpoint: {status['status']} evidence={status['evidence_count']}")

            evidence = client.get(f"{BASE}/analysis/{job_id}/evidence").json()
            print(f"  evidence endpoint: {len(evidence['evidence'])} items")

            timeline = client.get(f"{BASE}/analysis/{job_id}/timeline").json()
            print(f"  timeline endpoint: {len(timeline['timeline'])} points")

            artifacts = client.get(f"{BASE}/analysis/{job_id}/artifacts").json()
            print(f"  artifacts endpoint: {len(artifacts['artifacts'])} files")

            report = client.get(f"{BASE}/report/{job_id}")
            print(f"  report json: {report.status_code} {len(report.text)} bytes")
            report.raise_for_status()
            sections = report.json()["sections"]
            print(f"  report sections: {len(sections)}")

            html = client.get(f"{BASE}/report/{job_id}/html")
            print(f"  report html: {html.status_code} {len(html.text)} bytes")

            pdf = client.get(f"{BASE}/report/{job_id}/pdf")
            print(f"  report pdf:  {pdf.status_code} {len(pdf.content)} bytes")

            if artifacts["artifacts"]:
                first = artifacts["artifacts"][0]
                resp = client.get(f"{BASE}{first['uri']}")
                print(f"  artifact fetch {first['uri']}: {resp.status_code} {len(resp.content)} bytes")


if __name__ == "__main__":
    main()
