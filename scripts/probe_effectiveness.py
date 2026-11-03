"""End-to-end effectiveness probe across every sample.

For each sample the script reports:

* wall-clock time
* authenticity score + risk level
* every operator that ran (backend + fake score)
* a short verdict on whether the result looks consistent with the
  sample's intended label
"""

from __future__ import annotations

import json
import pathlib
import sys
import time
import urllib.error
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "data" / "samples"
API = "http://127.0.0.1:8000"

#: (filename, expected_direction)
#: ``fake``  — authenticity should be low / risk medium+
#: ``real``  — authenticity should be high / risk low-
#: ``audio`` — AASIST should run
CASES = [
    ("sample_photo.jpg", "real"),
    ("sample_tampered.jpg", "fake"),
    ("sample_video.mp4", "video"),
    ("sample_audio.wav", "audio"),
]


def _upload(path: pathlib.Path) -> str:
    boundary = "----effect"
    payload = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="file"; filename="{path.name}"\r\n'
        "Content-Type: application/octet-stream\r\n\r\n"
    ).encode() + path.read_bytes() + f"\r\n--{boundary}--\r\n".encode()
    request = urllib.request.Request(
        f"{API}/upload",
        data=payload,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.loads(response.read())["job_id"]


def _wait(job_id: str, timeout: float = 300.0) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(f"{API}/analysis/{job_id}", timeout=30) as response:
                if response.status == 200:
                    return json.loads(response.read())
        except urllib.error.HTTPError as exc:
            if exc.code not in (202, 404):
                raise
        time.sleep(1.0)
    raise TimeoutError(job_id)


def _judge(label: str, body: dict) -> tuple[str, str]:
    fusion = body.get("fusion") or {}
    auth = float(fusion.get("authenticity_score") or 0.0)
    risk = str(fusion.get("risk_level") or "?")
    tools = {t["tool"]: t for t in body.get("tool_results") or []}

    if label == "fake":
        # Tampered sample should not look fully authentic.
        if auth < 0.55 or risk in {"medium", "high", "critical"}:
            return "PASS", f"auth={auth:.3f} risk={risk} (tamper detected)"
        return "WEAK", f"auth={auth:.3f} risk={risk} (expected lower authenticity)"

    if label == "real":
        if auth >= 0.55 or risk in {"minimal", "low"}:
            return "PASS", f"auth={auth:.3f} risk={risk} (looks authentic)"
        return "WEAK", f"auth={auth:.3f} risk={risk} (expected higher authenticity)"

    if label == "audio":
        aasist = tools.get("aasist")
        if aasist and aasist.get("backend") == "native" and aasist.get("status") == "ok":
            return "PASS", f"aasist native fake={aasist.get('fake_score', 0):.3f}"
        return "FAIL", f"aasist missing or not native: {aasist}"

    # video
    native = [
        t for t in tools.values()
        if t.get("backend") == "native" and t.get("status") == "ok"
    ]
    if len(native) >= 3:
        return "PASS", f"{len(native)} native operators, auth={auth:.3f} risk={risk}"
    return "WEAK", f"only {len(native)} native operators, auth={auth:.3f}"


def main() -> int:
    health = json.loads(urllib.request.urlopen(f"{API}/health", timeout=20).read())
    print("=" * 72)
    print("EFFECTIVENESS PROBE")
    print("=" * 72)
    print(
        f"gpu={health.get('gpu', {}).get('available')} "
        f"queue={health.get('queue', {}).get('use_queue')} "
        f"torch={health.get('gpu', {}).get('torch_version')}"
    )
    print()

    rows = []
    failures = []

    for filename, label in CASES:
        path = SAMPLES / filename
        if not path.exists():
            failures.append(f"missing {filename}")
            continue

        started = time.time()
        job_id = _upload(path)
        body = _wait(job_id)
        elapsed = time.time() - started

        fusion = body.get("fusion") or {}
        tools = body.get("tool_results") or []
        verdict, note = _judge(label, body)

        print(f"--- {filename} ({label})  {elapsed:.1f}s  job={job_id}")
        print(
            f"    authenticity={fusion.get('authenticity_score'):.4f}  "
            f"risk={fusion.get('risk_level')}  "
            f"confidence={fusion.get('authenticity_score_confidence'):.3f}"
        )
        print(f"    verdict: {verdict} — {note}")
        print(f"    operators ({len(tools)}):")
        for tool in tools:
            print(
                f"      {tool.get('tool'):<22} "
                f"{tool.get('status'):<6} "
                f"backend={tool.get('backend'):<10} "
                f"fake={float(tool.get('fake_score') or 0):.3f} "
                f"rel={float(tool.get('reliability_score') or 0):.2f}"
            )
        print()

        rows.append(
            {
                "file": filename,
                "label": label,
                "elapsed": round(elapsed, 1),
                "auth": fusion.get("authenticity_score"),
                "risk": fusion.get("risk_level"),
                "verdict": verdict,
                "tools": len(tools),
                "native": sum(1 for t in tools if t.get("backend") == "native"),
            }
        )
        if verdict == "FAIL":
            failures.append(f"{filename}: {note}")

    print("=" * 72)
    print("SUMMARY")
    print("=" * 72)
    for row in rows:
        print(
            f"  {row['file']:<22} {row['verdict']:<5} "
            f"auth={row['auth']:.3f} risk={row['risk']:<8} "
            f"{row['elapsed']:>5.1f}s  tools={row['tools']} native={row['native']}"
        )

    passed = sum(1 for r in rows if r["verdict"] == "PASS")
    weak = sum(1 for r in rows if r["verdict"] == "WEAK")
    print(f"\nPASS={passed}  WEAK={weak}  FAIL={len(failures)}")
    if failures:
        print("ISSUES:")
        for item in failures:
            print(f"  ! {item}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
