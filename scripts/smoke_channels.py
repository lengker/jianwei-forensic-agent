"""End-to-end channel smoke test against a *running* stack.

Exercises every user-facing path the way the browser does (through the Next
dev/prod proxy when ``--base http://127.0.0.1:3000``) and prints PASS/FAIL per
item:

    health · models · image(aigc) · video · audio · evidence · timeline ·
    report · status · invalid extension (415) · path traversal (400)

It exists because point-testing the image channel hid two hard process aborts
(effort/CLIP OOM during an aigc job, and a librosa/numba ``LLVM ERROR`` during an
audio job). Both killed the API — after which every request returned 500 through
the proxy — so "the image path works" was not evidence that the product works.

Usage::

    python scripts/smoke_channels.py                      # assumes :3000 proxy
    python scripts/smoke_channels.py --base http://127.0.0.1:8000 --api-key K
    python scripts/smoke_channels.py --skip-video         # if ffmpeg is absent

Missing media is generated automatically (a 3 s mp4 via OpenCV, a 2 s wav via
``wave``), so no fixtures need to be committed.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
import uuid
import wave
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _make_video(path: Path) -> bool:
    import cv2
    import numpy as np

    candidates = [
        ROOT / "apps" / "web" / "public" / "samples" / "sample_photo.jpg",
        ROOT / "apps" / "web" / "public" / "samples" / "cnn_real.png",
    ]
    frame = None
    for candidate in candidates:
        if not candidate.exists():
            continue
        data = np.fromfile(str(candidate), dtype=np.uint8)
        frame = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if frame is not None:
            break
    if frame is None:
        return False
    frame = cv2.resize(frame, (256, 256))
    path.parent.mkdir(parents=True, exist_ok=True)
    for fourcc in ("mp4v", "avc1", "XVID"):
        writer = cv2.VideoWriter(
            str(path), cv2.VideoWriter_fourcc(*fourcc), 25.0, (256, 256)
        )
        if not writer.isOpened():
            continue
        for index in range(75):
            shot = frame.copy()
            cv2.circle(shot, (50 + index * 2, 128), 12, (0, 200, 255), -1)
            writer.write(shot)
        writer.release()
        if path.exists() and path.stat().st_size > 1000:
            return True
    return False


def _make_wav(path: Path, seconds: float = 2.0, rate: int = 16000) -> bool:
    import numpy as np

    path.parent.mkdir(parents=True, exist_ok=True)
    t = np.linspace(0, seconds, int(rate * seconds), endpoint=False)
    signal = (
        0.3 * np.sin(2 * np.pi * 180 * t)
        + 0.15 * np.sin(2 * np.pi * 360 * t)
        + 0.02 * np.random.randn(t.size)
    )
    pcm = (np.clip(signal, -1, 1) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(pcm.tobytes())
    return True


class Client:
    def __init__(self, base: str, api_key: Optional[str], timeout: float = 90.0) -> None:
        self.base = base.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout

    def _headers(self, extra: Optional[Dict[str, str]] = None) -> Dict[str, str]:
        headers = dict(extra or {})
        if self.api_key:
            headers["X-API-Key"] = self.api_key
        return headers

    def get(self, path: str) -> Tuple[Optional[int], bytes]:
        request = urllib.request.Request(
            self.base + path, headers=self._headers(), method="GET"
        )
        return self._do(request)

    def post_multipart(
        self,
        path: str,
        file_path: Path,
        field_name: str = "file",
        extra_fields: Optional[Dict[str, str]] = None,
        filename_override: Optional[str] = None,
        payload: Optional[bytes] = None,
    ) -> Tuple[Optional[int], bytes]:
        boundary = "----smoke" + uuid.uuid4().hex
        raw = payload if payload is not None else file_path.read_bytes()
        name = filename_override or Path(file_path).name
        chunks = []
        for key, value in (extra_fields or {}).items():
            chunks.append(
                f'--{boundary}\r\nContent-Disposition: form-data; name="{key}"\r\n\r\n{value}\r\n'
            )
        chunks.append(
            f'--{boundary}\r\nContent-Disposition: form-data; name="{field_name}"; '
            f'filename="{name}"\r\nContent-Type: application/octet-stream\r\n\r\n'
        )
        body = "".join(chunks).encode() + raw + f"\r\n--{boundary}--\r\n".encode()
        request = urllib.request.Request(
            self.base + path,
            data=body,
            headers=self._headers(
                {"Content-Type": f"multipart/form-data; boundary={boundary}"}
            ),
            method="POST",
        )
        return self._do(request)

    def _do(self, request: urllib.request.Request) -> Tuple[Optional[int], bytes]:
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                return response.status, response.read()
        except urllib.error.HTTPError as exc:
            return exc.code, exc.read()
        except Exception as exc:  # connection refused after a crash lands here
            return None, str(exc).encode()


def _wait(client: Client, job_id: str, tries: int = 120, delay: float = 3.0) -> Optional[Dict[str, Any]]:
    for _ in range(tries):
        status, body = client.get(f"/api/analysis/{job_id}")
        if status == 200:
            payload = json.loads(body)
            if payload.get("status") in ("completed", "failed"):
                return payload
        elif status is None:
            return None
        time.sleep(delay)
    return None


def _upload_and_wait(
    client: Client, path: Path, mode: str = "forensics", **kwargs
) -> Optional[Dict[str, Any]]:
    status, body = client.post_multipart(
        "/api/upload", path, extra_fields={"analysis_mode": mode}, **kwargs
    )
    if status != 200:
        print(f"    upload failed: {status} {body[:160]!r}")
        return None
    job_id = json.loads(body)["job_id"]
    return _wait(client, job_id)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="http://127.0.0.1:3000", help="next proxy or API origin")
    parser.add_argument("--api-key", default=os.getenv("API_KEY") or None)
    parser.add_argument("--workdir", type=Path, default=ROOT / ".cache" / "smoke")
    parser.add_argument("--skip-video", action="store_true")
    parser.add_argument("--skip-audio", action="store_true")
    args = parser.parse_args(argv)

    client = Client(args.base, args.api_key)
    results: List[Tuple[str, str, str]] = []

    def record(name: str, ok: bool, detail: str = "") -> None:
        results.append((name, "PASS" if ok else "FAIL", detail))
        print(f"[{'PASS' if ok else 'FAIL'}] {name}  {detail}")

    exit_code = 0

    status, body = client.get("/api/health")
    health = json.loads(body) if status == 200 and body.startswith(b"{") else {}
    record(
        "GET /api/health",
        status == 200 and health.get("status") == "ok",
        f"gpu={(health.get('gpu') or {}).get('available')} auth={((health.get('auth') or {}).get('api_key_enabled'))}",
    )

    status, body = client.get("/api/models")
    record("GET /api/models", status == 200, f"{status}")

    sample = ROOT / "apps" / "web" / "public" / "samples" / "cnn_real.png"
    if sample.exists():
        payload = _upload_and_wait(client, sample, mode="aigc")
        fusion = (payload or {}).get("fusion") or {}
        record(
            "AIGC 模式任务",
            bool(payload) and payload.get("status") == "completed",
            f"verdict={fusion.get('verdict')} usable={fusion.get('n_usable')}/{fusion.get('n_planned')}",
        )
        if payload:
            job_id = payload.get("job_id")
            for name, path in (
                ("GET evidence", f"/api/analysis/{job_id}/evidence"),
                ("GET timeline", f"/api/analysis/{job_id}/timeline"),
                ("GET report", f"/api/report/{job_id}"),
                ("GET status", f"/api/analysis/{job_id}/status"),
            ):
                code, body = client.get(path)
                record(name, code == 200, f"{code} {len(body)} bytes")
    else:
        record("AIGC 模式任务", False, "sample image missing")

    if not args.skip_video:
        video = args.workdir / "smoke.mp4"
        if video.exists() or _make_video(video):
            payload = _upload_and_wait(client, video)
            fusion = (payload or {}).get("fusion") or {}
            record(
                "视频任务",
                bool(payload) and payload.get("status") == "completed",
                f"verdict={fusion.get('verdict')} unvalidated={fusion.get('unvalidated_modalities')}",
            )
        else:
            record("视频任务", False, "could not synthesise a video (no codec)")

    if not args.skip_audio:
        audio = args.workdir / "smoke.wav"
        if audio.exists() or _make_wav(audio):
            payload = _upload_and_wait(client, audio)
            fusion = (payload or {}).get("fusion") or {}
            record(
                "音频任务",
                bool(payload) and payload.get("status") == "completed",
                f"verdict={fusion.get('verdict')} usable={fusion.get('n_usable')}/{fusion.get('n_planned')}",
            )
        else:
            record("音频任务", False, "could not synthesise a wav")

    status, _ = client.post_multipart(
        "/api/upload",
        Path("evil.exe"),
        payload=b"MZ",
        filename_override="evil.exe",
    )
    record("拒绝非法扩展名 (415)", status == 415, f"status={status}")

    status, _ = client.post_multipart(
        "/api/upload",
        Path("passwd.png"),
        payload=b"xx",
        filename_override="../../etc/passwd.png",
    )
    record("路径穿越被拒 (400)", status == 400, f"status={status}")

    failures = [item for item in results if item[1] == "FAIL"]
    print()
    print("=" * 60)
    print(f"TOTAL {len(results)}  PASS {len(results) - len(failures)}  FAIL {len(failures)}")
    for name, _, detail in failures:
        print(f"  FAILED: {name}  {detail}")
    if failures:
        exit_code = 1
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())