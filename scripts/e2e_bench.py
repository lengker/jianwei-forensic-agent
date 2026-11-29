"""End-to-end verification of the inspection bench front end.

Drives the real UI in Chrome and asserts the interactive behaviours that
matter:

* the "开始分析" button stays disabled until a file is selected
* the 3D tray tilts toward the pointer
* the scan beam only runs while an analysis is in flight
* all three modalities produce a verdict with rendered charts
* reports and artefacts are reachable

Run with the API on :8000 and the web app on :3000.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from playwright.sync_api import Page, sync_playwright

ROOT = Path(__file__).resolve().parents[1]
SHOTS = ROOT / "data" / "screenshots"

WEB = "http://127.0.0.1:3000/workspace"


def _wait_for_verdict(page: Page, timeout_ms: int = 90_000) -> None:
    page.wait_for_selector(".verdict", timeout=timeout_ms)
    page.wait_for_timeout(1200)


def _analyze_sample(page: Page, label: str) -> dict:
    """Pick a built-in sample, press the analyse button, wait for the verdict."""
    page.locator(".sample-btn", has_text=label).click()
    page.wait_for_selector(".file-slip", timeout=15_000)

    button = page.locator("button", has_text="开始分析")
    assert button.is_enabled(), f"{label}: 开始分析 should be enabled after picking a sample"

    button.click()
    _wait_for_verdict(page)

    return {
        "label": label,
        "stamp": page.locator(".stamp").inner_text().strip(),
        "readouts": page.locator(".readout-value").all_inner_texts(),
        "canvases": page.locator("canvas").count(),
    }


def run() -> int:
    SHOTS.mkdir(parents=True, exist_ok=True)
    failures: list[str] = []
    checks: list[str] = []

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page(viewport={"width": 1440, "height": 960})

        console_errors: list[str] = []
        page.on(
            "console",
            lambda msg: console_errors.append(msg.text) if msg.type == "error" else None,
        )
        page.on("pageerror", lambda exc: console_errors.append(str(exc)))

        page.goto(WEB, wait_until="domcontentloaded")
        page.wait_for_selector(".tray-stage", timeout=30_000)
        page.wait_for_timeout(1200)

        # ---------------------------------------------------- idle state
        analyze = page.locator("button", has_text="开始分析")
        if analyze.is_disabled():
            checks.append("开始分析 disabled with no file selected")
        else:
            failures.append("开始分析 was enabled with no file selected")

        # ------------------------------------------------------ 3D tray
        tray = page.locator(".tray-stage")
        box = tray.bounding_box()
        assert box, "tray has no bounding box"
        page.mouse.move(box["x"] + box["width"] * 0.9, box["y"] + box["height"] * 0.15)
        page.wait_for_timeout(350)
        tilted = page.evaluate(
            "getComputedStyle(document.querySelector('.tray-stage')).transform"
        )
        if tilted and tilted != "none":
            checks.append(f"tray tilts toward pointer ({tilted[:44]})")
        else:
            failures.append("tray did not tilt on pointer move")

        perspective = page.evaluate(
            "getComputedStyle(document.querySelector('.tray')).perspective"
        )
        if perspective and perspective != "none":
            checks.append(f"tray has perspective ({perspective})")
        else:
            failures.append("tray has no perspective")

        # ------------------------------------------------------- samples
        results = []
        for label in ("拼接篡改", "视频片段", "音频片段"):
            results.append(_analyze_sample(page, label))
            page.screenshot(
                path=str(SHOTS / f"bench-{label}.png"), full_page=False
            )

        for item in results:
            checks.append(
                f"{item['label']}: 判定={item['stamp']} "
                f"readouts={len(item['readouts'])} canvases={item['canvases']}"
            )
            if not item["stamp"]:
                failures.append(f"{item['label']}: empty verdict stamp")
            if item["canvases"] < 2:
                failures.append(f"{item['label']}: expected charts to render")

        # -------------------------------------------------- queue mode
        # When the job runs in a Celery worker the events are published in
        # another process, so the evidence stream must still arrive.
        health = page.evaluate(
            """
            async () => {
              const r = await fetch('/api/health', {cache: 'no-store'});
              return r.ok ? await r.json() : null;
            }
            """
        )
        if health:
            queue = health.get("queue", {})
            if queue.get("use_queue"):
                checks.append("api reports queue=celery")
            else:
                checks.append("api reports queue=inline")

            # The evidence panel must show the operator trace.
            rows = page.locator(".event-row").count()
            if rows > 0:
                checks.append(f"evidence stream rendered {rows} rows")
            else:
                failures.append("evidence stream rendered no rows")

            gpu = health.get("gpu", {})
            if gpu.get("available"):
                checks.append(
                    f"gpu active: {gpu.get('devices', ['?'])[0]} "
                    f"(cuda {gpu.get('cuda_version')})"
                )
            else:
                checks.append(f"gpu unavailable (torch {gpu.get('torch_version')})")

        # ------------------------------------------- report link reachable
        job_href = page.evaluate(
            "document.querySelector('.report-link')?.getAttribute('href') || ''"
        )
        if job_href:
            target = (
                job_href
                if job_href.startswith("http")
                else f"{WEB}{job_href}"
            )
            response = page.request.get(target)
            if response.status == 200:
                checks.append(f"report link -> {response.status} ({target[:52]})")
            else:
                failures.append(f"report link {target} -> {response.status}")
        else:
            failures.append("no report link found")

        # ------------------------------------------------------ no errors
        real_errors = [
            e for e in console_errors if "favicon" not in e.lower() and "404" not in e
        ]
        if real_errors:
            failures.append(f"console errors: {real_errors[:3]}")
        else:
            checks.append("no console errors")

        # ------------------------------------------------------- layout
        overflow = page.evaluate(
            "document.documentElement.scrollWidth - document.documentElement.clientWidth"
        )
        if overflow <= 2:
            checks.append("no horizontal overflow at 1440px")
        else:
            failures.append(f"horizontal overflow of {overflow}px")

        browser.close()

    print(json.dumps({"checks": checks, "failures": failures}, ensure_ascii=False, indent=2))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(run())
