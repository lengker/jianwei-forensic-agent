"""Pixel-level verification of the bench's 3D and motion layer.

Screenshots cannot be reviewed directly in this environment, so the
rendered output is inspected programmatically instead: element geometry,
composited styles and animation state are sampled from a real Chrome
instance.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
WEB = "http://127.0.0.1:3000/workspace"


def run() -> int:
    checks: list[str] = []
    failures: list[str] = []

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page(viewport={"width": 1440, "height": 960})
        page.goto(WEB, wait_until="domcontentloaded")
        page.wait_for_selector(".tray-stage", timeout=30_000)
        page.wait_for_timeout(700)

        # ---------------------------------------------------- tray depth
        tray = page.evaluate(
            """
            () => {
              const t = document.querySelector('.tray');
              const s = document.querySelector('.tray-stage');
              const cs = getComputedStyle(t);
              const ss = getComputedStyle(s);
              const edge = getComputedStyle(s, '::after');
              const grid = getComputedStyle(document.querySelector('.tray-grid'));
              return {
                perspective: cs.perspective,
                transformStyle: ss.transformStyle,
                edgeTransform: edge.transform,
                edgeHeight: edge.height,
                gridSize: grid.backgroundSize,
              };
            }
            """
        )
        checks.append(f"tray: perspective={tray['perspective']} style={tray['transformStyle']}")
        checks.append(f"tray edge: {tray['edgeHeight']} @ {tray['edgeTransform']}")
        checks.append(f"tray grid: {tray['gridSize']}")
        if tray["perspective"] == "none":
            failures.append("tray missing perspective")
        if "preserve-3d" not in tray["transformStyle"]:
            failures.append("tray missing preserve-3d")
        if tray["edgeHeight"] == "0px":
            failures.append("tray edge thickness not rendered")

        # -------------------------------------------------- idle vs busy
        beam_idle = page.evaluate(
            """
            () => {
              const b = document.querySelector('.scanbeam');
              const cs = getComputedStyle(b);
              return {opacity: cs.opacity, anim: cs.animationName};
            }
            """
        )
        checks.append(f"beam idle: opacity={beam_idle['opacity']} anim={beam_idle['anim']}")

        # --------------------------------------------------- run analysis
        page.locator(".sample-btn", has_text="拼接篡改").click()
        page.wait_for_selector(".file-slip", timeout=15_000)
        page.locator("button", has_text="开始分析").click()

        page.wait_for_timeout(1200)
        beam_busy = page.evaluate(
            """
            () => {
              const b = document.querySelector('.scanbeam');
              const cs = getComputedStyle(b);
              // The sweep itself lives on the ::before/::after pseudo
              // elements, not on the host.
              const before = getComputedStyle(b, '::before');
              return {
                opacity: cs.opacity,
                anim: before.animationName,
                duration: before.animationDuration,
                timing: before.animationTimingFunction,
              };
            }
            """
        )
        checks.append(
            f"beam busy: opacity={beam_busy['opacity']} anim={beam_busy['anim']} "
            f"dur={beam_busy['duration']} timing={beam_busy['timing']}"
        )
        if beam_busy["opacity"] in ("0", "0.0"):
            failures.append("scan beam not visible during analysis")
        if beam_busy["anim"] == "none":
            failures.append("scan beam has no animation")

        # ------------------------------------------------- wait for result
        page.wait_for_selector(".verdict", timeout=90_000)
        page.wait_for_timeout(1400)

        stamp = page.evaluate(
            """
            () => {
              const s = document.querySelector('.stamp');
              const cs = getComputedStyle(s);
              const r = s.getBoundingClientRect();
              return {
                text: s.innerText.trim(),
                transform: cs.transform,
                anim: cs.animationName,
                borderWidth: cs.borderWidth,
                borderColor: cs.borderColor,
                bg: cs.backgroundColor,
                w: Math.round(r.width),
                h: Math.round(r.height),
              };
            }
            """
        )
        checks.append(
            f"stamp: '{stamp['text']}' {stamp['w']}x{stamp['h']} "
            f"border={stamp['borderWidth']} {stamp['borderColor']}"
        )
        checks.append(f"stamp animation: {stamp['anim']}")
        if stamp["transform"] == "none":
            failures.append("stamp is not rotated")
        if "matrix" not in stamp["transform"]:
            failures.append("stamp transform not applied")
        if stamp["borderWidth"] == "0px":
            failures.append("stamp has no border")

        # ------------------------------------------------- readout motion
        readout = page.evaluate(
            """
            () => {
              const r = document.querySelector('.readout-value');
              const cs = getComputedStyle(r);
              return {
                font: cs.fontFamily.split(',')[0],
                size: cs.fontSize,
                anim: cs.animationName,
              };
            }
            """
        )
        checks.append(f"readout: {readout['font']} {readout['size']} anim={readout['anim']}")
        if "Mono" not in readout["font"]:
            failures.append("readout is not using the monospace face")

        # --------------------------------------------- media depth & hover
        media = page.evaluate(
            """
            () => {
              const m = document.querySelector('.media-box');
              if (!m) return null;
              const cs = getComputedStyle(m);
              const img = m.querySelector('img');
              return {
                perspective: cs.perspective,
                shadow: cs.boxShadow.slice(0, 60),
                imgTransform: img ? getComputedStyle(img).transform : null,
              };
            }
            """
        )
        if media:
            checks.append(f"media: perspective={media['perspective']}")
            checks.append(f"media shadow: {media['shadow']}")
            if media["perspective"] == "none":
                failures.append("media box has no perspective")

        # ------------------------------------------- side blocks hoverable
        side = page.evaluate(
            """
            () => {
              const s = document.querySelector('.side-block');
              if (!s) return null;
              const cs = getComputedStyle(s);
              return {transition: cs.transitionProperty, transform: cs.transform};
            }
            """
        )
        if side:
            checks.append(f"side-block transition: {side['transition']}")
            if "transform" not in side["transition"]:
                failures.append("side blocks do not animate on hover")

        # ------------------------------------------------ reduced motion
        reduced = browser.new_context(
            viewport={"width": 1440, "height": 960},
            reduced_motion="reduce",
        )
        rpage = reduced.new_page()
        rpage.goto(WEB, wait_until="domcontentloaded")
        rpage.wait_for_selector(".tray-stage", timeout=30_000)
        rpage.wait_for_timeout(600)
        rm = rpage.evaluate(
            """
            () => {
              const s = document.querySelector('.tray-stage');
              const b = document.querySelector('.scanbeam');
              return {
                transform: getComputedStyle(s).transform,
                beamDisplay: getComputedStyle(b).display,
              };
            }
            """
        )
        checks.append(f"reduced-motion: transform={rm['transform']} beam={rm['beamDisplay']}")
        if rm["transform"] != "none":
            failures.append("reduced motion still applies 3D transform")
        if rm["beamDisplay"] != "none":
            failures.append("reduced motion still shows the scan beam")
        reduced.close()

        browser.close()

    print(json.dumps({"checks": checks, "failures": failures}, ensure_ascii=False, indent=2))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(run())
