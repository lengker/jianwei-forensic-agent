"""Calibration probe: run the real image pipeline on controlled variants.

Answers two questions the unit tests do not:

1. Does an untouched *genuine* photograph come out as genuine?
2. Does ordinary post-processing (re-compression, resizing, screenshot
   downscale, brightness) flip a genuine photo to "manipulated"?

Usage::

    python scripts/eval_calibration.py [--tools trufor,mvssnet,psccnet,fft,wavelet,noise]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from services.core.registry import get_adapter  # noqa: E402
from services.orchestrator.evidence_fusion import fuse  # noqa: E402
SAMPLES = ROOT / "apps" / "web" / "public" / "samples"
TMP = ROOT / ".cache" / "calibration"


def load(path: Path) -> np.ndarray:
    import cv2

    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"cannot read {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def variants() -> Dict[str, np.ndarray]:
    """A genuine photo plus the transformations a real photo normally undergoes."""
    import cv2

    base = load(SAMPLES / "cnn_real.png")
    out: Dict[str, np.ndarray] = {"original_real": base}

    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(base, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 55])
    out["jpeg_q55"] = cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)

    small = cv2.resize(base, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    out["down_up_0.5"] = cv2.resize(small, (base.shape[1], base.shape[0]), interpolation=cv2.INTER_CUBIC)

    out["bright_+12%"] = np.clip(base.astype(np.float32) * 1.12 + 8, 0, 255).astype(np.uint8)
    out["sharpened"] = cv2.addWeighted(base, 1.6, cv2.GaussianBlur(base, (3, 3), 0), -0.6, 0)

    scene = load(SAMPLES / "sample_photo.jpg")
    out["synthetic_scene"] = scene
    out["synthetic_spliced"] = load(SAMPLES / "sample_tampered.jpg")
    out["cnn_fake"] = load(SAMPLES / "cnn_fake.png")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tools", default="trufor,mvssnet,psccnet,fft,wavelet,noise")
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()
    tools: List[str] = [t for t in args.tools.split(",") if t]

    TMP.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, image in variants().items():
        results = []
        for tool in tools:
            adapter = get_adapter(tool)
            if adapter is None:
                continue
            result = adapter.run(
                {"image": image, "artifact_dir": TMP / name, "stem": tool}
            )
            results.append(result)
        if not results:
            continue
        fusion = fuse(results)
        rows.append(
            {
                "variant": name,
                "authenticity": fusion.authenticity_score,
                "risk": fusion.risk_level.value,
                "agreement": fusion.agreement,
                "tools": {
                    r.tool: {
                        "fake": round(r.fake_score, 3),
                        "loc": round(r.localization_score, 3),
                        "rel": round(r.reliability_score, 3),
                        "backend": r.backend,
                        "status": r.status,
                    }
                    for r in results
                },
            }
        )
        print(f"\n== {name} ==  authenticity={fusion.authenticity_score:.3f} risk={fusion.risk_level.value}")
        for r in results:
            print(
                f"   {r.tool:<10} fake={r.fake_score:.3f} loc={r.localization_score:.3f} "
                f"rel={r.reliability_score:.3f} backend={r.backend} status={r.status}"
            )

    print("\n{:<20} {:>7} {:>10} {:>10}".format("variant", "auth", "risk", "agreement"))
    for row in rows:
        print("{:<20} {:>7.3f} {:>10} {:>10.3f}".format(row["variant"], row["authenticity"], row["risk"], row["agreement"]))

    if args.json:
        args.json.write_text(json.dumps(rows, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()