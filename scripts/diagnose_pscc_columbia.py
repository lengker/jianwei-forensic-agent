"""P2-G: is PSCC's Columbia collapse wiring, or domain shift?

Runs PSCC on a handful of Columbia TIFF/BMP samples as-is, then on the same
pixels re-encoded as JPEG q90. If JPEG lifts AUC/scores toward CASIA2 while
raw TIFF stays inverted, the failure is domain (lossless vs JPEG-trained),
not a broken adapter.
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.harness import load_manifest  # noqa: E402
from eval.metrics import summarize_binary  # noqa: E402
from services.core.registry import get_adapter  # noqa: E402

TMP = ROOT / ".cache" / "pscc_diag"


def main() -> None:
    pool = [
        r
        for r in load_manifest(ROOT / "eval" / "manifests" / "images_tamper.jsonl")
        if r.source == "columbia" and r.subset == "clean"
    ]
    # Balanced 20/20 so AUC is defined; transfer collapse is the question.
    neg = [r for r in pool if r.label == 0][:20]
    pos = [r for r in pool if r.label == 1][:20]
    rows = neg + pos
    if len(rows) < 10:
        print("no columbia rows")
        raise SystemExit(1)
    print(f"balanced sample n={len(rows)} neg={len(neg)} pos={len(pos)}")

    adapter = get_adapter("psccnet")
    assert adapter is not None
    TMP.mkdir(parents=True, exist_ok=True)

    raw_scores, jpeg_scores, labels = [], [], []
    for i, row in enumerate(rows):
        path = row.resolve(ROOT)
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        jpeg_rgb = cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)

        raw = adapter.run({"image": rgb, "artifact_dir": TMP / "raw", "stem": f"r{i}"})
        jpg = adapter.run({"image": jpeg_rgb, "artifact_dir": TMP / "jpg", "stem": f"j{i}"})
        raw_scores.append(float(raw.fake_score))
        jpeg_scores.append(float(jpg.fake_score))
        labels.append(int(row.label))
        print(
            f"{path.name[:40]:<40} label={row.label} "
            f"raw={raw.fake_score:.3f} jpeg90={jpg.fake_score:.3f} "
            f"backend={raw.backend}"
        )

    m_raw = summarize_binary(labels, raw_scores)
    m_jpg = summarize_binary(labels, jpeg_scores)
    print("\n== summary ==")
    print(f"raw TIFF/BMP  n={m_raw['n']} auc={m_raw['auc']} eer={m_raw['eer']}")
    print(f"JPEG q90      n={m_jpg['n']} auc={m_jpg['auc']} eer={m_jpg['eer']}")
    print(f"mean raw={np.mean(raw_scores):.3f}  mean jpeg={np.mean(jpeg_scores):.3f}")
    if m_raw["auc"] is not None and m_jpg["auc"] is not None:
        delta = m_jpg["auc"] - m_raw["auc"]
        if delta > 0.15:
            print("diagnosis: domain shift (JPEG re-encode recovers) — wiring OK")
        elif m_raw["auc"] < 0.4 and m_jpg["auc"] < 0.4:
            print("diagnosis: still broken after JPEG — suspect adapter/preprocess")
        else:
            print("diagnosis: inconclusive; inspect per-sample table above")


if __name__ == "__main__":
    main()
