"""F-3: block-level ghost anomaly vs TruFor mask consistency.

On forged CASIA2 clean samples, a useful local-recompression cue should light up
*somewhere* and show non-trivial overlap with TruFor when both fire. On
authentic samples both maps should stay quiet.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.harness import _load_image_rgb, load_manifest  # noqa: E402
from services.core.registry import get_adapter  # noqa: E402
from services.image_forensics.geometry_cues import mask_anomaly_iou  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", default="casia2")
    ap.add_argument("--subset", default="clean")
    ap.add_argument("--split", default="test")
    ap.add_argument("--limit", type=int, default=80)
    ap.add_argument("--out", type=Path, default=ROOT / "eval" / "reports" / "local-ghost")
    args = ap.parse_args()

    rows = [
        r
        for r in load_manifest(ROOT / "eval" / "manifests" / "images_tamper.jsonl", split=args.split)
        if r.source == args.source and r.subset == args.subset
    ]
    neg = [r for r in rows if r.label == 0][: args.limit // 2]
    pos = [r for r in rows if r.label == 1][: args.limit - len(neg)]
    rows = neg + pos
    print(f"== local ghost n={len(rows)} neg={len(neg)} pos={len(pos)}")

    compression = get_adapter("compression")
    trufor = get_adapter("trufor")
    assert compression and trufor
    artifact = ROOT / ".cache" / "eval" / "local-ghost"
    artifact.mkdir(parents=True, exist_ok=True)

    records: List[Dict[str, Any]] = []
    for idx, row in enumerate(rows):
        path = row.resolve(ROOT)
        image = _load_image_rgb(path)
        stem = f"{idx:04d}"
        out_dir = artifact / stem
        # TruFor first so we can feed its mask into compression.
        import cv2

        from services.core.utils import imread

        tf = trufor.run(
            {"image": image, "source_path": str(path), "artifact_dir": out_dir, "stem": "trufor"}
        )
        # TruFor keeps the float mask off the ToolResult; reload the saved mask.
        mask = None
        candidates = sorted(out_dir.glob("trufor*mask*.png")) + sorted(
            p for p in out_dir.glob("*mask*.png") if "ghost" not in p.name
        )
        for cand in candidates:
            raw = imread(cand, cv2.IMREAD_GRAYSCALE)
            if raw is not None:
                mask = raw.astype(np.float32) / 255.0
                break

        cp = compression.run(
            {
                "image": image,
                "source_path": str(path),
                "artifact_dir": out_dir,
                "stem": "compression",
                "localization_mask": mask,
            }
        )
        m = cp.metrics or {}
        # Load anomaly npy if IoU was not computed (mask missing at run time).
        iou = float(m.get("ghost_mask_iou", -1.0))
        anom_path = out_dir / "compression_ghost_anomaly.npy"
        if iou < 0 and mask is not None and anom_path.exists():
            iou = mask_anomaly_iou(np.load(anom_path).astype(np.float32), mask)

        records.append(
            {
                "label": row.label,
                "path": str(path),
                "local_inconsistency": m.get("local_inconsistency", 0.0),
                "anomaly_area": m.get("anomaly_area", 0.0),
                "anomaly_peak": m.get("anomaly_peak", 0.0),
                "ghost_mask_iou": iou,
                "trufor_fake": float(tf.fake_score),
                "quality_estimate": m.get("quality_estimate"),
            }
        )
        if (idx + 1) % 20 == 0:
            print(f"  … {idx + 1}/{len(rows)}")

    def avg(key, label=None):
        bucket = [r for r in records if label is None or r["label"] == label]
        vals = [float(r[key]) for r in bucket if r.get(key) is not None and float(r[key]) >= 0]
        return round(float(np.mean(vals)), 4) if vals else None

    summary = {
        "n": len(records),
        "authentic": {
            "mean_local_inconsistency": avg("local_inconsistency", 0),
            "mean_anomaly_area": avg("anomaly_area", 0),
            "mean_ghost_mask_iou": avg("ghost_mask_iou", 0),
        },
        "forged": {
            "mean_local_inconsistency": avg("local_inconsistency", 1),
            "mean_anomaly_area": avg("anomaly_area", 1),
            "mean_ghost_mask_iou": avg("ghost_mask_iou", 1),
        },
        "note": (
            "Orthogonal evidence if forged IoU and anomaly_area rise vs authentic; "
            "does not vote — feeds quality_profile / localisation diagnostics."
        ),
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "metrics.json").write_text(
        json.dumps({"summary": summary, "records": records}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"wrote {args.out / 'metrics.json'}")


if __name__ == "__main__":
    main()
