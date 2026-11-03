"""AIGC channel e2e on GenImage-tiny (A1 acceptance).

Runs effort+npr+univfd → fuse → hard_verdict_table. Writes runs.jsonl for
``check_acceptance.py``.

    python scripts/eval_aigc_e2e.py --source genimage_tiny --split test \\
        --out eval/reports/genimage-aigc-e2e
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.harness import _load_image_rgb, load_manifest  # noqa: E402
from eval.verdict_metrics import hard_verdict_table  # noqa: E402
from services.core.registry import get_adapter  # noqa: E402
from services.orchestrator.evidence_fusion import fuse  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", default="genimage_tiny")
    ap.add_argument("--subset", default="clean")
    ap.add_argument("--split", default="test")
    ap.add_argument("--ops", default="effort,npr,univfd")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    rows = [
        r
        for r in load_manifest(ROOT / "eval" / "manifests" / "images_aigc.jsonl", split=args.split)
        if r.subset == args.subset and (not args.source or r.source == args.source)
    ]
    if args.limit:
        neg = [r for r in rows if r.label == 0][: args.limit // 2]
        pos = [r for r in rows if r.label == 1][: args.limit - len(neg)]
        rows = neg + pos
    if not rows:
        raise SystemExit("no rows")

    tools = [t for t in args.ops.split(",") if t]
    out_dir = args.out or (
        ROOT / "eval" / "reports" / f"aigc-e2e-{args.source}-{args.subset}"
    )
    artifact_dir = ROOT / ".cache" / "eval" / f"aigc-e2e-{args.subset}"
    artifact_dir.mkdir(parents=True, exist_ok=True)

    print(f"== aigc e2e n={len(rows)} ops={tools} source={args.source}")
    for t in tools:
        get_adapter(t).load_model()

    runs: List[Dict[str, Any]] = []
    for idx, row in enumerate(rows):
        path = row.resolve(ROOT)
        image = _load_image_rgb(path)
        results = []
        for tool in tools:
            results.append(
                get_adapter(tool).run(
                    {
                        "image": image,
                        "source_path": str(path),
                        "artifact_dir": artifact_dir / f"{idx:05d}" / tool,
                        "stem": tool,
                    }
                )
            )
        fusion = fuse(results, planned=tools)
        runs.append(
            {
                "run_id": f"{args.source}:{args.subset}:{idx:05d}",
                "tag": "on",
                "path": str(path),
                "source": row.source,
                "subset": args.subset,
                "split": row.split,
                "label": int(row.label),
                "authenticity": float(fusion.authenticity_score),
                "confidence": float(fusion.authenticity_score_confidence),
                "coverage": float(fusion.coverage),
                "n_usable": int(fusion.n_usable),
                "n_planned": int(fusion.n_planned),
                "verdict": fusion.verdict,
                "score": 1.0 - float(fusion.authenticity_score),
            }
        )
        if (idx + 1) % 25 == 0:
            print(f"  … {idx + 1}/{len(rows)}")

    table = hard_verdict_table(runs)
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "meta": {
            "source": args.source,
            "subset": args.subset,
            "split": args.split,
            "n": len(rows),
            "ops": tools,
            "thresholds": "genimage_tiny#dev FPR≈5%",
        },
        "hard_verdict": table,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    with (out_dir / "runs.jsonl").open("w", encoding="utf-8") as fh:
        for r in runs:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(json.dumps(table, indent=2))
    print(f"wrote {out_dir}")
    # A1 gate
    fa = table["hard_false_accuse"]
    tpr = table["hard_tpr"]
    ok = fa is not None and tpr is not None and fa <= 0.05 and tpr >= 0.90
    print(f"A1 {'PASS' if ok else 'NO-PASS'}: FA={fa} (≤0.05) TPR={tpr} (≥0.90)")
    raise SystemExit(0 if ok else 2)


if __name__ == "__main__":
    main()
