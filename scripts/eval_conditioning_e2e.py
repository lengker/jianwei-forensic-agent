"""F-4: end-to-end verdict/FPR with conditioning on vs off (same operator scores).

Always prints the conditioning diagnostic trio:
  detection_rate / quality_source distribution / factor distribution
so a mean-factor that disagrees with the per-file profile cannot go unnoticed.

Usage::

    python scripts/eval_conditioning_e2e.py --subset jpeg_q50 --source casia2 \\
        --split test --expected-quality 50 --out eval/reports/casia2-cond-e2e-jpeg_q50
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.conditioning_diag import format_conditioning_report, summarize_conditioning  # noqa: E402
from eval.harness import _load_image_rgb, load_manifest  # noqa: E402
from eval.metrics import summarize_binary  # noqa: E402
from services.core.registry import get_adapter  # noqa: E402
from services.orchestrator.evidence_fusion import fuse  # noqa: E402


def _verdict_fpr(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    neg = [r for r in rows if int(r["label"]) == 0]
    pos = [r for r in rows if int(r["label"]) == 1]

    def rate(bucket, verdict):
        return sum(1 for r in bucket if r["verdict"] == verdict) / max(len(bucket), 1)

    scores = [float(r["score"]) for r in rows]
    labels = [int(r["label"]) for r in rows]
    binary = summarize_binary(labels, scores)
    # Never default-dilute missing factors to 1.0 when averaging "fired" stats —
    # report both all-rows mean and fired-only mean via summarize_conditioning.
    return {
        "n": len(rows),
        "n_neg": len(neg),
        "n_pos": len(pos),
        "verdict_counts": dict(Counter(r["verdict"] for r in rows)),
        "authentic_manipulated_rate": round(rate(neg, "manipulated"), 4),
        "authentic_inconclusive_rate": round(rate(neg, "inconclusive"), 4),
        "authentic_genuine_rate": round(rate(neg, "genuine"), 4),
        "forged_manipulated_rate": round(rate(pos, "manipulated"), 4),
        "forged_inconclusive_rate": round(rate(pos, "inconclusive"), 4),
        "score_metrics": binary,
        "mean_authenticity": round(
            float(sum(r["authenticity"] for r in rows) / max(len(rows), 1)), 4
        ),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--subset", default="jpeg_q50")
    ap.add_argument("--source", default="casia2")
    ap.add_argument("--split", default="test")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--ops", default="trufor,mvssnet,compression")
    ap.add_argument(
        "--expected-quality",
        type=float,
        default=None,
        help="if set (e.g. 50 for jpeg_q50), alarm when detection/factor disagree",
    )
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    if args.expected_quality is None and args.subset.startswith("jpeg_q"):
        try:
            args.expected_quality = float(args.subset.replace("jpeg_q", ""))
        except ValueError:
            pass

    manifest = ROOT / "eval" / "manifests" / "images_tamper.jsonl"
    rows = [
        r
        for r in load_manifest(manifest, split=args.split)
        if r.subset == args.subset and (not args.source or r.source == args.source)
    ]
    if args.limit:
        neg = [r for r in rows if r.label == 0][: args.limit // 2]
        pos = [r for r in rows if r.label == 1][: args.limit - len(neg)]
        rows = neg + pos
    if not rows:
        raise SystemExit(f"no rows for {args.source}/{args.subset}/{args.split}")

    tools = [t for t in args.ops.split(",") if t]
    out_dir = args.out or (
        ROOT / "eval" / "reports" / f"cond-e2e-{args.source}-{args.subset}"
    )
    artifact_dir = ROOT / ".cache" / "eval" / f"cond-e2e-{args.subset}"
    artifact_dir.mkdir(parents=True, exist_ok=True)

    print(f"== conditioning e2e n={len(rows)} ops={tools} subset={args.subset}")
    on_rows: List[Dict[str, Any]] = []
    off_rows: List[Dict[str, Any]] = []
    diag_rows: List[Dict[str, Any]] = []

    for idx, row in enumerate(rows):
        path = row.resolve(ROOT)
        image = _load_image_rgb(path)
        results = []
        for tool in tools:
            adapter = get_adapter(tool)
            if adapter is None:
                continue
            results.append(
                adapter.run(
                    {
                        "image": image,
                        "source_path": str(path),
                        "artifact_dir": artifact_dir / f"{idx:05d}",
                        "stem": tool,
                    }
                )
            )
        evidence = [r for r in results if getattr(r, "role", "evidence") != "conditioning"]
        planned_on = list(tools)
        planned_off = [t for t in tools if t != "compression"]

        fusion_on = fuse(results, planned=planned_on)
        fusion_off = fuse(evidence, planned=planned_off)

        profile = fusion_on.quality_profile or {}
        diag_rows.append(
            {
                "path": str(path),
                "suffix": path.suffix.lower(),
                "label": row.label,
                "subset": row.subset,
                "quality_estimate": profile.get("quality_estimate", -1),
                "quality_source": profile.get("quality_source", "unknown"),
                "factor": float(fusion_on.condition_factors_combined or 1.0),
                "factor_parts": dict(fusion_on.condition_factor_parts or {}),
                "ghost_best": profile.get("best_quality"),
                "ghost_trustworthy": profile.get("ghost_trustworthy"),
            }
        )

        def pack(fusion, tag):
            # Canonical run row for tune_operating_point / check_acceptance.
            return {
                "run_id": f"{args.source}:{args.subset}:{idx:05d}",
                "tag": tag,
                "path": str(path),
                "source": row.source,
                "subset": row.subset,
                "split": row.split,
                "label": int(row.label),
                "authenticity": float(fusion.authenticity_score),
                "confidence": float(fusion.authenticity_score_confidence),
                "coverage": float(fusion.coverage),
                "n_usable": int(fusion.n_usable),
                "n_planned": int(fusion.n_planned),
                "verdict": fusion.verdict,
                "score": 1.0 - float(fusion.authenticity_score),
                "condition_factors_combined": float(fusion.condition_factors_combined or 1.0),
                "condition_factor_parts": dict(fusion.condition_factor_parts or {}),
                "quality_estimate": (fusion.quality_profile or {}).get("quality_estimate"),
                "quality_source": (fusion.quality_profile or {}).get("quality_source"),
                "conditions": {
                    "quality_estimate": (fusion.quality_profile or {}).get("quality_estimate"),
                    "quality_source": (fusion.quality_profile or {}).get("quality_source"),
                    "factor": float(fusion.condition_factors_combined or 1.0),
                    "factor_parts": dict(fusion.condition_factor_parts or {}),
                },
            }

        on_rows.append(pack(fusion_on, "on"))
        off_rows.append(pack(fusion_off, "off"))
        if (idx + 1) % 50 == 0:
            print(f"  … {idx + 1}/{len(rows)}")

    cond_diag = summarize_conditioning(
        diag_rows, expected_quality=args.expected_quality
    )
    print(format_conditioning_report(cond_diag))

    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "meta": {
            "subset": args.subset,
            "source": args.source,
            "split": args.split,
            "n": len(rows),
            "ops": tools,
            "expected_quality": args.expected_quality,
        },
        "conditioning_diagnostics": cond_diag,
        "conditioning_on": _verdict_fpr(on_rows),
        "conditioning_off": _verdict_fpr(off_rows),
        "per_sample_conditioning": diag_rows,
    }
    on = summary["conditioning_on"]
    off = summary["conditioning_off"]
    summary["delta"] = {
        "authentic_manipulated_rate": round(
            on["authentic_manipulated_rate"] - off["authentic_manipulated_rate"], 4
        ),
        "authentic_inconclusive_rate": round(
            on["authentic_inconclusive_rate"] - off["authentic_inconclusive_rate"], 4
        ),
        "verdict_manipulated": on["verdict_counts"].get("manipulated", 0)
        - off["verdict_counts"].get("manipulated", 0),
        "verdict_inconclusive": on["verdict_counts"].get("inconclusive", 0)
        - off["verdict_counts"].get("inconclusive", 0),
        "mean_authenticity": round(on["mean_authenticity"] - off["mean_authenticity"], 4),
        "score_eer": (on.get("score_metrics") or {}).get("eer"),
        "score_eer_off": (off.get("score_metrics") or {}).get("eer"),
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "metrics.json"
    path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    # Per-run JSONL for offline operating-point search (canonical schema).
    runs_path = out_dir / "runs.jsonl"
    with runs_path.open("w", encoding="utf-8") as fh:
        for row in on_rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps(summary["delta"], indent=2, ensure_ascii=False))
    print(
        f"OFF authentic→manipulated={off['authentic_manipulated_rate']:.3f} "
        f"inconclusive={off['authentic_inconclusive_rate']:.3f} | "
        f"ON  authentic→manipulated={on['authentic_manipulated_rate']:.3f} "
        f"inconclusive={on['authentic_inconclusive_rate']:.3f} | "
        f"factor_mean={cond_diag['factor_mean_all']} "
        f"detection={cond_diag['detection_rate']}"
    )
    print(f"wrote {path}")
    print(f"wrote {runs_path} ({len(on_rows)} runs)")
    if cond_diag.get("alarm_mean_factor_too_high"):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
