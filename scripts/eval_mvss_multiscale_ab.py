"""M2-1b: MVSS single-512 vs multi-scale A/B (same samples, one model load).

TruFor stays on ``resize_policy=none`` (M2-1a failed). Compression fixed.
Locked target: jpeg_q50 hard-TPR ≥60%, FA ≤1%.

Usage::

    python scripts/eval_mvss_multiscale_ab.py --subset jpeg_q50 --limit 100
    python scripts/eval_mvss_multiscale_ab.py --subset jpeg_q50 \\
        --out eval/reports/mvss-multiscale-ab-q50
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.harness import _load_image_rgb, load_manifest  # noqa: E402
from eval.verdict_metrics import hard_verdict_table  # noqa: E402
from services.core.registry import get_adapter  # noqa: E402
from services.orchestrator.evidence_fusion import fuse  # noqa: E402

POLICIES_DEFAULT = ("single", "multi")


def _summarise(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    table = hard_verdict_table(rows)
    return {
        "n": table["n"],
        "n_authentic": table["n_authentic"],
        "n_manipulated": table["n_manipulated"],
        "hard_false_accuse": table["hard_false_accuse"],
        "hard_false_accuse_ci95": table["hard_false_accuse_ci95"],
        "hard_tnr": table["hard_tnr"],
        "hard_tpr": table["hard_tpr"],
        "hard_miss": table["hard_miss"],
        "inconclusive_rate": table["inconclusive_rate"],
        "counts": table["counts"],
        "mean_mvss_fake_auth": round(
            float(
                sum(r["mvss_fake"] for r in rows if int(r["label"]) == 0)
                / max(sum(1 for r in rows if int(r["label"]) == 0), 1)
            ),
            4,
        ),
        "mean_mvss_fake_manip": round(
            float(
                sum(r["mvss_fake"] for r in rows if int(r["label"]) == 1)
                / max(sum(1 for r in rows if int(r["label"]) == 1), 1)
            ),
            4,
        ),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--subset", default="jpeg_q50")
    ap.add_argument("--source", default="casia2")
    ap.add_argument("--split", default="test")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--policies", default=",".join(POLICIES_DEFAULT))
    ap.add_argument(
        "--multi-scales",
        default="",
        help="comma sizes for scale_policy=multi (default: adapter options / 384,512,768)",
    )
    ap.add_argument("--scale-fuse", default="max", choices=["max", "mean"])
    ap.add_argument("--ops", default="trufor,mvssnet,compression")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--target-tpr", type=float, default=0.60)
    ap.add_argument("--max-fa", type=float, default=0.01)
    args = ap.parse_args()

    policies = [p.strip() for p in args.policies.split(",") if p.strip()]
    tools = [t for t in args.ops.split(",") if t]
    if "mvssnet" not in tools:
        raise SystemExit("--ops must include mvssnet")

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

    out_dir = args.out or (
        ROOT / "eval" / "reports" / f"mvss-multiscale-ab-{args.source}-{args.subset}"
    )
    artifact_dir = ROOT / ".cache" / "eval" / f"mvss-ms-ab-{args.subset}"
    artifact_dir.mkdir(parents=True, exist_ok=True)

    adapters = {t: get_adapter(t) for t in tools}
    missing = [t for t, a in adapters.items() if a is None]
    if missing:
        raise SystemExit(f"adapters missing: {missing}")

    print(
        f"== MVSS multiscale A/B n={len(rows)} policies={policies} "
        f"ops={tools} subset={args.subset}"
    )
    adapters["mvssnet"].load_model()
    if "trufor" in adapters and adapters["trufor"] is not None:
        adapters["trufor"].load_model()

    per_policy: Dict[str, List[Dict[str, Any]]] = {p: [] for p in policies}

    for idx, row in enumerate(rows):
        path = row.resolve(ROOT)
        image = _load_image_rgb(path)
        sample_dir = artifact_dir / f"{idx:05d}"
        sample_dir.mkdir(parents=True, exist_ok=True)

        companions = []
        for tool in tools:
            if tool == "mvssnet":
                continue
            payload = {
                "image": image,
                "source_path": str(path),
                "artifact_dir": sample_dir / tool,
                "stem": tool,
            }
            if tool == "trufor":
                payload["resize_policy"] = "none"
            companions.append(adapters[tool].run(payload))

        multi_scales = (
            [int(x) for x in args.multi_scales.split(",") if x.strip()]
            if args.multi_scales
            else None
        )
        for policy in policies:
            mv_payload = {
                "image": image,
                "source_path": str(path),
                "artifact_dir": sample_dir / f"mvss_{policy}",
                "stem": f"mvss_{policy}",
                "scale_policy": policy,
                "scale_fuse": args.scale_fuse,
            }
            if policy == "multi" and multi_scales:
                mv_payload["scales"] = multi_scales
            mv = adapters["mvssnet"].run(mv_payload)
            fusion = fuse([mv, *companions], planned=tools)
            per_policy[policy].append(
                {
                    "run_id": f"{args.source}:{args.subset}:{idx:05d}:{policy}",
                    "tag": "on",
                    "path": str(path),
                    "source": row.source,
                    "subset": row.subset,
                    "split": row.split,
                    "label": int(row.label),
                    "scale_policy": policy,
                    "authenticity": float(fusion.authenticity_score),
                    "confidence": float(fusion.authenticity_score_confidence),
                    "coverage": float(fusion.coverage),
                    "n_usable": int(fusion.n_usable),
                    "n_planned": int(fusion.n_planned),
                    "verdict": fusion.verdict,
                    "score": 1.0 - float(fusion.authenticity_score),
                    "mvss_fake": round(float(mv.fake_score), 6),
                    "mvss_metrics": dict(mv.metrics or {}),
                    "condition_factors_combined": float(
                        fusion.condition_factors_combined or 1.0
                    ),
                    "quality_estimate": (fusion.quality_profile or {}).get(
                        "quality_estimate"
                    ),
                }
            )

        if (idx + 1) % 25 == 0:
            print(f"  … {idx + 1}/{len(rows)}")

    summaries = {p: _summarise(per_policy[p]) for p in policies}
    baseline = policies[0]
    deltas: Dict[str, Any] = {}
    for p in policies[1:]:
        b, c = summaries[baseline], summaries[p]
        deltas[p] = {
            "hard_tpr_delta": round(c["hard_tpr"] - b["hard_tpr"], 4)
            if c["hard_tpr"] is not None and b["hard_tpr"] is not None
            else None,
            "hard_false_accuse_delta": round(
                c["hard_false_accuse"] - b["hard_false_accuse"], 4
            )
            if c["hard_false_accuse"] is not None and b["hard_false_accuse"] is not None
            else None,
            "hard_miss_delta": round(c["hard_miss"] - b["hard_miss"], 4)
            if c["hard_miss"] is not None and b["hard_miss"] is not None
            else None,
            "inconclusive_delta": round(
                c["inconclusive_rate"] - b["inconclusive_rate"], 4
            ),
            "meets_target_tpr": bool(
                c["hard_tpr"] is not None and c["hard_tpr"] >= args.target_tpr
            ),
            "meets_fa_cap": bool(
                c["hard_false_accuse"] is not None
                and c["hard_false_accuse"] <= args.max_fa
            ),
        }

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "meta": {
            "subset": args.subset,
            "source": args.source,
            "n": len(rows),
            "ops": tools,
            "policies": policies,
            "target_tpr": args.target_tpr,
            "max_fa": args.max_fa,
            "locked_goal": "q50 hard-TPR ≥60% with FA ≤1%",
            "note": "TruFor fixed at resize_policy=none (M2-1a NO-PASS)",
        },
        "per_policy": summaries,
        "delta_vs_baseline": deltas,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    for p in policies:
        with (out_dir / f"runs_{p}.jsonl").open("w", encoding="utf-8") as fh:
            for row in per_policy[p]:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(json.dumps({"per_policy": summaries, "delta_vs_baseline": deltas}, indent=2))
    for p in policies:
        s = summaries[p]
        print(
            f"[{p}] FA={s['hard_false_accuse']} TPR={s['hard_tpr']} "
            f"miss={s['hard_miss']} inc={s['inconclusive_rate']} "
            f"mvss_fake auth/manip={s['mean_mvss_fake_auth']}/{s['mean_mvss_fake_manip']}"
        )
    for p, d in deltas.items():
        flag = "PASS" if d["meets_target_tpr"] and d["meets_fa_cap"] else "NO-PASS"
        print(
            f"delta {baseline}→{p}: TPR{d['hard_tpr_delta']:+.3f} "
            f"FA{d['hard_false_accuse_delta']:+.3f}  [{flag}]"
        )
    print(f"wrote {out_dir}")


if __name__ == "__main__":
    main()
