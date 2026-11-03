"""M2-1: TruFor resize-policy A/B on the same samples (one model load).

For every image, run TruFor twice (``none`` vs ``short_side_512``), keep
MVSS + compression fixed, fuse twice, and report the product four-pack:

  hard_TPR / hard_false_accuse / manip→genuine / inconclusive

Locked target (handoff §8): jpeg_q50 hard-TPR 31% → ≥60%, FA ≤ 1%.

Usage::

    # smoke
    python scripts/eval_trufor_resize_ab.py --subset jpeg_q50 --limit 100

    # full acceptance-sized run
    python scripts/eval_trufor_resize_ab.py --subset jpeg_q50 \\
        --out eval/reports/trufor-resize-ab-q50
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.harness import _load_image_rgb, load_manifest  # noqa: E402
from eval.verdict_metrics import hard_verdict_table  # noqa: E402
from services.core.registry import get_adapter  # noqa: E402
from services.orchestrator.evidence_fusion import fuse  # noqa: E402

POLICIES_DEFAULT = ("none", "short_side_512")


def _pack_fusion(
    fusion: Any,
    *,
    run_id: str,
    path: Path,
    source: str,
    subset: str,
    split: str,
    label: int,
    policy: str,
    trufor_fake: float,
    trufor_metrics: Dict[str, Any],
) -> Dict[str, Any]:
    return {
        "run_id": run_id,
        "tag": "on",
        "path": str(path),
        "source": source,
        "subset": subset,
        "split": split,
        "label": int(label),
        "resize_policy": policy,
        "authenticity": float(fusion.authenticity_score),
        "confidence": float(fusion.authenticity_score_confidence),
        "coverage": float(fusion.coverage),
        "n_usable": int(fusion.n_usable),
        "n_planned": int(fusion.n_planned),
        "verdict": fusion.verdict,
        "score": 1.0 - float(fusion.authenticity_score),
        "trufor_fake": round(float(trufor_fake), 6),
        "trufor_metrics": dict(trufor_metrics or {}),
        "condition_factors_combined": float(fusion.condition_factors_combined or 1.0),
        "quality_estimate": (fusion.quality_profile or {}).get("quality_estimate"),
        "quality_source": (fusion.quality_profile or {}).get("quality_source"),
        "sensitivity": getattr(fusion, "sensitivity", None),
    }


def _summarise(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    table = hard_verdict_table(rows)
    # TruFor-only score metrics (higher fake = more tampered).
    labels = [int(r["label"]) for r in rows]
    fakes = [float(r["trufor_fake"]) for r in rows]
    try:
        from eval.metrics import summarize_binary

        # summarize_binary expects "positive = manipulated" scores.
        trufor_bin = summarize_binary(labels, fakes)
    except Exception:
        trufor_bin = None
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
        "trufor_score_metrics": trufor_bin,
        "mean_trufor_fake_auth": round(
            float(
                sum(r["trufor_fake"] for r in rows if int(r["label"]) == 0)
                / max(sum(1 for r in rows if int(r["label"]) == 0), 1)
            ),
            4,
        ),
        "mean_trufor_fake_manip": round(
            float(
                sum(r["trufor_fake"] for r in rows if int(r["label"]) == 1)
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
    ap.add_argument(
        "--policies",
        default=",".join(POLICIES_DEFAULT),
        help="comma list; first is baseline",
    )
    ap.add_argument(
        "--ops",
        default="trufor,mvssnet,compression",
        help="fusion operators; only trufor is re-run per policy",
    )
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument(
        "--target-tpr",
        type=float,
        default=0.60,
        help="M2 locked target for q50 hard-TPR",
    )
    ap.add_argument("--max-fa", type=float, default=0.01)
    args = ap.parse_args()

    policies = [p.strip() for p in args.policies.split(",") if p.strip()]
    if len(policies) < 2:
        raise SystemExit("need at least two --policies for an A/B")

    tools = [t for t in args.ops.split(",") if t]
    if "trufor" not in tools:
        raise SystemExit("--ops must include trufor")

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
        ROOT / "eval" / "reports" / f"trufor-resize-ab-{args.source}-{args.subset}"
    )
    artifact_dir = ROOT / ".cache" / "eval" / f"trufor-resize-ab-{args.subset}"
    artifact_dir.mkdir(parents=True, exist_ok=True)

    adapters = {t: get_adapter(t) for t in tools}
    missing = [t for t, a in adapters.items() if a is None]
    if missing:
        raise SystemExit(f"adapters missing: {missing}")

    print(
        f"== TruFor resize A/B n={len(rows)} policies={policies} "
        f"ops={tools} subset={args.subset}"
    )

    # Load TruFor once (native weights).
    trufor = adapters["trufor"]
    trufor.load_model()

    per_policy: Dict[str, List[Dict[str, Any]]] = {p: [] for p in policies}

    for idx, row in enumerate(rows):
        path = row.resolve(ROOT)
        image = _load_image_rgb(path)
        sample_dir = artifact_dir / f"{idx:05d}"
        sample_dir.mkdir(parents=True, exist_ok=True)

        # Fixed companions (run once).
        companions = []
        for tool in tools:
            if tool == "trufor":
                continue
            companions.append(
                adapters[tool].run(
                    {
                        "image": image,
                        "source_path": str(path),
                        "artifact_dir": sample_dir / tool,
                        "stem": tool,
                    }
                )
            )

        for policy in policies:
            tf = trufor.run(
                {
                    "image": image,
                    "source_path": str(path),
                    "artifact_dir": sample_dir / f"trufor_{policy}",
                    "stem": f"trufor_{policy}",
                    "resize_policy": policy,
                }
            )
            fusion = fuse([tf, *companions], planned=tools)
            per_policy[policy].append(
                _pack_fusion(
                    fusion,
                    run_id=f"{args.source}:{args.subset}:{idx:05d}:{policy}",
                    path=path,
                    source=row.source,
                    subset=row.subset,
                    split=row.split,
                    label=int(row.label),
                    policy=policy,
                    trufor_fake=float(tf.fake_score),
                    trufor_metrics=dict(tf.metrics or {}),
                )
            )

        if (idx + 1) % 25 == 0:
            print(f"  … {idx + 1}/{len(rows)}")

    summaries = {p: _summarise(per_policy[p]) for p in policies}
    baseline = policies[0]
    deltas: Dict[str, Any] = {}
    for p in policies[1:]:
        b, c = summaries[baseline], summaries[p]
        deltas[p] = {
            "hard_tpr_delta": None
            if b["hard_tpr"] is None or c["hard_tpr"] is None
            else round(c["hard_tpr"] - b["hard_tpr"], 4),
            "hard_false_accuse_delta": None
            if b["hard_false_accuse"] is None or c["hard_false_accuse"] is None
            else round(c["hard_false_accuse"] - b["hard_false_accuse"], 4),
            "hard_miss_delta": None
            if b["hard_miss"] is None or c["hard_miss"] is None
            else round(c["hard_miss"] - b["hard_miss"], 4),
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
            "split": args.split,
            "n": len(rows),
            "ops": tools,
            "policies": policies,
            "target_tpr": args.target_tpr,
            "max_fa": args.max_fa,
            "locked_goal": "q50 hard-TPR ≥60% with FA ≤1%",
        },
        "per_policy": summaries,
        "delta_vs_baseline": deltas,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    for p in policies:
        runs_path = out_dir / f"runs_{p}.jsonl"
        with runs_path.open("w", encoding="utf-8") as fh:
            for row in per_policy[p]:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(json.dumps({"per_policy": summaries, "delta_vs_baseline": deltas}, indent=2))
    for p in policies:
        s = summaries[p]
        print(
            f"[{p}] FA={s['hard_false_accuse']} TPR={s['hard_tpr']} "
            f"miss={s['hard_miss']} inc={s['inconclusive_rate']} "
            f"trufor_fake auth/manip={s['mean_trufor_fake_auth']}/{s['mean_trufor_fake_manip']}"
        )
    for p, d in deltas.items():
        flag = "PASS" if d["meets_target_tpr"] and d["meets_fa_cap"] else "NO-PASS"
        print(
            f"delta {baseline}→{p}: TPR{d['hard_tpr_delta']:+.3f} "
            f"FA{d['hard_false_accuse_delta']:+.3f} miss{d['hard_miss_delta']:+.3f} "
            f"inc{d['inconclusive_delta']:+.3f}  [{flag}] "
            f"(target TPR≥{args.target_tpr}, FA≤{args.max_fa})"
        )
    print(f"wrote {out_dir}")


if __name__ == "__main__":
    main()
