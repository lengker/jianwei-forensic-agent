"""CAT-Net gate on its specialty cohort: Tp_S (copy-move) @ jpeg_q50 + Au.

Mixed-set veto (AUC 0.646) closed CAT-Net as a general voter. This script
re-asks the right question: on copy-move under re-encode, does CAT-Net clear

    AUC ≥ 0.80  and  TPR@FA2% ≥ 0.40

on Tp_S + all authentic? If yes, it can return as a *conditional* operator
gated on ``evaluated_on: casia2#jpeg_q50#Tp_S`` — not a reopen of preprocess.

Writes score dumps + ``ab_paired_report`` vs fused authenticity on the same ids.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from eval.harness import ManifestRow, load_manifest, run_operator  # noqa: E402
import ab_paired_report as ab  # noqa: E402


def casia_category(path: str) -> str:
    name = Path(str(path)).name
    if name.startswith("Au_") or name.startswith("Au."):
        return "Au"
    m = re.match(r"(Tp_[DS])_", name)
    if m:
        return m.group(1)
    return "other"


def _stem_key(path: str) -> str:
    """Match fused runs ↔ operator dumps across absolute/relative paths."""
    name = Path(path).name
    # Strip conditioning suffixes so clean/jpeg stems still align if needed.
    for suffix in ("_jpeg_q50", "_jpeg_q60", "_jpeg_q70", "_jpeg_q80"):
        if name.endswith(suffix + Path(name).suffix):
            name = name[: -len(suffix + Path(name).suffix)] + Path(name).suffix
            break
    return Path(name).stem


def select_rows(
    rows: Sequence[ManifestRow],
    *,
    categories: Sequence[str],
) -> List[ManifestRow]:
    wanted = set(categories)
    return [r for r in rows if casia_category(r.path) in wanted]


def dump_jsonl(path: Path, records: Sequence[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def fused_scores_for_ids(
    runs_path: Path,
    *,
    ids: Sequence[str],
) -> List[Dict[str, Any]]:
    wanted = set(ids)
    out: List[Dict[str, Any]] = []
    for line in runs_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("tag") not in (None, "on"):
            continue
        key = _stem_key(str(row.get("path") or ""))
        if key not in wanted:
            continue
        out.append(
            {
                "id": key,
                "path": row.get("path"),
                "label": int(row["label"]),
                "score": float(row["score"]),
                "authenticity": float(row["authenticity"]),
                "source": "fused",
            }
        )
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--subset", default="jpeg_q50")
    ap.add_argument("--source", default="casia2")
    ap.add_argument("--split", default="test")
    ap.add_argument(
        "--categories",
        default="Au,Tp_S",
        help="comma list; default Au + Tp_S (copy-move specialty)",
    )
    ap.add_argument(
        "--fused-runs",
        type=Path,
        default=ROOT / "eval" / "reports" / "casia2-cond-e2e-jpeg_q50-full" / "runs.jsonl",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=ROOT / "eval" / "reports" / "casia2-catnet-tps-q50",
    )
    ap.add_argument("--fa-budget", type=float, default=0.02)
    ap.add_argument("--auc-min", type=float, default=0.80)
    ap.add_argument("--tpr-min", type=float, default=0.40)
    ap.add_argument("--limit", type=int, default=None, help="debug cap")
    args = ap.parse_args()

    cats = [c.strip() for c in args.categories.split(",") if c.strip()]
    rows = load_manifest(ROOT / "eval" / "manifests" / "images_tamper.jsonl", split=args.split)
    rows = [
        r
        for r in rows
        if r.subset == args.subset and r.source == args.source
    ]
    rows = select_rows(rows, categories=cats)
    if args.limit:
        rows = rows[: args.limit]
    if not rows:
        raise SystemExit("no rows selected")

    print(
        f"cohort n={len(rows)} cats={dict(Counter(casia_category(r.path) for r in rows))} "
        f"subset={args.subset}"
    )

    artifact_dir = ROOT / ".cache" / "eval" / "catnet-tps-q50"
    records = run_operator("catnet", rows, artifact_dir=artifact_dir, limit=None)
    for r in records:
        r["id"] = _stem_key(str(r["path"]))
        r["category"] = casia_category(str(r["path"]))

    args.out.mkdir(parents=True, exist_ok=True)
    catnet_path = args.out / "catnet_scores.jsonl"
    dump_jsonl(catnet_path, records)
    print(f"wrote {catnet_path}")

    ok = [r for r in records if r.get("status") in ("ok", "") and r.get("score") == r.get("score")]
    pairs = [(int(r["label"]), float(r["score"])) for r in ok]
    tpr, fpr_used = ab.tpr_at_fa(pairs, args.fa_budget)
    solo = {
        "n": len(ok),
        "n_pos": sum(1 for l, _ in pairs if l == 1),
        "n_neg": sum(1 for l, _ in pairs if l == 0),
        "auc": round(ab.auc(pairs), 4),
        "eer": round(ab.eer(pairs), 4),
        "tpr_at_fa": round(tpr, 4),
        "fpr_used": round(fpr_used, 4),
        "fa_budget": args.fa_budget,
        "categories": cats,
        "subset": args.subset,
    }
    solo_pass = solo["auc"] >= args.auc_min and solo["tpr_at_fa"] >= args.tpr_min
    solo["gate"] = (
        f"PASS — AUC {solo['auc']:.3f}≥{args.auc_min} and "
        f"TPR@FA{args.fa_budget:.0%} {solo['tpr_at_fa']:.1%}≥{args.tpr_min:.0%}"
        if solo_pass
        else (
            f"FAIL — AUC {solo['auc']:.3f} (need ≥{args.auc_min}) / "
            f"TPR@FA{args.fa_budget:.0%} {solo['tpr_at_fa']:.1%} (need ≥{args.tpr_min:.0%})"
        )
    )
    (args.out / "solo_gate.json").write_text(
        json.dumps(solo, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(solo, indent=2, ensure_ascii=False))

    # Paired vs fused score on the same stems (context only; solo gate is binding).
    fused = fused_scores_for_ids(args.fused_runs, ids=[r["id"] for r in ok])
    fused_path = args.out / "fused_scores.jsonl"
    dump_jsonl(fused_path, fused)
    print(f"wrote {fused_path} n={len(fused)}")

    if len(fused) >= 10:
        ab_result = ab.analyse(
            ab.load_scores(fused_path, "score", ("id", "path")),
            ab.load_scores(catnet_path, "score", ("id", "path")),
            fa_budget=args.fa_budget,
        )
        # Custom gate text: absolute CAT-Net thresholds, not ΔTPR vs fused.
        md = ab.to_markdown(ab_result, threshold_tpr=args.tpr_min)
        md += f"\n\n**CAT-Net solo gate（绑定）：{solo['gate']}**\n"
        (args.out / "ab_report.md").write_text(md, encoding="utf-8")
        (args.out / "ab_report.json").write_text(
            json.dumps(
                {**ab_result, "solo": solo, "solo_gate": solo["gate"]},
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        print(md)

    print(f"SOLO_GATE {solo['gate']}")
    return 0 if solo_pass else 2


if __name__ == "__main__":
    raise SystemExit(main())
