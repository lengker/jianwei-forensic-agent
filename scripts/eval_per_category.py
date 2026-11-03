"""Per-category evaluation table for any run dump.

The single "q50 TPR" number hid a 27 pp spread: on CASIA2 the fused pipeline
keeps 48.6 % of *different-source splices* at a 2 % FA budget after JPEG q50, but
only 21.7 % of *same-source copy-move* forgeries, because copy-move evidence is
double-JPEG residue that a re-encode erases while splice keeps colour/noise
statistics from the other source. Reporting one aggregate number therefore
misleads both users and the next maintainer.

Usage::

    python scripts/eval_per_category.py eval/reports/<run>/runs.jsonl
    python scripts/eval_per_category.py runs.jsonl --json-out out.json

The category comes from the CASIA filename prefix (``Tp_D`` splice vs ``Tp_S``
copy-move, ``Au_*`` authentic); other corpora fall back to a single ``all`` row.
Both metrics are printed:

* ``AUC / EER / TPR@FA`` — threshold-free, safe to compare across configs;
* ``hard TPR / hard FA / inconclusive`` — at the verdicts actually recorded in
  the dump, so they are only meaningful for the config that produced it.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

from ab_paired_report import auc, eer, tpr_at_fa  # noqa: E402

CATEGORY_LABELS = {
    "Tp_D": "splice",
    "Tp_S": "copy_move",
}


def load_rows(path: Path) -> List[Dict[str, Any]]:
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    if text.startswith("["):
        return json.loads(text)
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def category_of(row: Dict[str, Any]) -> str:
    name = Path(str(row.get("path") or row.get("image") or "")).name
    match = re.match(r"(Au|Tp)_([A-Za-z]+)", name)
    if not match:
        return "all"
    if match.group(1) == "Au":
        return "authentic"
    return CATEGORY_LABELS.get(f"Tp_{match.group(2)}", f"Tp_{match.group(2)}")


def score_of(row: Dict[str, Any]) -> Optional[float]:
    """Tampering score, higher = more suspicious."""
    for key in ("trufor_fake", "catnet_fake", "fake_score", "score"):
        if key in row and row[key] is not None:
            return float(row[key])
    if "authenticity" in row and row["authenticity"] is not None:
        return 1.0 - float(row["authenticity"])
    return None


def summarise(rows: Sequence[Dict[str, Any]], fa_budgets: Iterable[float]) -> Dict[str, Any]:
    authentic = [r for r in rows if int(r.get("label", -1)) == 0]
    negatives = [(0, score_of(r)) for r in authentic if score_of(r) is not None]
    out: Dict[str, Any] = {"n": len(rows), "n_authentic": len(negative_categories(rows)) or len(authentic)}
    hard_fa = sum(1 for r in authentic if str(r.get("verdict")) == "manipulated")
    out["hard_false_accuse"] = round(hard_fa / len(authentic), 4) if authentic else None

    buckets: Dict[str, List[Dict[str, Any]]] = {}
    for row in rows:
        if int(row.get("label", -1)) != 1:
            continue
        buckets.setdefault(category_of(row), []).append(row)

    out["categories"] = {}
    for name, items in sorted(buckets.items()):
        positives = [(1, score_of(r)) for r in items if score_of(r) is not None]
        pairs = positives + negatives
        hard_hit = sum(1 for r in items if str(r.get("verdict")) == "manipulated")
        hard_inc = sum(1 for r in items if str(r.get("verdict")) == "inconclusive")
        entry: Dict[str, Any] = {
            "n_pos": len(items),
            "hard_tpr": round(hard_hit / len(items), 4),
            "hard_inconclusive": round(hard_inc / len(items), 4),
            "hard_miss": round((len(items) - hard_hit - hard_inc) / len(items), 4),
            "auc": round(auc(pairs), 4) if positives else None,
            "eer": round(eer(pairs), 4) if positives else None,
        }
        for budget in fa_budgets:
            entry[f"tpr_at_fa{int(budget * 100)}"] = (
                round(tpr_at_fa(pairs, budget)[0], 4) if positives else None
            )
        out["categories"][name] = entry
    return out


def negative_categories(rows: Sequence[Dict[str, Any]]) -> List[str]:
    """Kept for compatibility: labels of authentic rows (used for n_authentic)."""
    return [category_of(r) for r in rows if int(r.get("label", -1)) == 0]


def to_markdown(result: Dict[str, Any], fa_budgets: Sequence[float]) -> str:
    budgets = [f"TPR@FA{int(b * 100)}%" for b in fa_budgets]
    header = "| 类别 | n_pos | hard TPR | hard inc | hard miss | AUC | EER | " + " | ".join(budgets) + " |"
    lines = [
        f"n={result['n']}，真实样本 hard-FA={result['hard_false_accuse']}",
        "",
        header,
        "|" + "---|" * (7 + len(budgets)),
    ]
    for name, entry in result["categories"].items():
        cells = [
            name,
            str(entry["n_pos"]),
            f"{entry['hard_tpr']:.1%}",
            f"{entry['hard_inconclusive']:.1%}",
            f"{entry['hard_miss']:.1%}",
            f"{entry['auc']:.3f}" if entry["auc"] is not None else "—",
            f"{entry['eer']:.3f}" if entry["eer"] is not None else "—",
        ]
        for budget in fa_budgets:
            key = f"tpr_at_fa{int(budget * 100)}"
            value = entry.get(key)
            cells.append(f"{value:.1%}" if value is not None else "—")
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, help="runs.jsonl produced by an eval run")
    parser.add_argument("--fa-budget", type=float, action="append", default=None)
    parser.add_argument("--json-out", type=Path, default=None)
    parser.add_argument("--label", default="", help="free-form label for the table header")
    args = parser.parse_args(argv)

    budgets = args.fa_budget or [0.02, 0.05]
    rows = load_rows(args.runs)
    if not rows:
        raise SystemExit(f"no rows in {args.runs}")
    result = summarise(rows, budgets)
    if args.label:
        print(f"## {args.label}\n")
    print(to_markdown(result, budgets))
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps({**result, "fa_budgets": budgets}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())