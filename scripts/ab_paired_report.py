"""Paired A/B analysis for operator or preprocessing variants.

Why this exists
---------------
Every variant decision in this project has been made on *point estimates* of two
independent runs. At n≈200 that is not enough: a 45 % TPR has a 95 % interval of
roughly ±7 pp, so "38 % → 45 %" can be pure noise. This script takes two per-image
score dumps of the **same images** and answers the actual question:

    at the false-accusation budget we can afford, did TPR really move?

Input format (JSONL or CSV), one record per image per arm::

    {"id": "Tp_0001.jpg", "label": 1, "score": 0.83}
    {"id": "Au_0001.jpg", "label": 0, "score": 0.21}

``label`` 1 = manipulated, 0 = authentic. ``score`` is the tampering score
(higher = more suspicious). ``--baseline`` and ``--variant`` must cover the same
ids; missing ids are dropped and reported.

Output: a markdown table plus JSON, with
* TPR at a fixed FA budget (default 2 %) for both arms — the operating point that
  actually matters for a forensic tool,
* AUC / EER as secondary context,
* bootstrap CI of ΔTPR at the same budget (paired resampling),
* McNemar exact test on the hard decisions at a chosen threshold.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple


def load_scores(
    path: Path,
    field: str = "score",
    id_fields: Sequence[str] = ("id", "image", "path", "name", "run_id"),
    invert: bool = False,
) -> Dict[str, Tuple[int, float]]:
    """Return {id: (label, score)} from a .jsonl/.json/.csv dump.

    ``field`` selects the score column (e.g. ``trufor_fake`` or ``authenticity``);
    ``invert`` is for "higher = more authentic" fields such as ``authenticity``.
    ``run_id`` includes the arm name, so it is only used when nothing else is
    present — callers comparing arms should key on the image ``path``.
    """
    records: Dict[str, Tuple[int, float]] = {}
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return records
    if path.suffix.lower() == ".csv" or not text.startswith(("{", "[")):
        reader = csv.DictReader(text.splitlines())
        for row in reader:
            key = next((row[f] for f in id_fields if row.get(f)), None)
            if key is None:
                continue
            value = float(row[field])
            records[str(key)] = (int(float(row["label"])), 1.0 - value if invert else value)
        return records

    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        # JSONL: one object per line.
        rows = []
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
        payload = rows
    rows = payload if isinstance(payload, list) else payload.get("rows", [])
    for row in rows:
        key = next((row[f] for f in id_fields if row.get(f)), None)
        if key is None:
            continue
        value = float(row[field])
        records[str(key)] = (int(float(row["label"])), 1.0 - value if invert else value)
    return records


def _roc(pairs: Sequence[Tuple[int, float]]) -> Tuple[List[float], List[float]]:
    """Return (fpr, tpr) for every distinct threshold, descending score order."""
    labelled = sorted(pairs, key=lambda item: -item[1])
    n_pos = sum(1 for label, _ in labelled if label == 1)
    n_neg = len(labelled) - n_pos
    if n_pos == 0 or n_neg == 0:
        return [0.0], [0.0]
    tps = fps = 0
    fpr, tpr = [0.0], [0.0]
    index = 0
    while index < len(labelled):
        score = labelled[index][1]
        while index < len(labelled) and labelled[index][1] == score:
            if labelled[index][0] == 1:
                tps += 1
            else:
                fps += 1
            index += 1
        fpr.append(fps / n_neg)
        tpr.append(tps / n_pos)
    return fpr, tpr


def auc(pairs: Sequence[Tuple[int, float]]) -> float:
    """Rank-based AUC (ties counted 0.5)."""
    positives = [s for label, s in pairs if label == 1]
    negatives = [s for label, s in pairs if label == 0]
    if not positives or not negatives:
        return 0.0
    ordered = sorted(((s, 1) for s in positives), key=lambda x: x[0])
    ordered += sorted(((s, 0) for s in negatives), key=lambda x: x[0])
    ordered.sort(key=lambda x: x[0])
    rank_sum = 0.0
    index = 0
    while index < len(ordered):
        score = ordered[index][0]
        end = index
        while end < len(ordered) and ordered[end][0] == score:
            end += 1
        average_rank = (index + end - 1) / 2.0 + 1.0
        for position in range(index, end):
            if ordered[position][1] == 1:
                rank_sum += average_rank
        index = end
    return (rank_sum - len(positives) * (len(positives) + 1) / 2.0) / (
        len(positives) * len(negatives)
    )


def eer(pairs: Sequence[Tuple[int, float]]) -> float:
    fpr, tpr = _roc(pairs)
    best = 1.0
    for f, t in zip(fpr, tpr):
        best = min(best, max(f, 1.0 - t))
    return best


def tpr_at_fa(pairs: Sequence[Tuple[int, float]], budget: float) -> Tuple[float, float]:
    """Highest TPR with FPR <= budget; also returns the threshold that achieves it."""
    fpr, tpr = _roc(pairs)
    best_tpr, best_fpr = 0.0, 0.0
    for f, t in zip(fpr, tpr):
        if f <= budget + 1e-12 and t >= best_tpr:
            best_tpr, best_fpr = t, f
    return best_tpr, best_fpr


def mcnemar_exact(a_correct: Sequence[int], b_correct: Sequence[int]) -> float:
    """Two-sided exact McNemar p-value on paired correctness vectors."""
    b = sum(1 for a, bb in zip(a_correct, b_correct) if a == 1 and bb == 0)
    c = sum(1 for a, bb in zip(a_correct, b_correct) if a == 0 and bb == 1)
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(0, min(b, c) + 1)) / (2.0**n)
    return min(1.0, 2.0 * tail)


def _correct(pairs: Sequence[Tuple[int, float]], threshold: float) -> List[int]:
    return [1 if (score >= threshold) == (label == 1) else 0 for label, score in pairs]


def bootstrap_delta_tpr(
    baseline: Sequence[Tuple[int, float]],
    variant: Sequence[Tuple[int, float]],
    budget: float,
    rounds: int = 2000,
    seed: int = 7,
) -> Tuple[float, float, float]:
    """Paired bootstrap of ΔTPR at a fixed FA budget. Returns (delta, lo, hi)."""
    random.seed(seed)
    n = len(baseline)
    deltas: List[float] = []
    for _ in range(rounds):
        idx = [random.randrange(n) for _ in range(n)]
        base_sample = [baseline[i] for i in idx]
        var_sample = [variant[i] for i in idx]
        base_tpr, _ = tpr_at_fa(base_sample, budget)
        var_tpr, _ = tpr_at_fa(var_sample, budget)
        deltas.append(var_tpr - base_tpr)
    deltas.sort()
    point = tpr_at_fa(variant, budget)[0] - tpr_at_fa(baseline, budget)[0]
    lo = deltas[int(0.025 * len(deltas))]
    hi = deltas[int(0.975 * len(deltas)) - 1]
    return point, lo, hi


def analyse(
    baseline: Dict[str, Tuple[int, float]],
    variant: Dict[str, Tuple[int, float]],
    *,
    fa_budget: float = 0.02,
    hard_threshold: float = 0.5,
    rounds: int = 2000,
) -> Dict[str, object]:
    shared = sorted(set(baseline) & set(variant))
    if not shared:
        raise SystemExit("no shared ids between the two dumps")
    base_pairs = [baseline[k] for k in shared]
    var_pairs = [variant[k] for k in shared]
    n_pos = sum(1 for label, _ in base_pairs if label == 1)
    n_neg = len(shared) - n_pos

    base_tpr, base_fpr_at = tpr_at_fa(base_pairs, fa_budget)
    var_tpr, var_fpr_at = tpr_at_fa(var_pairs, fa_budget)
    delta, lo, hi = bootstrap_delta_tpr(base_pairs, var_pairs, fa_budget, rounds=rounds)

    base_correct = _correct(base_pairs, hard_threshold)
    var_correct = _correct(var_pairs, hard_threshold)
    p_value = mcnemar_exact(base_correct, var_correct)

    return {
        "n": len(shared),
        "n_manipulated": n_pos,
        "n_authentic": n_neg,
        "fa_budget": fa_budget,
        "baseline": {
            "tpr_at_budget": round(base_tpr, 4),
            "fpr_used": round(base_fpr_at, 4),
            "auc": round(auc(base_pairs), 4),
            "eer": round(eer(base_pairs), 4),
            "accuracy_at_hard_threshold": round(sum(base_correct) / len(shared), 4),
        },
        "variant": {
            "tpr_at_budget": round(var_tpr, 4),
            "fpr_used": round(var_fpr_at, 4),
            "auc": round(auc(var_pairs), 4),
            "eer": round(eer(var_pairs), 4),
            "accuracy_at_hard_threshold": round(sum(var_correct) / len(shared), 4),
        },
        "delta_tpr": {
            "point": round(delta, 4),
            "ci95": [round(lo, 4), round(hi, 4)],
            "significant": bool(lo > 0.0),
        },
        "mcnemar": {"threshold": hard_threshold, "p_value": round(p_value, 6)},
        "ids_dropped": len(set(baseline) ^ set(variant)),
    }


def verdict_for_gate(result: Dict[str, object], threshold_tpr: float = 0.45) -> str:
    """Mechanical gate call so the decision is not re-litigated by hand."""
    variant = result["variant"]  # type: ignore[index]
    delta = result["delta_tpr"]  # type: ignore[index]
    if variant["tpr_at_budget"] >= threshold_tpr and delta["ci95"][0] > 0:
        return "PASS — 提审（TPR 达标且配对 CI 排除噪声）"
    if variant["tpr_at_budget"] >= threshold_tpr:
        return "HOLD — 点估计达标但 CI 含 0，需扩样（建议 n≥500）"
    if delta["significant"]:
        return "IMPROVED-BUT-SHORT — 有真实提升但未达门槛，可累积"
    return "FAIL — 无显著提升，按停止规则关闭该方向"


def to_markdown(result: Dict[str, object], threshold_tpr: float = 0.45) -> str:
    base, var = result["baseline"], result["variant"]  # type: ignore[index]
    delta = result["delta_tpr"]  # type: ignore[index]
    lines = [
        f"## A/B（n={result['n']}，篡改 {result['n_manipulated']} / 真实 {result['n_authentic']}）",
        "",
        f"FA 预算 {result['fa_budget']:.1%}",
        "",
        "| 指标 | baseline | variant | Δ |",
        "|---|---|---|---|",
        f"| TPR@FA{result['fa_budget']:.0%} | {base['tpr_at_budget']:.1%} | {var['tpr_at_budget']:.1%} | "
        f"{(var['tpr_at_budget'] - base['tpr_at_budget']):+.1%} |",
        f"| AUC | {base['auc']:.4f} | {var['auc']:.4f} | {(var['auc'] - base['auc']):+.4f} |",
        f"| EER | {base['eer']:.4f} | {var['eer']:.4f} | {(var['eer'] - base['eer']):+.4f} |",
        "",
        f"配对 bootstrap ΔTPR 95% CI：**[{delta['ci95'][0]:+.1%}, {delta['ci95'][1]:+.1%}]**，"
        f"McNemar p={result['mcnemar']['p_value']}",
        "",
        f"**判定：{verdict_for_gate(result, threshold_tpr)}**",
    ]
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--variant", required=True, type=Path)
    parser.add_argument("--fa-budget", type=float, default=0.02)
    parser.add_argument("--hard-threshold", type=float, default=0.5)
    parser.add_argument("--gate-tpr", type=float, default=0.45)
    parser.add_argument("--rounds", type=int, default=2000)
    parser.add_argument(
        "--field",
        default="score",
        help="score column, e.g. score / trufor_fake / authenticity",
    )
    parser.add_argument(
        "--id-field",
        default=None,
        help="comma separated id columns to try in order (default: image path)",
    )
    parser.add_argument(
        "--invert",
        action="store_true",
        help="score is 'higher = more authentic' (use for authenticity)",
    )
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args(argv)

    id_fields = (
        tuple(part.strip() for part in args.id_field.split(","))
        if args.id_field
        else ("id", "image", "path", "name")
    )
    result = analyse(
        load_scores(args.baseline, args.field, id_fields, args.invert),
        load_scores(args.variant, args.field, id_fields, args.invert),
        fa_budget=args.fa_budget,
        hard_threshold=args.hard_threshold,
        rounds=args.rounds,
    )
    print(to_markdown(result, args.gate_tpr))
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps({**result, "gate": verdict_for_gate(result, args.gate_tpr)},
                       ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())