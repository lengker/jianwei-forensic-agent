"""Offline verdict metrics shared by acceptance / operating-point scripts.

Hard product numbers (FA / TPR / miss / inconclusive) are computed from rows
that already carry a ``verdict``. Rescoring MUST go through
``services.orchestrator.evidence_fusion.decide_verdict`` (band + sensitivity) —
do not re-open a parallel ``apply_decision`` + hand-rolled sensitivity path.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from services.orchestrator.evidence_fusion import (  # noqa: E402
    band_decision,
    decide_verdict,
    suppress_genuine_by_sensitivity,
)


def load_runs(paths: Sequence[Any]) -> List[Dict[str, Any]]:
    """Load canonical e2e run rows from runs.jsonl and/or metrics.json."""
    rows: List[Dict[str, Any]] = []
    for raw in paths:
        path = Path(raw)
        if not path.exists():
            continue
        text = path.read_text(encoding="utf-8")
        if path.suffix == ".jsonl":
            for line in text.splitlines():
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
            continue
        payload = json.loads(text)
        for key in ("runs", "conditioning_on_rows", "on_rows"):
            candidate = payload.get(key) if isinstance(payload, dict) else None
            if isinstance(candidate, list):
                rows.extend(candidate)
                break
        else:
            sibling = path.with_name("runs.jsonl")
            if sibling.exists() and sibling != path:
                rows.extend(load_runs([sibling]))
    return rows


def filter_runs(
    rows: Sequence[Dict[str, Any]],
    *,
    source: str = "",
    subset: str = "",
    tag: str = "on",
) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for r in rows:
        if source and r.get("source") != source:
            continue
        if subset and r.get("subset") != subset:
            continue
        if tag and r.get("tag") not in (None, tag):
            continue
        out.append(r)
    return out


def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> Tuple[float, float]:
    """Two-sided Clopper-Pearson interval for a binomial proportion k/n."""
    if n <= 0:
        return (0.0, 1.0)
    try:
        from scipy.stats import beta
    except Exception:
        p = k / n
        z = 1.96
        denom = 1.0 + z * z / n
        centre = (p + z * z / (2 * n)) / denom
        half = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / denom
        return (max(0.0, centre - half), min(1.0, centre + half))
    lo = 0.0 if k == 0 else float(beta.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return (lo, hi)


def apply_decision(
    authenticity: float,
    confidence: float,
    coverage: float,
    n_usable: int,
    *,
    band: Tuple[float, float],
    conf_floor: float,
    min_coverage: float = 0.5,
    min_usable: int = 2,
    sensitivity: Optional[Dict[str, Any]] = None,
) -> str:
    """Rescore one row via the unique ``decide_verdict`` entry.

    Pass ``sensitivity`` (from ``estimate_sensitivity``) for deploy-comparable
    tables. Omit it only for intentional band-only sweeps.
    Default ``min_usable=2`` matches the image-channel decisive floor.
    """
    verdict, _ = decide_verdict(
        authenticity,
        coverage,
        confidence,
        n_usable,
        band=band,
        conf_floor=conf_floor,
        min_coverage=min_coverage,
        min_usable=min_usable,
        sensitivity=sensitivity,
    )
    return verdict


def hard_verdict_table(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute the four product numbers (+ CI) from labelled verdict rows.

    Expects each row: ``label`` (0 authentic / 1 manipulated) and ``verdict``.
    """
    neg = [r for r in rows if int(r["label"]) == 0]
    pos = [r for r in rows if int(r["label"]) == 1]
    n_neg, n_pos = len(neg), len(pos)

    def count(bucket, verdict):
        return sum(1 for r in bucket if r.get("verdict") == verdict)

    auth_genuine = count(neg, "genuine")
    auth_manip = count(neg, "manipulated")
    auth_inc = count(neg, "inconclusive")
    forg_manip = count(pos, "manipulated")
    forg_genuine = count(pos, "genuine")
    forg_inc = count(pos, "inconclusive")

    hard_false_accuse = auth_manip / n_neg if n_neg else None
    hard_tnr = auth_genuine / n_neg if n_neg else None
    hard_tpr = forg_manip / n_pos if n_pos else None
    hard_miss = forg_genuine / n_pos if n_pos else None
    inconclusive_rate = (auth_inc + forg_inc) / (n_neg + n_pos) if (n_neg + n_pos) else None

    fa_ci = clopper_pearson(auth_manip, n_neg) if n_neg else (None, None)

    return {
        "n": n_neg + n_pos,
        "n_authentic": n_neg,
        "n_manipulated": n_pos,
        "hard_false_accuse": hard_false_accuse,
        "hard_false_accuse_ci95": list(fa_ci) if fa_ci[0] is not None else None,
        "hard_tnr": hard_tnr,
        "hard_tpr": hard_tpr,
        "hard_miss": hard_miss,
        "inconclusive_rate": inconclusive_rate,
        "counts": {
            "auth_genuine": auth_genuine,
            "auth_manipulated": auth_manip,
            "auth_inconclusive": auth_inc,
            "forg_manipulated": forg_manip,
            "forg_genuine": forg_genuine,
            "forg_inconclusive": forg_inc,
        },
    }


__all__ = [
    "apply_decision",
    "band_decision",
    "clopper_pearson",
    "decide_verdict",
    "filter_runs",
    "hard_verdict_table",
    "load_runs",
    "suppress_genuine_by_sensitivity",
]
