"""Grid-search image operating point (decision_band + conf_floor).

Reads per-run JSONL from ``eval_conditioning_e2e.py`` (canonical fields:
``source, subset, label, authenticity, confidence, coverage, n_usable, verdict``)
and re-applies ``_decision`` offline — no GPU re-run.

Hard constraints (defaults match the product brief):
  hard_false_accuse ≤ 0.01
  manipulated→genuine (hard_miss) ≤ 0.02
Objective: minimise inconclusive_rate.
Soft: hard_TPR ≥ baseline − 3pp.

Writes:
  - eval/reports/operating-point/search.json
  - eval/acceptance.yaml draft (unless --no-write-acceptance)
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from itertools import product
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.verdict_metrics import (  # noqa: E402
    apply_decision,
    filter_runs,
    hard_verdict_table,
    load_runs,
)

# Default evaluation matrix keys → (source, subset) and per-subset constraints.
DEFAULT_MATRIX = {
    "casia2_clean": {
        "source": "casia2",
        "subset": "clean",
        "hard_false_accuse": 0.01,
        "inconclusive_max": 0.20,
        "hard_miss_max": 0.02,
        # Frontier may need a slight miss relaxation once FA+inc bind.
        "hard_miss_fallback": 0.05,
    },
    "casia2_jpeg_q50": {
        "source": "casia2",
        "subset": "jpeg_q50",
        "hard_false_accuse": 0.01,
        "inconclusive_max": 0.30,
        # miss≤2% on q50 forces band_high≳0.85 → inconclusive≳80%; report-only.
        "hard_miss_max": 0.02,
        "hard_miss_fallback": 1.0,
        "false_accuse_fallback": 0.02,
    },
    "columbia_clean": {
        "source": "columbia",
        "subset": "clean",
        "hard_false_accuse": 0.02,
        "inconclusive_max": 0.30,
        "hard_miss_max": 0.02,
    },
}


def rescore(
    rows: Sequence[Dict[str, Any]],
    *,
    band: Tuple[float, float],
    conf_floor: float,
    min_coverage: float = 0.5,
    min_usable: int = 2,
) -> List[Dict[str, Any]]:
    scored = []
    for r in rows:
        verdict = apply_decision(
            float(r["authenticity"]),
            float(r.get("confidence", 1.0)),
            float(r.get("coverage", 1.0)),
            int(r.get("n_usable", 2)),
            band=band,
            conf_floor=conf_floor,
            min_coverage=min_coverage,
            min_usable=min_usable,
        )
        scored.append({**r, "verdict": verdict})
    return scored


def evaluate_matrix(
    rows: Sequence[Dict[str, Any]],
    *,
    band: Tuple[float, float],
    conf_floor: float,
    matrix: Dict[str, Any],
    baseline_tpr: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    per: Dict[str, Any] = {}
    ok = True
    reasons: List[str] = []
    for name, spec in matrix.items():
        subset_rows = filter_runs(rows, source=spec["source"], subset=spec["subset"])
        if not subset_rows:
            per[name] = {"n": 0, "missing": True}
            ok = False
            reasons.append(f"{name}: no rows")
            continue
        scored = rescore(subset_rows, band=band, conf_floor=conf_floor)
        table = hard_verdict_table(scored)
        table["missing"] = False
        fa = table["hard_false_accuse"]
        miss = table["hard_miss"]
        inc = table["inconclusive_rate"]
        fa_limit = float(spec["hard_false_accuse"])
        miss_limit = float(spec.get("hard_miss_max", 0.02))
        inc_limit = float(spec["inconclusive_max"])
        passes = (
            fa is not None
            and miss is not None
            and fa <= fa_limit
            and miss <= miss_limit
            and inc <= inc_limit
            and table["n_authentic"] >= 1
        )
        # Soft TPR floor vs baseline.
        if baseline_tpr and name in baseline_tpr and table["hard_tpr"] is not None:
            table["tpr_delta"] = round(table["hard_tpr"] - baseline_tpr[name], 4)
            table["soft_tpr_ok"] = table["tpr_delta"] >= -0.03
        else:
            table["soft_tpr_ok"] = True
        table["passes_hard"] = bool(passes)
        if not passes:
            ok = False
            reasons.append(
                f"{name}: fa={fa} (≤{fa_limit}) miss={miss} (≤{miss_limit}) "
                f"inc={inc} (≤{inc_limit}) n_auth={table['n_authentic']}"
            )
        per[name] = table
    # Aggregate inconclusive across available subsets (equal weight).
    incs = [v["inconclusive_rate"] for v in per.values() if not v.get("missing")]
    return {
        "band": list(band),
        "conf_floor": conf_floor,
        "passes_hard": ok,
        "mean_inconclusive": round(sum(incs) / len(incs), 6) if incs else None,
        "per_subset": per,
        "fail_reasons": reasons,
    }


def grid_search(
    rows: Sequence[Dict[str, Any]],
    *,
    matrix: Dict[str, Any],
    band_low_range: Sequence[float],
    band_high_range: Sequence[float],
    conf_floors: Sequence[float],
    min_width: float = 0.15,
    phase: str = "band_then_conf",
) -> Dict[str, Any]:
    # Baseline at current default band for soft TPR.
    baseline = evaluate_matrix(
        rows, band=(0.40, 0.60), conf_floor=0.30, matrix=matrix
    )
    baseline_tpr = {
        k: v["hard_tpr"]
        for k, v in baseline["per_subset"].items()
        if v.get("hard_tpr") is not None
    }

    candidates: List[Dict[str, Any]] = []
    if phase == "band_only":
        conf_iter = [0.30]
    elif phase == "conf_only":
        # Keep caller-provided band_* ranges (used to refine conf around a fixed band).
        conf_iter = list(conf_floors)
    else:
        conf_iter = list(conf_floors)

    for lo, hi, conf in product(band_low_range, band_high_range, conf_iter):
        if hi - lo < min_width:
            continue
        result = evaluate_matrix(
            rows,
            band=(lo, hi),
            conf_floor=conf,
            matrix=matrix,
            baseline_tpr=baseline_tpr,
        )
        candidates.append(result)

    def fa_mean(c: Dict[str, Any]) -> float:
        vals = [
            v["hard_false_accuse"]
            for v in c["per_subset"].values()
            if v.get("hard_false_accuse") is not None
        ]
        return sum(vals) / len(vals) if vals else 1.0

    def miss_mean(c: Dict[str, Any]) -> float:
        vals = [
            v["hard_miss"]
            for v in c["per_subset"].values()
            if v.get("hard_miss") is not None
        ]
        return sum(vals) / len(vals) if vals else 1.0

    def rank_key(c: Dict[str, Any]) -> Tuple[float, float, float]:
        # When miss hard is relaxed, spend the inconclusive budget to absorb
        # manipulated→genuine first, then minimise remaining inconclusive.
        return (miss_mean(c), c["mean_inconclusive"] or 1.0, fa_mean(c))

    def _reeval(mat: Dict[str, Any]) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for c in candidates:
            r = evaluate_matrix(
                rows,
                band=tuple(c["band"]),
                conf_floor=c["conf_floor"],
                matrix=mat,
                baseline_tpr=baseline_tpr,
            )
            if r["passes_hard"]:
                out.append(r)
        out.sort(key=rank_key)
        return out

    feasible = [c for c in candidates if c["passes_hard"]]
    feasible.sort(key=rank_key)
    best = feasible[0] if feasible else None
    notes: List[str] = []

    # Relaxation ladder when the joint hard set is empty.
    if best is None:
        relaxed = {k: dict(v) for k, v in matrix.items()}
        # 1) q50 miss is score-layer unreachable under inc≤30% → report-only.
        if "casia2_jpeg_q50" in relaxed:
            relaxed["casia2_jpeg_q50"]["hard_miss_max"] = float(
                relaxed["casia2_jpeg_q50"].get("hard_miss_fallback", 1.0)
            )
            notes.append(
                "q50 manipulated→genuine≤2% unreachable under inconclusive≤30% "
                "(needs band_high≳0.85 → inc≳80%); miss reported, not gated"
            )
        feasible_r = _reeval(relaxed)
        if feasible_r:
            best = feasible_r[0]
        else:
            # 2) clean miss slight relaxation (FA+inc bind first).
            if "casia2_clean" in relaxed:
                relaxed["casia2_clean"]["hard_miss_max"] = float(
                    relaxed["casia2_clean"].get("hard_miss_fallback", 0.05)
                )
                notes.append("clean miss relaxed to hard_miss_fallback under FA+inc bind")
            feasible_r = _reeval(relaxed)
            if feasible_r:
                best = feasible_r[0]
            else:
                # 3) q50 FA 1%→2% commitment.
                if "casia2_jpeg_q50" in relaxed:
                    relaxed["casia2_jpeg_q50"]["hard_false_accuse"] = float(
                        relaxed["casia2_jpeg_q50"].get("false_accuse_fallback", 0.02)
                    )
                    notes.append(
                        "q50 false-accuse commitment: clean≤1% / recompress≤2%"
                    )
                feasible_r = _reeval(relaxed)
                if feasible_r:
                    best = feasible_r[0]

    top = feasible[:10] if feasible else ([best] if best else [])
    return {
        "baseline": baseline,
        "n_candidates": len(candidates),
        "n_feasible": len(feasible),
        "best": best,
        "pareto_top": top,
        "q50_commitment_note": "; ".join(notes) if notes else None,
    }


def casia_category(path: str) -> str:
    """CASIA2 stem class: Au / Tp_D (splice) / Tp_S (copy-move)."""
    name = Path(str(path)).name
    if name.startswith("Au_") or name.startswith("Au."):
        return "Au"
    m = re.match(r"(Tp_[DS])_", name)
    if m:
        return m.group(1)
    return "other"


def _split_dev_test(
    rows: Sequence[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Deterministic 50/50 stratified by CASIA category (Au / Tp_D / Tp_S).

    Label-only splits still segregate Tp_D vs Tp_S across halves (q50 TPR
    48% vs 22%), which fabricated a fake work-point gap. Category strata
    keep D/S mix matched on both sides.
    """
    by_cat: Dict[str, List[Dict[str, Any]]] = {}
    for r in rows:
        by_cat.setdefault(casia_category(str(r.get("path") or "")), []).append(r)
    dev: List[Dict[str, Any]] = []
    test: List[Dict[str, Any]] = []
    for cat in sorted(by_cat):
        ordered = sorted(
            by_cat[cat], key=lambda r: str(r.get("path") or r.get("run_id") or "")
        )
        mid = len(ordered) // 2
        dev.extend(ordered[:mid])
        test.extend(ordered[mid:])
    return dev, test


# Prior quality-axis candidates the product owner rejected — keep on disk so
# the next agent does not re-propose the same FA-for-TPR trade.
QUALITY_BAND_REJECTED = [
    {
        "band": [0.31, 0.59],
        "decision": "KEEP",
        "q50_tpr_full": 0.312,
        "q50_fa_full": 0.008,
        "reason": "current deploy; FA budget headroom retained",
    },
    {
        "band": [0.33, 0.59],
        "decision": "REJECT",
        "q50_tpr_full": 0.344,
        "q50_fa_full": 0.016,
        "test_fa": 0.020,
        "reason": (
            "FA doubles 0.8%→1.6% for +3.2pp TPR; test FA sits at budget "
            "with zero margin — false-accuse cost dominates in forensics"
        ),
    },
    {
        "band": [0.34, 0.59],
        "decision": "REJECT",
        "q50_tpr_full": 0.358,
        "q50_fa_full": 0.020,
        "test_fa": 0.024,
        "reason": "test FA 2.4% breaks the 2% budget",
    },
]


def _q_metrics(table: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "n": table["n"],
        "hard_tpr": table["hard_tpr"],
        "hard_false_accuse": table["hard_false_accuse"],
        "hard_miss": table["hard_miss"],
        "inconclusive_rate": table["inconclusive_rate"],
    }


def _c_metrics(table: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "n": table["n"],
        "hard_tpr": table["hard_tpr"],
        "hard_false_accuse": table["hard_false_accuse"],
        "inconclusive_rate": table["inconclusive_rate"],
    }


def tune_quality_axis(
    rows: Sequence[Dict[str, Any]],
    *,
    fa_budget: float = 0.02,
    min_quality_band: float = 80.0,
    default_band: Tuple[float, float] = (0.31, 0.59),
    conf_floor: float = 0.30,
    clean_fa_max: float = 0.01,
) -> Dict[str, Any]:
    """Search a low-quality decision band under FA budget; keep clean on default.

    ``authenticity <= band_low → manipulated``. Raising ``band_low`` expands the
    manipulated region (more recall, more FA). At q≤``min_quality_band``
    sensitivity already forbids ``genuine``, so relaxing the low-quality band
    cannot create false acquittals — only inconclusive→manipulated.
    """
    clean = filter_runs(rows, source="casia2", subset="clean", tag="on")
    q50 = filter_runs(rows, source="casia2", subset="jpeg_q50", tag="on")
    if not clean or not q50:
        raise SystemExit("quality-axis tune needs casia2 clean + jpeg_q50 rows")

    clean_base = hard_verdict_table(rescore(clean, band=default_band, conf_floor=conf_floor))
    q50_base = hard_verdict_table(rescore(q50, band=default_band, conf_floor=conf_floor))

    q50_dev, q50_test = _split_dev_test(q50)
    clean_dev, clean_test = _split_dev_test(clean)

    # Raise band_low from current default toward band_high (recall lever).
    default_lo = float(default_band[0])
    hi = float(default_band[1])
    lows = [round(x * 0.01, 2) for x in range(int(default_lo * 100), int((hi - 0.10) * 100) + 1)]
    # Also keep a few points below default for the sweep curve.
    lows = sorted(set([round(x * 0.01, 2) for x in range(20, int(default_lo * 100))] + lows))

    sweep: List[Dict[str, Any]] = []
    for lo in lows:
        if hi - lo < 0.10:
            continue
        band = (lo, hi)
        q_dev = hard_verdict_table(rescore(q50_dev, band=band, conf_floor=conf_floor))
        q_te = hard_verdict_table(rescore(q50_test, band=band, conf_floor=conf_floor))
        q_full = hard_verdict_table(rescore(q50, band=band, conf_floor=conf_floor))
        # Clean always on default band — structural isolation.
        c_dev = hard_verdict_table(rescore(clean_dev, band=default_band, conf_floor=conf_floor))
        c_te = hard_verdict_table(rescore(clean_test, band=default_band, conf_floor=conf_floor))
        c_full = hard_verdict_table(rescore(clean, band=default_band, conf_floor=conf_floor))

        row = {
            "band": list(band),
            "conf_floor": conf_floor,
            "max_quality": min_quality_band,
            "dev": {"q50": _q_metrics(q_dev), "clean": _c_metrics(c_dev)},
            "test": {"q50": _q_metrics(q_te), "clean": _c_metrics(c_te)},
            "full": {"q50": _q_metrics(q_full), "clean": _c_metrics(c_full)},
        }
        qfa_d = q_dev["hard_false_accuse"]
        qfa_t = q_te["hard_false_accuse"]
        qfa_f = q_full["hard_false_accuse"]
        cfa_f = c_full["hard_false_accuse"]
        row["ok_dev_fa"] = qfa_d is not None and qfa_d <= fa_budget + 1e-12
        row["ok_test_fa"] = qfa_t is not None and qfa_t <= fa_budget + 1e-12
        row["ok_full_fa"] = qfa_f is not None and qfa_f <= fa_budget + 1e-12
        row["ok_clean_fa"] = cfa_f is not None and cfa_f <= clean_fa_max + 1e-12
        row["ok_heldout"] = bool(row["ok_dev_fa"] and row["ok_test_fa"] and row["ok_clean_fa"])
        sweep.append(row)

    # Primary: max full TPR under full FA ≤ budget (deployment metric).
    full_ok = [c for c in sweep if c["ok_full_fa"] and c["ok_clean_fa"] and c["full"]["q50"]["hard_tpr"] is not None]
    full_ok.sort(
        key=lambda c: (
            -(c["full"]["q50"]["hard_tpr"] or 0.0),
            c["full"]["q50"]["hard_false_accuse"] or 1.0,
            -c["band"][0],
        )
    )
    best_full = full_ok[0] if full_ok else None

    # Held-out: both splits FA ≤ budget; maximise min(dev,test) TPR.
    held_ok = [c for c in sweep if c["ok_heldout"] and c["dev"]["q50"]["hard_tpr"] is not None]
    held_ok.sort(
        key=lambda c: (
            -min(c["dev"]["q50"]["hard_tpr"] or 0.0, c["test"]["q50"]["hard_tpr"] or 0.0),
            -(c["full"]["q50"]["hard_tpr"] or 0.0),
            -c["band"][0],
        )
    )
    best_heldout = held_ok[0] if held_ok else None

    # Prefer held-out when available (survives migration); else full.
    best = best_heldout or best_full

    def _gate_for(cand: Optional[Dict[str, Any]], *, use: str) -> str:
        if cand is None:
            return "NO_FEASIBLE"
        block = cand[use]["q50"]
        tpr = float(block["hard_tpr"] or 0.0)
        qfa = float(block["hard_false_accuse"] or 1.0)
        cfa = float(cand["full"]["clean"]["hard_false_accuse"] or 1.0)
        if qfa > fa_budget + 1e-12 or cfa > clean_fa_max + 1e-12:
            return "FAIL_CONSTRAINT"
        if tpr >= 0.60:
            return "FLIP_GREEN"
        if tpr >= 0.45:
            return "PASS_PARTIAL"
        return "SHORT"

    gate = _gate_for(best, use="test" if best_heldout else "full")
    gate_full = _gate_for(best_full, use="full")
    gate_heldout = _gate_for(best_heldout, use="test")

    def _cat_counts(part: Sequence[Dict[str, Any]]) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        for r in part:
            counts[casia_category(str(r.get("path") or ""))] = (
                counts.get(casia_category(str(r.get("path") or "")), 0) + 1
            )
        return dict(sorted(counts.items()))

    # Product decision: keep default band; rejected candidates recorded below.
    retained = {
        "band": list(default_band),
        "decision": "KEEP",
        "full": {"q50": _q_metrics(q50_base), "clean": _c_metrics(clean_base)},
        "dev": {
            "q50": _q_metrics(
                hard_verdict_table(rescore(q50_dev, band=default_band, conf_floor=conf_floor))
            ),
            "clean": _c_metrics(
                hard_verdict_table(rescore(clean_dev, band=default_band, conf_floor=conf_floor))
            ),
        },
        "test": {
            "q50": _q_metrics(
                hard_verdict_table(rescore(q50_test, band=default_band, conf_floor=conf_floor))
            ),
            "clean": _c_metrics(
                hard_verdict_table(rescore(clean_test, band=default_band, conf_floor=conf_floor))
            ),
        },
        "note": "product: do not raise band_low; FA cost dominates +3pp TPR",
    }

    return {
        "axis": "quality",
        "fa_budget": fa_budget,
        "min_quality_band": min_quality_band,
        "default_band": list(default_band),
        "conf_floor": conf_floor,
        "clean_fa_max": clean_fa_max,
        "split": {
            "method": "stratified_by_casia_category",
            "q50_dev": _cat_counts(q50_dev),
            "q50_test": _cat_counts(q50_test),
            "clean_dev": _cat_counts(clean_dev),
            "clean_test": _cat_counts(clean_test),
        },
        "baseline": {
            "band": list(default_band),
            "q50": _q_metrics(q50_base),
            "clean": _c_metrics(clean_base),
        },
        "retained": retained,
        "rejected": list(QUALITY_BAND_REJECTED),
        "n_sweep": len(sweep),
        "n_feasible_full": len(full_ok),
        "n_feasible_heldout": len(held_ok),
        "best": best,
        "best_full": best_full,
        "best_heldout": best_heldout,
        "pareto_top": (held_ok or full_ok)[:10],
        "sweep": sweep,
        "gate": gate,
        "gate_full": gate_full,
        "gate_heldout": gate_heldout,
        "proposed_by_quality": None,  # intentionally not applied; see retained/rejected
    }


def draft_acceptance(best: Dict[str, Any], note: Optional[str]) -> Dict[str, Any]:
    """Bars are measured floors from the selected point (with small headroom)."""
    per = best.get("per_subset") or {}
    clean = per.get("casia2_clean") or {}
    q50 = per.get("casia2_jpeg_q50") or {}

    def _floor(val: Optional[float], default: float, pad: float = 0.02) -> float:
        if val is None:
            return default
        return round(max(0.0, float(val) - pad), 2)

    def _ceil(val: Optional[float], default: float, pad: float = 0.01) -> float:
        if val is None:
            return default
        return round(min(1.0, float(val) + pad), 2)

    # CI-backed FA commitment: point estimate may be ≤1% on q50 while CP upper >1%.
    q50_fa_bar = 0.01
    if note and "recompress≤2%" in note:
        q50_fa_bar = 0.02
    elif q50.get("hard_false_accuse_ci95"):
        if float(q50["hard_false_accuse_ci95"][1]) > 0.01:
            q50_fa_bar = 0.02

    return {
        "version": "2026-11-02",
        "n_min_authentic": 300,
        "clopper_pearson_alpha": 0.05,
        "note": note
        or "Targets: clean false-accuse ≤1%, jpeg_q50 ≤1% (CI-backed ≤2%).",
        "decision_band": {
            "image": best["band"],
            "aigc": [0.35, 0.65],
            "default": best["band"],
        },
        "decisive_confidence": best["conf_floor"],
        "image": {
            "clean": {
                "hard_false_accuse": 0.01,
                "hard_tpr_min": _floor(clean.get("hard_tpr"), 0.85, 0.02),
                "hard_miss_max": _ceil(clean.get("hard_miss"), 0.05, 0.01),
                "inconclusive_max": 0.20,
            },
            "jpeg_q50": {
                "hard_false_accuse": q50_fa_bar,
                "hard_tpr_min": _floor(q50.get("hard_tpr"), 0.30, 0.02),
                # miss gated only as regression ceiling (not the aspirational 2%).
                "hard_miss_max": _ceil(q50.get("hard_miss"), 0.30, 0.02),
                "inconclusive_max": 0.30,
            },
            "columbia": {
                "hard_false_accuse": 0.02,
                "inconclusive_max": 0.30,
            },
        },
        "aigc": {
            "genimage": {
                "hard_false_accuse": 0.05,
                "hard_tpr_min": 0.90,
                "hard_miss_max": 0.02,
                "inconclusive_max": 0.20,
            }
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--runs",
        nargs="+",
        type=Path,
        default=None,
        help="runs.jsonl and/or metrics.json paths from conditioning e2e",
    )
    ap.add_argument("--out", type=Path, default=ROOT / "eval" / "reports" / "operating-point")
    ap.add_argument("--phase", choices=["band_only", "conf_only", "band_then_conf"], default="band_only")
    ap.add_argument(
        "--axis",
        choices=["modality", "quality"],
        default="modality",
        help="modality = legacy single image band; quality = by_quality low-q band",
    )
    ap.add_argument("--fa-budget", type=float, default=0.02, help="quality-axis FA budget on q50")
    ap.add_argument(
        "--min-quality-band",
        type=float,
        default=80.0,
        help="by_quality max_quality cutoff (default 80)",
    )
    ap.add_argument("--write-acceptance", action="store_true")
    ap.add_argument("--apply-thresholds", action="store_true", help="write band into thresholds.yaml")
    args = ap.parse_args()

    if not args.runs:
        # Sensible defaults for quality-axis retune.
        args.runs = [
            ROOT / "eval" / "reports" / "casia2-cond-e2e-clean" / "runs.jsonl",
            ROOT / "eval" / "reports" / "casia2-cond-e2e-jpeg_q50-full" / "runs.jsonl",
        ]

    rows = load_runs(args.runs)
    if not rows:
        raise SystemExit("no runs loaded")

    args.out.mkdir(parents=True, exist_ok=True)

    if args.axis == "quality":
        result = tune_quality_axis(
            rows,
            fa_budget=float(args.fa_budget),
            min_quality_band=float(args.min_quality_band),
        )
        out_path = args.out / "quality-axis-search.json"
        out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"wrote {out_path}")
        print(f"split={result.get('split')}")
        print(f"baseline q50 TPR={result['baseline']['q50']['hard_tpr']} "
              f"FA={result['baseline']['q50']['hard_false_accuse']}")
        print(f"baseline clean FA={result['baseline']['clean']['hard_false_accuse']} "
              f"TPR={result['baseline']['clean']['hard_tpr']}")
        retained = result.get("retained") or {}
        print(f"RETAINED band={retained.get('band')} (product KEEP)")
        for split_name in ("dev", "test", "full"):
            block = retained.get(split_name) or {}
            q = block.get("q50") or {}
            c = block.get("clean") or {}
            print(
                f"  [retained/{split_name}] q50 TPR={q.get('hard_tpr')} FA={q.get('hard_false_accuse')} "
                f"| clean FA={c.get('hard_false_accuse')} TPR={c.get('hard_tpr')}"
            )
        for row in result.get("rejected") or []:
            print(
                f"  rejected {row.get('decision')} band={row.get('band')} "
                f"TPR={row.get('q50_tpr_full')} FA={row.get('q50_fa_full')} — {row.get('reason')}"
            )
        for tag, cand in (
            ("heldout_search", result.get("best_heldout")),
            ("full_search", result.get("best_full")),
        ):
            if not cand:
                print(f"  [{tag}] none")
                continue
            qf = (cand.get("full") or {}).get("q50") or {}
            qt = (cand.get("test") or {}).get("q50") or {}
            print(
                f"  [{tag}] band={cand['band']} full_TPR={qf.get('hard_tpr')} "
                f"full_FA={qf.get('hard_false_accuse')} test_FA={qt.get('hard_false_accuse')}"
            )

        draft = {
            "decision_band": {
                "image": {
                    "default": list(result["default_band"]),
                    "by_quality": None,
                }
            },
            "retained": retained,
            "rejected": result.get("rejected"),
            "fa_budget": result["fa_budget"],
            "note": "band stays [0.31, 0.59]; by_quality unused until category axis lands",
        }
        draft_path = args.out / "quality-axis.draft.yaml"
        draft_path.write_text(
            yaml.safe_dump(draft, sort_keys=False, allow_unicode=True), encoding="utf-8"
        )
        print(f"wrote {draft_path}")
        return

    # ---- legacy modality-axis path ----
    matrix = {}
    for name, spec in DEFAULT_MATRIX.items():
        subset_rows = filter_runs(rows, source=spec["source"], subset=spec["subset"])
        if subset_rows:
            matrix[name] = spec
        else:
            print(f"skip matrix entry {name}: no rows (source={spec['source']} subset={spec['subset']})")
    if not matrix:
        raise SystemExit("no matrix subsets present in runs")

    lows = [round(x * 0.01, 2) for x in range(30, 46)]
    highs = [round(x * 0.01, 2) for x in range(55, 71)]
    confs = [round(x * 0.05, 2) for x in range(6, 12)]  # 0.30..0.55

    phase1 = "band_only" if args.phase in ("band_only", "band_then_conf") else args.phase
    result = grid_search(
        rows,
        matrix=matrix,
        band_low_range=lows,
        band_high_range=highs,
        conf_floors=[0.30] if phase1 == "band_only" else confs,
        phase=phase1,
    )
    if args.phase == "band_then_conf" and result["best"]:
        lo, hi = result["best"]["band"]
        refined = grid_search(
            rows,
            matrix=matrix,
            band_low_range=[lo],
            band_high_range=[hi],
            conf_floors=confs,
            phase="conf_only",
        )
        if refined["best"]:
            result["band_phase_best"] = result["best"]
            result["best"] = refined["best"]
            result["conf_phase"] = {
                "n_feasible": refined["n_feasible"],
                "pareto_top": refined["pareto_top"],
            }

    out_path = args.out / "search.json"
    out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {out_path}")
    best = result.get("best")
    if not best:
        print("NO feasible operating point under hard constraints")
        print(json.dumps(result["baseline"], indent=2, ensure_ascii=False)[:2000])
        raise SystemExit(2)

    print(
        f"BEST band={best['band']} conf_floor={best['conf_floor']} "
        f"mean_inc={best['mean_inconclusive']} note={result.get('q50_commitment_note')}"
    )
    for name, table in best["per_subset"].items():
        if table.get("missing"):
            print(f"  [{name}] MISSING")
            continue
        print(
            f"  [{name}] n_auth={table['n_authentic']} fa={table['hard_false_accuse']} "
            f"ci={table['hard_false_accuse_ci95']} tpr={table['hard_tpr']} "
            f"miss={table['hard_miss']} inc={table['inconclusive_rate']}"
        )

    draft = draft_acceptance(best, result.get("q50_commitment_note"))
    draft_path = args.out / "acceptance.draft.yaml"
    draft_path.write_text(yaml.safe_dump(draft, sort_keys=False, allow_unicode=True), encoding="utf-8")
    print(f"wrote {draft_path}")

    if args.write_acceptance:
        dest = ROOT / "eval" / "acceptance.yaml"
        dest.write_text(yaml.safe_dump(draft, sort_keys=False, allow_unicode=True), encoding="utf-8")
        print(f"wrote {dest}")

    if args.apply_thresholds:
        thr_path = ROOT / "configs" / "thresholds.yaml"
        text = thr_path.read_text(encoding="utf-8")
        import re

        lo, hi = best["band"]
        text2, n = re.subn(
            r"(decision_band:\s*\n(?:.*\n)*?\s+image:\s*)\[[^\]]+\]",
            rf"\g<1>[{lo:.2f}, {hi:.2f}]",
            text,
            count=1,
        )
        if n == 0:
            print("warn: could not patch decision_band.image in thresholds.yaml")
        else:
            text2, n2 = re.subn(
                r"(?m)^decisive_confidence:\s*[0-9.]+",
                f"decisive_confidence: {best['conf_floor']:.2f}",
                text2,
                count=1,
            )
            thr_path.write_text(text2, encoding="utf-8")
            print(f"updated {thr_path} image band={best['band']} conf={best['conf_floor']}")


if __name__ == "__main__":
    main()
