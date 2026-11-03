"""B3: measure hard-TPR per JPEG quality band for sensitivity.bands.

Builds/uses jpeg_q{60,70,80,50} e2e runs (or rescores existing) and writes
a draft ``sensitivity.bands`` block for thresholds.yaml.

    python scripts/eval_sensitivity_curve.py \\
      --runs eval/reports/casia2-cond-e2e-clean/runs.jsonl \\
             eval/reports/casia2-cond-e2e-jpeg_q50-full/runs.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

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


def _image_band() -> tuple:
    acc_path = ROOT / "eval" / "acceptance.yaml"
    if acc_path.exists():
        acc = yaml.safe_load(acc_path.read_text(encoding="utf-8")) or {}
        cfg = acc.get("decision_band") or {}
        if isinstance(cfg, dict):
            pair = cfg.get("image") or cfg.get("default") or [0.31, 0.59]
        else:
            pair = cfg
        return float(pair[0]), float(pair[1])
    return 0.31, 0.59


def _rescore(rows: List[Dict[str, Any]], band: tuple, conf_floor: float) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for r in rows:
        if "authenticity" not in r:
            out.append(r)
            continue
        verdict = apply_decision(
            float(r["authenticity"]),
            float(r.get("confidence", 1.0)),
            float(r.get("coverage", 1.0)),
            int(r.get("n_usable", 2)),
            band=band,
            conf_floor=conf_floor,
        )
        out.append({**r, "verdict": verdict})
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", nargs="+", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=ROOT / "eval" / "reports" / "sensitivity-curve")
    args = ap.parse_args()

    band = _image_band()
    rows = _rescore(load_runs(args.runs), band=band, conf_floor=0.30)
    # Map subset name → measured hard_TPR (manipulated→manipulated).
    subsets = sorted({r.get("subset") for r in rows if r.get("subset")})
    bands: List[Dict[str, Any]] = []
    report: Dict[str, Any] = {"subsets": {}, "decision_band_image": list(band)}
    for subset in subsets:
        sub = filter_runs(rows, subset=str(subset), tag="on")
        if not sub:
            continue
        # Normalize labels
        norm = []
        for r in sub:
            lab = r.get("label")
            lab_i = 0 if lab in (0, "0", "authentic") else 1
            norm.append({**r, "label": lab_i})
        table = hard_verdict_table(norm)
        report["subsets"][subset] = table
        # Parse quality from subset name jpeg_qNN
        q = None
        if str(subset).startswith("jpeg_q"):
            try:
                q = int(str(subset).replace("jpeg_q", ""))
            except ValueError:
                q = None
        elif subset == "clean":
            q = 95  # proxy for high-quality band
        if q is not None and table["hard_tpr"] is not None:
            bands.append(
                {
                    "max_quality": q if subset != "clean" else 101,
                    "hard_tpr": round(float(table["hard_tpr"]), 4),
                    "label": f"q≤{q}" if subset != "clean" else "clean/>80",
                    "source": f"casia2#{subset}",
                    "n_manipulated": table["n_manipulated"],
                }
            )

    # Sort ascending max_quality for estimate_sensitivity first-match.
    bands.sort(key=lambda b: float(b["max_quality"]))
    draft = {
        "min_tpr_for_genuine": 0.60,
        "unknown_quality_tpr": min((b["hard_tpr"] for b in bands), default=0.31),
        "bands": bands,
        "note": "All hard_tpr values are measured — no conservative placeholders.",
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "metrics.json").write_text(
        json.dumps({"report": report, "sensitivity_draft": draft}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (args.out / "sensitivity.draft.yaml").write_text(
        yaml.safe_dump({"sensitivity": draft}, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    print(yaml.safe_dump({"sensitivity": draft}, allow_unicode=True, sort_keys=False))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
