"""M2-1c: TruFor native resolution + 8×8 grid pad A/B (no scaling).

Hypothesis (opposite of vetoed M2-1a short_side_512): low-pass upscaling
washes out JPEG-block cues; keeping native pixels and only padding to the
JPEG 8×8 grid should preserve them.

Policies (same images, one TruFor load)::

  * ``none``         — upstream bit-exact (no pad)
  * ``native_grid8`` — no scale; pad H/W to multiples of 8

Gate (do NOT use hard_TPR on a fixed band — that confounds score drift)::

  q50  TPR@FA≤2% ≥ 45%   AND   clean FA ≤ 2%
  (operator-level also report TPR@FA5% via scripts/ab_paired_report.py)

Method note: native_grid8 changes *two* things (no upscale + native size).
PASS is only attributed to grid/scale strategy when the ``min_side_px ≥ 256``
slice also wins; otherwise add a third arm ``pad_to_512_no_resize``.

Usage::

    python scripts/eval_trufor_native_grid_ab.py \\
        --subsets jpeg_q50,clean --limit 200 \\
        --out eval/reports/trufor-native-grid-ab-n200
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections import Counter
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

POLICIES = ("none", "native_grid8")
GATE_TPR = 0.45
GATE_CLEAN_FA = 0.02
MIN_SIDE_SLICE = 256


def _pack(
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
        "min_side_px": (trufor_metrics or {}).get("min_side_px"),
        "resolution_adequacy": (trufor_metrics or {}).get("resolution_adequacy"),
        "condition_factors_combined": float(fusion.condition_factors_combined or 1.0),
        "quality_estimate": (fusion.quality_profile or {}).get("quality_estimate"),
        "encode_generations": (fusion.quality_profile or {}).get("encode_generations"),
        "sensitivity": getattr(fusion, "sensitivity", None),
    }


def _hard_summary(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    table = hard_verdict_table(rows)
    return {
        "n": table["n"],
        "hard_tpr": table["hard_tpr"],
        "hard_false_accuse": table["hard_false_accuse"],
        "hard_miss": table["hard_miss"],
        "inconclusive_rate": table["inconclusive_rate"],
        "note": "hard_* is fixed-band diagnostic only — gate uses TPR@FA via ab_paired_report",
    }


def _resolution_distribution(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    sides: List[float] = []
    adeq: List[float] = []
    for r in rows:
        m = r.get("trufor_metrics") or {}
        if m.get("min_side_px") is not None:
            sides.append(float(m["min_side_px"]))
        if m.get("resolution_adequacy") is not None:
            adeq.append(float(m["resolution_adequacy"]))
    if not sides:
        return {"n": 0}
    sides_s = sorted(sides)
    buckets = Counter()
    for s in sides:
        if s < 256:
            buckets["lt_256"] += 1
        elif s < 384:
            buckets["256_383"] += 1
        elif s < 512:
            buckets["384_511"] += 1
        else:
            buckets["ge_512"] += 1
    return {
        "n": len(sides),
        "min": sides_s[0],
        "p50": sides_s[len(sides_s) // 2],
        "max": sides_s[-1],
        "mean": round(sum(sides) / len(sides), 1),
        "buckets": dict(buckets),
        "adequacy_mean": round(sum(adeq) / len(adeq), 3) if adeq else None,
        "n_min_side_ge_256": sum(1 for s in sides if s >= MIN_SIDE_SLICE),
        "n_min_side_lt_256": sum(1 for s in sides if s < MIN_SIDE_SLICE),
    }


def _select_rows(subset: str, source: str, split: str, limit: int) -> List[Any]:
    rows = [
        r
        for r in load_manifest(ROOT / "eval" / "manifests" / "images_tamper.jsonl", split=split)
        if r.subset == subset and (not source or r.source == source)
    ]
    neg = [r for r in rows if r.label == 0][: limit // 2]
    pos = [r for r in rows if r.label == 1][: limit - len(neg)]
    return neg + pos


def _run_subset(
    *,
    subset: str,
    source: str,
    split: str,
    limit: int,
    align: int,
    out_dir: Path,
    trufor: Any,
    mvss: Any,
    compression: Any,
) -> Dict[str, Any]:
    selected = _select_rows(subset, source, split, limit)
    if not selected:
        raise SystemExit(f"no rows for {source}/{subset}")
    print(
        f"== M2-1c TruFor native-grid A/B n={len(selected)} "
        f"policies={list(POLICIES)} subset={subset} align={align}"
    )
    per_policy: Dict[str, List[Dict[str, Any]]] = {p: [] for p in POLICIES}
    artifact = out_dir / "artifacts" / subset
    artifact.mkdir(parents=True, exist_ok=True)

    for idx, row in enumerate(selected):
        path = row.resolve()
        image = _load_image_rgb(path)
        base_payload = {
            "image": image,
            "source_path": str(path),
            "subset": row.subset,
            "artifact_dir": artifact / f"{idx:05d}",
            "stem": "m21c",
        }
        fixed = [
            mvss.run({**base_payload, "stem": "mvss"}),
            compression.run({**base_payload, "stem": "comp"}),
        ]
        for policy in POLICIES:
            local = {
                **base_payload,
                "resize_policy": policy,
                "stem": f"trufor_{policy}",
            }
            if policy == "native_grid8":
                local["resize_align"] = int(align)
            tf = trufor.run(local)
            fusion = fuse(
                [tf, *fixed],
                planned=["trufor", "mvssnet", "compression"],
            )
            per_policy[policy].append(
                _pack(
                    fusion,
                    run_id=f"{subset}-{idx:05d}-{policy}",
                    path=path,
                    source=row.source,
                    subset=row.subset,
                    split=row.split,
                    label=row.label,
                    policy=policy,
                    trufor_fake=float(tf.fake_score),
                    trufor_metrics=dict(tf.metrics or {}),
                )
            )
        if (idx + 1) % 25 == 0:
            print(f"  … {subset} {idx + 1}/{len(selected)}")

    out_dir.mkdir(parents=True, exist_ok=True)
    block: Dict[str, Any] = {
        "subset": subset,
        "source": source,
        "n": len(selected),
        "policies": {},
        "resolution": {},
    }
    for policy, runs in per_policy.items():
        path = out_dir / f"runs_{subset}_{policy}.jsonl"
        # Also write the legacy name for the primary (jpeg_q50) subset so the
        # user's ab_paired_report one-liner still works.
        path.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in runs) + "\n",
            encoding="utf-8",
        )
        if subset == "jpeg_q50":
            (out_dir / f"runs_{policy}.jsonl").write_text(
                path.read_text(encoding="utf-8"), encoding="utf-8"
            )
        stats = _hard_summary(runs)
        res = _resolution_distribution(runs)
        block["policies"][policy] = {**stats, "resolution": res}
        block["resolution"][policy] = res
        print(
            f"  {subset}/{policy}: hard_TPR={stats['hard_tpr']} "
            f"hard_FA={stats['hard_false_accuse']} "
            f"min_side p50={res.get('p50')} ge256={res.get('n_min_side_ge_256')}"
        )
    return block


def _invoke_ab(
    baseline: Path,
    variant: Path,
    *,
    field: str,
    fa_budget: float,
    gate_tpr: float,
    invert: bool,
    json_out: Path,
) -> Dict[str, Any]:
    cmd = [
        sys.executable,
        str(ROOT / "scripts" / "ab_paired_report.py"),
        "--baseline",
        str(baseline),
        "--variant",
        str(variant),
        "--field",
        field,
        "--fa-budget",
        str(fa_budget),
        "--gate-tpr",
        str(gate_tpr),
        "--json-out",
        str(json_out),
    ]
    if invert:
        cmd.append("--invert")
    print(">>", " ".join(cmd))
    proc = subprocess.run(
        cmd,
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if proc.stdout:
        print(proc.stdout)
    if proc.returncode != 0:
        print(proc.stderr or "", file=sys.stderr)
        raise SystemExit(proc.returncode)
    return json.loads(json_out.read_text(encoding="utf-8"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--subsets",
        default="jpeg_q50,clean",
        help="comma-separated subsets (default: jpeg_q50,clean)",
    )
    ap.add_argument("--source", default="casia2")
    ap.add_argument("--split", default="test")
    ap.add_argument("--limit", type=int, default=200, help="per-subset n (default 200)")
    ap.add_argument(
        "--out",
        type=Path,
        default=ROOT / "eval" / "reports" / "trufor-native-grid-ab-n200",
    )
    ap.add_argument("--align", type=int, default=8)
    ap.add_argument(
        "--skip-judge",
        action="store_true",
        help="only produce runs_*.jsonl; do not call ab_paired_report",
    )
    args = ap.parse_args()
    subsets = [s.strip() for s in args.subsets.split(",") if s.strip()]

    from services.core.operator_catalog import register_all

    register_all()
    trufor = get_adapter("trufor")
    mvss = get_adapter("mvssnet")
    compression = get_adapter("compression")
    if trufor is None or mvss is None or compression is None:
        raise SystemExit("missing adapters")
    trufor.load_model()
    mvss.load_model()
    compression.load_model()

    args.out.mkdir(parents=True, exist_ok=True)
    summary: Dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source": args.source,
        "limit": args.limit,
        "align": args.align,
        "gate": {
            "q50_tpr_at_fa02": GATE_TPR,
            "clean_fa_max": GATE_CLEAN_FA,
            "note": "Use ab_paired_report TPR@FA — not hard_TPR on fixed band",
        },
        "method_note": (
            "native_grid8 changes no-upscale AND native resolution. "
            "Attribute to grid/scale only if min_side≥256 slice also wins; "
            "else add pad_to_512_no_resize third arm."
        ),
        "subsets": {},
        "judgements": {},
    }

    for subset in subsets:
        # clean uses casia2; allow override only via --source for others
        src = args.source
        summary["subsets"][subset] = _run_subset(
            subset=subset,
            source=src,
            split=args.split,
            limit=args.limit,
            align=args.align,
            out_dir=args.out,
            trufor=trufor,
            mvss=mvss,
            compression=compression,
        )

    if not args.skip_judge and "jpeg_q50" in subsets:
        base = args.out / "runs_none.jsonl"
        var = args.out / "runs_native_grid8.jsonl"
        # Operator-level screen @ FA 5%
        summary["judgements"]["operator_fa05"] = _invoke_ab(
            base,
            var,
            field="trufor_fake",
            fa_budget=0.05,
            gate_tpr=GATE_TPR,
            invert=False,
            json_out=args.out / "judge_operator_fa05.json",
        )
        # E2E confirm @ FA 2%
        summary["judgements"]["e2e_fa02"] = _invoke_ab(
            base,
            var,
            field="authenticity",
            fa_budget=0.02,
            gate_tpr=GATE_TPR,
            invert=True,
            json_out=args.out / "judge_e2e_fa02.json",
        )

        # Dual-condition clean FA (hard verdict false-accuse on authentic).
        clean_fa = None
        if "clean" in summary["subsets"]:
            clean_var = (
                summary["subsets"]["clean"]["policies"].get("native_grid8") or {}
            )
            clean_fa = clean_var.get("hard_false_accuse")
            summary["judgements"]["clean_hard_fa_native_grid8"] = clean_fa

        e2e = summary["judgements"]["e2e_fa02"]
        op = summary["judgements"]["operator_fa05"]
        e2e_gate = str(e2e.get("gate") or "")
        op_gate = str(op.get("gate") or "")
        clean_ok = clean_fa is None or float(clean_fa) <= GATE_CLEAN_FA + 1e-12
        dual = "PASS" if (
            e2e_gate.startswith("PASS") and clean_ok
        ) else (
            "HOLD" if e2e_gate.startswith("HOLD") and clean_ok
            else "FAIL_CLEAN_FA" if not clean_ok and "PASS" in e2e_gate
            else e2e_gate.split("—")[0].strip() if e2e_gate else "FAIL"
        )
        # Resolution slice hint
        res = (
            summary["subsets"]["jpeg_q50"]["policies"]
            .get("native_grid8", {})
            .get("resolution")
            or {}
        )
        summary["decision"] = {
            "dual_condition": (
                f"q50 TPR@FA2%≥{GATE_TPR} (ab_paired_report) AND "
                f"clean hard_FA≤{GATE_CLEAN_FA}"
            ),
            "e2e_gate": e2e_gate,
            "operator_gate_fa05": op_gate,
            "clean_hard_fa": clean_fa,
            "clean_fa_ok": clean_ok,
            "verdict": dual,
            "resolution": res,
            "method_reminder": summary["method_note"],
        }

    (args.out / "metrics.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    decision = (summary.get("decision") or {}).get("verdict", "pending")
    lines = [
        f"# M2-1c TruFor native_grid8 A/B",
        "",
        f"- subsets={subsets} · n/subset={args.limit} · align={args.align}",
        f"- **dual verdict: {decision}**",
        f"- gate: q50 TPR@FA2%≥{GATE_TPR:.0%} AND clean FA≤{GATE_CLEAN_FA:.0%}",
        f"- method: {summary['method_note']}",
        "",
        "Judgements live in `judge_*.json`; do not re-litigate hard_TPR.",
        "",
    ]
    (args.out / "CONCLUSION.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"decision={decision} wrote {args.out}")


if __name__ == "__main__":
    main()
