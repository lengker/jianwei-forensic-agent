"""Run the evaluation suite and write comparable metrics reports.

Examples::

    python scripts/eval_suite.py --quick
    python scripts/eval_suite.py --quick --ops fft,wavelet,noise
    python scripts/eval_suite.py --full --ops effort,npr --task aigc
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import List, Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.harness import (  # noqa: E402
    ManifestRow,
    group_metrics,
    load_manifest,
    metrics_for_records,
    run_end_to_end,
    run_operator,
    write_report,
)

MANIFESTS = {
    "tamper": ROOT / "eval" / "manifests" / "images_tamper.jsonl",
    "aigc": ROOT / "eval" / "manifests" / "images_aigc.jsonl",
}

DEFAULT_OPS = {
    "tamper": ["trufor", "mvssnet"],
    "aigc": ["effort", "npr", "univfd"],
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--quick", action="store_true", help="cap samples (default 40)")
    ap.add_argument("--full", action="store_true", help="no sample cap")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--ops", default="", help="comma-separated operator names")
    ap.add_argument("--task", choices=["tamper", "aigc", "both"], default="both")
    ap.add_argument("--split", default="test")
    ap.add_argument(
        "--subset",
        default="clean",
        help="manifest subset filter (default: clean). Pass 'all' for every subset.",
    )
    ap.add_argument(
        "--derived",
        default="",
        help="alias for --subset when evaluating a robustness op (jpeg_q70, …)",
    )
    ap.add_argument("--source", default="", help="optional source filter, e.g. casia2")
    ap.add_argument("--e2e", action="store_true", help="also run fused end-to-end")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--write-baseline", action="store_true", help="copy metrics into eval/baseline.json")
    ap.add_argument(
        "--check-gates",
        action="store_true",
        help="print admission gate decisions and exit non-zero on models.yaml drift",
    )
    args = ap.parse_args()

    if args.check_gates:
        raise SystemExit(_run_check_gates())

    if args.derived:
        args.subset = args.derived

    limit: Optional[int]
    if args.full:
        limit = args.limit  # None = entire split
    elif args.limit is not None:
        limit = args.limit
    else:
        limit = 40  # --quick default (also the no-flag default)

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out_dir = args.out or (ROOT / "eval" / "reports" / stamp)
    artifact_dir = ROOT / ".cache" / "eval" / stamp

    tasks = ["tamper", "aigc"] if args.task == "both" else [args.task]
    all_op_metrics = {}
    all_records = []
    e2e_summary = {}

    for task in tasks:
        manifest = MANIFESTS[task]
        if not manifest.exists() or manifest.stat().st_size == 0:
            print(f"[skip] missing manifest {manifest}")
            continue
        rows = load_manifest(manifest, split=args.split)
        if args.subset and args.subset != "all":
            rows = [r for r in rows if r.subset == args.subset]
        if args.source:
            rows = [r for r in rows if r.source == args.source]
        rows = _stratified_limit(rows, limit)
        if not rows:
            print(f"[skip] no rows for split={args.split} subset={args.subset} source={args.source or '*'}")
            continue
        ops = [t for t in args.ops.split(",") if t] or list(DEFAULT_OPS[task])
        print(
            f"== {task} split={args.split} subset={args.subset} "
            f"source={args.source or '*'} n={len(rows)} ops={ops}"
        )
        for tool in ops:
            try:
                records = run_operator(tool, rows, artifact_dir=artifact_dir, limit=None)
            except Exception as exc:
                print(f"  [{tool}] failed: {exc}")
                continue
            all_records.extend(records)
            m = metrics_for_records(records)
            key = f"{task}|{tool}|{args.subset}"
            all_op_metrics[key] = m
            binary_flag = " BINARY" if m.get("score_nearly_binary") else ""
            print(
                f"  [{tool}] n_ok={m.get('n_ok', 0)} auc={_fmt(m.get('auc'))} "
                f"eer={_fmt(m.get('eer'))} fpr={_fmt(m.get('fpr'))} fnr={_fmt(m.get('fnr'))} "
                f"uniq={m.get('n_unique_scores')}{binary_flag}"
            )
            for gkey, gm in group_metrics(records, keys=("source",)).items():
                all_op_metrics[f"{task}|{tool}|{args.subset}|src:{gkey}"] = gm

        if args.e2e:
            e2e_rows = run_end_to_end(rows, ops, artifact_dir=artifact_dir, limit=None)
            e2e_summary[task] = metrics_for_records(e2e_rows)
            pred_pos = sum(1 for r in e2e_rows if r.get("verdict") == "manipulated")
            e2e_summary[task]["verdict_manipulated"] = pred_pos
            e2e_summary[task]["verdict_genuine"] = sum(
                1 for r in e2e_rows if r.get("verdict") == "genuine"
            )
            e2e_summary[task]["verdict_inconclusive"] = sum(
                1 for r in e2e_rows if r.get("verdict") == "inconclusive"
            )

    metrics_path = write_report(
        out_dir,
        operator_metrics=all_op_metrics,
        e2e_metrics=e2e_summary or None,
        meta={
            "split": args.split,
            "subset": args.subset,
            "source": args.source or None,
            "limit": limit,
            "tasks": tasks,
        },
    )
    print(f"wrote {metrics_path}")

    if args.write_baseline:
        try:
            source = str(metrics_path.resolve().relative_to(ROOT.resolve())).replace("\\", "/")
        except ValueError:
            source = str(metrics_path)
        baseline = {
            "source": source,
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "fingerprint": _baseline_fingerprint(
                ops=[t for t in (args.ops.split(",") if args.ops else []) if t]
                or None,
                tasks=tasks,
                split=args.split,
                subset=args.subset,
                source=args.source or None,
            ),
            "operators": all_op_metrics,
            "end_to_end": e2e_summary,
            "note": (
                "clean-only baseline; report AUC+EER+FPR@5%+uniq_ratio. "
                "local_smoke is plumbing only — never a quality claim."
            ),
        }
        dest = ROOT / "eval" / "baseline.json"
        dest.write_text(json.dumps(baseline, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"wrote {dest}")


def _run_check_gates() -> int:
    from services.core.gates import assert_models_weights_match_gates, check_all

    print("tool                 pass  weight  EER     uniq_r  reason")
    print("-" * 88)
    for d in check_all():
        status = "PASS" if d.passed else "FAIL"
        if d.unevaluated:
            status = "PEND"
        print(
            f"{d.tool:<20} {status:<5} {d.weight:<7.2f} "
            f"{'—' if d.eer is None else f'{d.eer:.3f}':<7} "
            f"{'—' if d.uniq_ratio is None else f'{d.uniq_ratio:.3f}':<7} "
            f"{d.reason}"
        )
    errors = assert_models_weights_match_gates()
    if errors:
        print("\nmodels.yaml drift:")
        for err in errors:
            print(f"  - {err}")
        return 1
    print("\ngates OK (models.yaml weights match).")
    return 0


def _baseline_fingerprint(
    *,
    ops: Optional[List[str]],
    tasks: List[str],
    split: str,
    subset: str,
    source: Optional[str],
) -> dict:
    import hashlib
    import subprocess

    manifests = []
    sha = hashlib.sha256()
    for task in tasks:
        path = MANIFESTS[task]
        if not path.exists():
            continue
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        manifests.append({"path": str(path.relative_to(ROOT)).replace("\\", "/"), "sha256": digest})
        sha.update(digest.encode())
    git_rev = "unknown"
    try:
        git_rev = (
            subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(ROOT), stderr=subprocess.DEVNULL)
            .decode()
            .strip()
        )
    except Exception:
        pass
    return {
        "operator_set": ops,
        "tasks": tasks,
        "split": split,
        "subset": subset,
        "source": source,
        "manifest_sha256": sha.hexdigest(),
        "manifests": manifests,
        "git_rev": git_rev,
        "exclude_from_quality": ["local_smoke"],
    }


def _stratified_limit(rows: List[ManifestRow], limit: Optional[int]) -> List[ManifestRow]:
    """Keep class balance when capping; None / oversized → unchanged."""
    if limit is None or limit >= len(rows):
        return list(rows)
    pos = [r for r in rows if r.label == 1]
    neg = [r for r in rows if r.label == 0]
    half = limit // 2
    take_pos = pos[:half]
    take_neg = neg[: limit - len(take_pos)]
    out = take_neg + take_pos
    # Preserve original relative order for reproducibility
    wanted = {id(r) for r in out}
    return [r for r in rows if id(r) in wanted]


def _fmt(v) -> str:
    if v is None:
        return "—"
    try:
        return f"{float(v):.3f}"
    except Exception:
        return str(v)


if __name__ == "__main__":
    main()
