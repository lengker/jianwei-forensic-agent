"""Fit per-operator Platt / isotonic calibrators on the *dev* split.

Gate-first: tools with EER > 0.35 are recorded as ``calibrated: false``
and never get a mapping that would turn coin-flips into confident probabilities.

Example::

    python scripts/fit_calibration.py --ops trufor --task tamper --source casia2
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path
from typing import Any, Dict

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.calibrate import (  # noqa: E402
    brier_score,
    fit_isotonic,
    fit_platt,
    reliability_curve,
)
from eval.harness import load_manifest, run_operator  # noqa: E402
from eval.metrics import summarize_binary  # noqa: E402
from services.core.gates import decide as gate_decide  # noqa: E402

MANIFESTS = {
    "tamper": ROOT / "eval" / "manifests" / "images_tamper.jsonl",
    "aigc": ROOT / "eval" / "manifests" / "images_aigc.jsonl",
    "audio": ROOT / "eval" / "manifests" / "audio_spoof.jsonl",
    "video": ROOT / "eval" / "manifests" / "video_deepfake.jsonl",
}
OUT_YAML = ROOT / "configs" / "calibration.yaml"
ISO_DIR = ROOT / "configs" / "isotonic"
REPORT_DIR = ROOT / "eval" / "reports" / "calibration"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ops", default="fft,wavelet,noise")
    ap.add_argument("--task", choices=["tamper", "aigc", "audio", "video"], default="tamper")
    ap.add_argument("--source", default="", help="fit on one corpus family only, e.g. casia2")
    ap.add_argument("--min-isotonic", type=int, default=500, help="min total n for isotonic")
    ap.add_argument("--min-per-class", type=int, default=500, help="min n per class for isotonic")
    ap.add_argument("--max-eer", type=float, default=0.35)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    manifest = MANIFESTS[args.task]
    rows = [r for r in load_manifest(manifest, split="dev") if r.subset == "clean"]
    if args.source:
        rows = [r for r in rows if r.source == args.source]
    if len(rows) < 2:
        print("dev split too small; need labelled clean rows")
        raise SystemExit(1)

    tools = [t for t in args.ops.split(",") if t]
    artifact_dir = ROOT / ".cache" / "eval" / "fit_calibration"
    tools_cfg: Dict[str, Any] = {}
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    for tool in tools:
        print(f"fitting {tool} on {len(rows)} dev rows (source={args.source or '*'})…")
        decision = gate_decide(tool)
        if not decision.passed:
            tools_cfg[tool] = {
                "method": "identity",
                "calibrated": False,
                "eer_at_fit": decision.eer,
                "uniq_at_fit": None,
                "n": decision.n,
                "reason": f"gate FAIL — refused calibration ({decision.reason})",
            }
            print(f"  skip {tool}: gate FAIL")
            continue

        records = run_operator(tool, rows, artifact_dir=artifact_dir, limit=args.limit)
        ok = [
            r
            for r in records
            if r.get("status") in ("ok", "") and np.isfinite(r.get("score", float("nan")))
        ]
        if len(ok) < 4:
            print(f"  skip {tool}: only {len(ok)} usable scores")
            continue
        scores = [float(r["score"]) for r in ok]
        labels = [int(r["label"]) for r in ok]
        if len(set(labels)) < 2:
            print(f"  skip {tool}: need both classes on dev")
            continue

        summary = summarize_binary(labels, scores)
        eer = summary.get("eer")
        uniq = summary.get("n_unique_scores")
        auc = summary.get("auc")
        n_pos = summary.get("n_pos", 0)
        n_neg = summary.get("n_neg", 0)

        if eer is not None and float(eer) > args.max_eer:
            tools_cfg[tool] = {
                "method": "identity",
                "calibrated": False,
                "eer_at_fit": eer,
                "uniq_at_fit": uniq,
                "n": len(ok),
                "auc": auc,
                "reason": f"EER {eer:.3f} > {args.max_eer} — refused calibration",
            }
            print(f"  skip {tool}: EER {eer:.3f} > {args.max_eer}")
            continue

        use_iso = (
            len(ok) >= args.min_isotonic
            and n_pos >= args.min_per_class
            and n_neg >= args.min_per_class
        )
        try:
            if use_iso:
                fit = fit_isotonic(scores, labels)
                ISO_DIR.mkdir(parents=True, exist_ok=True)
                iso_file = ISO_DIR / f"{tool}.json"
                iso_file.write_text(
                    json.dumps({"x": fit["x"], "y": fit["y"]}, indent=2),
                    encoding="utf-8",
                )
                entry: Dict[str, Any] = {
                    "method": "isotonic",
                    "file": f"configs/isotonic/{tool}.json",
                    "calibrated": True,
                    "n": fit["n"],
                    "auc": auc,
                    "eer_at_fit": eer,
                    "uniq_at_fit": uniq,
                }
            else:
                fit = fit_platt(scores, labels, space="raw")
                entry = {
                    "method": "platt",
                    "space": "raw",
                    "a": fit["a"],
                    "b": fit["b"],
                    "calibrated": True,
                    "n": fit["n"],
                    "auc": auc,
                    "eer_at_fit": eer,
                    "uniq_at_fit": uniq,
                }
        except Exception as exc:
            tools_cfg[tool] = {
                "method": "identity",
                "calibrated": False,
                "eer_at_fit": eer,
                "uniq_at_fit": uniq,
                "n": len(ok),
                "auc": auc,
                "reason": str(exc),
            }
            print(f"  skip {tool}: {exc}")
            continue

        cal_scores = fit["calibrated_scores"]
        entry["brier"] = brier_score(cal_scores, labels)
        curve = reliability_curve(cal_scores, labels, n_bins=10)
        curve_path = REPORT_DIR / f"{tool}_reliability.json"
        curve_path.write_text(json.dumps(curve, indent=2), encoding="utf-8")
        entry["reliability_curve"] = str(curve_path.relative_to(ROOT)).replace("\\", "/")
        try:
            _write_reliability_png(curve, REPORT_DIR / f"{tool}_reliability.png", tool)
            entry["reliability_png"] = str(
                (REPORT_DIR / f"{tool}_reliability.png").relative_to(ROOT)
            ).replace("\\", "/")
        except Exception as exc:
            print(f"  (reliability plot skipped: {exc})")

        neg = sorted(s for s, y in zip(cal_scores, labels) if y == 0)
        if neg:
            idx = max(0, int(np.ceil(0.95 * len(neg))) - 1)
            entry["threshold_fpr5"] = float(neg[idx])
        tools_cfg[tool] = entry
        print(f"  -> {entry}")

    fitted_on = (
        f"eval/manifests/{MANIFESTS[args.task].name}"
        f"#dev"
        + (f"#{args.source}" if args.source else "")
    )
    existing: Dict[str, Any] = {}
    if OUT_YAML.exists():
        existing = yaml.safe_load(OUT_YAML.read_text(encoding="utf-8")) or {}
    merged_tools = dict(existing.get("tools") or {})
    merged_tools.update(tools_cfg)
    # Strip any calibrated mapping that still has EER > max_eer
    for name, cfg in list(merged_tools.items()):
        eer = cfg.get("eer_at_fit")
        if eer is not None and float(eer) > args.max_eer and cfg.get("calibrated") is not False:
            merged_tools[name] = {
                "method": "identity",
                "calibrated": False,
                "eer_at_fit": eer,
                "uniq_at_fit": cfg.get("uniq_at_fit"),
                "n": cfg.get("n"),
                "reason": f"EER {float(eer):.3f} > {args.max_eer} — stripped",
            }

    fitted_list = list(existing.get("fitted_on_list") or [])
    if isinstance(existing.get("fitted_on"), str):
        fitted_list.append(existing["fitted_on"])
    fitted_list.append(fitted_on)
    seen: set[str] = set()
    fitted_list = [x for x in fitted_list if not (x in seen or seen.add(x))]

    payload = {
        "version": date.today().isoformat(),
        "fitted_on": fitted_on,
        "fitted_on_list": fitted_list,
        "note": "Gate-first. No entry with EER>0.35 may have calibrated:true.",
        "tools": merged_tools,
    }

    if args.dry_run:
        print(yaml.safe_dump(payload, allow_unicode=True, sort_keys=False))
        return

    OUT_YAML.write_text(yaml.safe_dump(payload, allow_unicode=True, sort_keys=False), encoding="utf-8")
    print(f"wrote {OUT_YAML}")


def _write_reliability_png(curve: Dict[str, Any], path: Path, tool: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(4, 4))
    ax.plot([0, 1], [0, 1], "--", color="#888", label="perfect")
    if curve["confidence"]:
        ax.plot(curve["confidence"], curve["accuracy"], "o-", label=tool)
    ax.set_xlabel("mean predicted probability")
    ax.set_ylabel("fraction positive")
    ax.set_title(f"Reliability — {tool}")
    ax.legend(loc="best")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    main()
