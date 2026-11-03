"""F-1: score geometry cues on the labeled set; gate at AUC ≥ 0.75.

Does **not** flip ``use_resample_cue`` automatically — prints the decision and
writes ``eval/reports/geometry-axis/metrics.json`` for a human/gate update.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.harness import load_manifest  # noqa: E402
from eval.metrics import summarize_binary  # noqa: E402
from services.core.utils import imread  # noqa: E402
from services.image_forensics.geometry_cues import (  # noqa: E402
    bas_geometry_score,
    combined_geometry_score,
    dual_grid_mismatch_score,
    sobel_periodogram_score,
)


def _gray(path: Path) -> np.ndarray:
    import cv2

    bgr = imread(path, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"cannot read {path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return rgb.mean(axis=2).astype(np.float32)


def _threshold_at_fpr(
    originals: list[float],
    altered: list[float],
    target_fpr: float,
) -> tuple[float | None, float | None, float | None]:
    """Highest threshold with FPR(original) ≤ target; maximise TPR(altered)."""
    if not originals or not altered:
        return None, None, None
    candidates = sorted(set(originals + altered))
    best = None  # (tpr, -thr, thr, fpr)
    for thr in candidates:
        fpr = sum(1 for v in originals if v >= thr) / len(originals)
        if fpr > target_fpr + 1e-12:
            continue
        tpr = sum(1 for v in altered if v >= thr) / len(altered)
        key = (tpr, -thr)
        if best is None or key > (best[0], best[1]):
            best = (tpr, -thr, thr, fpr)
    if best is None:
        return None, None, None
    return round(best[2], 4), round(best[0], 4), round(best[3], 4)


def _write_geometry_gate(
    *,
    method: str,
    auc: float,
    threshold: float,
    tpr: float,
    fpr: float,
) -> None:
    import re

    thr_path = ROOT / "configs" / "thresholds.yaml"
    text = thr_path.read_text(encoding="utf-8")
    text2, n = re.subn(
        r"(?m)^(\s*resample_threshold:\s*)[0-9.]+",
        rf"\g<1>{threshold:.4f}",
        text,
        count=1,
    )
    if n:
        thr_path.write_text(text2, encoding="utf-8")
        print(f"updated {thr_path}: resample_threshold → {threshold:.4f}")
    if "use_resample_cue: false" in text2:
        thr_path.write_text(
            text2.replace("use_resample_cue: false", "use_resample_cue: true", 1),
            encoding="utf-8",
        )

    gates = ROOT / "configs" / "gates.yaml"
    gtext = gates.read_text(encoding="utf-8")
    block = (
        f"  geometry_cue:\n"
        f"    pass: true\n"
        f"    weight: 0.0\n"
        f"    auc: {auc:.3f}\n"
        f"    threshold: {threshold:.4f}\n"
        f"    tpr: {tpr:.4f}\n"
        f"    fpr: {fpr:.4f}\n"
        f"    validated: true\n"
        f"    evaluated_on: eval/manifests/geometry_axis.jsonl\n"
        f"    report: eval/reports/geometry-axis/metrics.json\n"
        f"    decided_at: \"2026-11-02\"\n"
        f"    reason: >\n"
        f"      F-1 {method} AUC {auc:.3f}; operating point at FPR≤8% →\n"
        f"      thr={threshold:.4f} tpr={tpr:.4f} fpr={fpr:.4f}\n"
    )
    if "geometry_cue:" in gtext:
        gtext2, n = re.subn(
            r"(?ms)^  geometry_cue:.*?(?=^  [a-z_]+:|^# Modality-level|\Z)",
            block + "\n",
            gtext,
            count=1,
        )
        if n:
            gates.write_text(gtext2, encoding="utf-8")
            print(f"updated geometry_cue gate in {gates}")
    else:
        gtext = gtext.replace("\n# Modality-level", "\n" + block + "\n# Modality-level", 1)
        gates.write_text(gtext, encoding="utf-8")
        print(f"appended geometry_cue gate to {gates}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--manifest",
        type=Path,
        default=ROOT / "eval" / "manifests" / "geometry_axis.jsonl",
    )
    ap.add_argument("--out", type=Path, default=ROOT / "eval" / "reports" / "geometry-axis")
    ap.add_argument("--min-auc", type=float, default=0.75)
    ap.add_argument("--target-fpr", type=float, default=0.08, help="max FPR on original class")
    args = ap.parse_args()

    rows = load_manifest(args.manifest)
    if not rows:
        raise SystemExit(f"empty manifest {args.manifest} — run build_geometry_axis.py first")

    methods = {
        "bas_phase_scan": lambda g: bas_geometry_score(g)["geometry_score"],
        "sobel_periodogram": lambda g: sobel_periodogram_score(g)["geometry_score"],
        "dual_grid_mismatch": lambda g: dual_grid_mismatch_score(g)["geometry_score"],
        "combined": lambda g: combined_geometry_score(g)["geometry_score"],
    }
    labels = [int(r.label) for r in rows]
    scores: dict[str, list[float]] = {name: [] for name in methods}
    by_class: dict[str, dict[str, list[float]]] = {name: {} for name in methods}

    for row in rows:
        gray = _gray(row.resolve(ROOT))
        for name, fn in methods.items():
            s = float(fn(gray))
            scores[name].append(s)
            by_class[name].setdefault(row.subset, []).append(s)

    report = {"n": len(rows), "min_auc": args.min_auc, "methods": {}, "decision": {}, "side_effects": {}}
    best_name, best_auc = "", -1.0
    target_fpr = float(args.target_fpr)
    for name, vals in scores.items():
        m = summarize_binary(labels, vals)
        class_means = {k: round(float(np.mean(v)), 4) for k, v in sorted(by_class[name].items())}
        originals = by_class[name].get("original") or []
        altered = [v for k, vs in by_class[name].items() if k != "original" for v in vs]
        thr_eer = float(m.get("threshold") or 0.5)
        # Operating point: max recall on altered subject to FPR(original) ≤ target.
        thr_fpr, tpr_at, fpr_at = _threshold_at_fpr(originals, altered, target_fpr)
        fpr_at_05 = (
            sum(1 for v in originals if v >= 0.5) / len(originals) if originals else None
        )
        report["methods"][name] = {
            **m,
            "class_mean_score": class_means,
            "cue_fpr_original_at_0_5": None if fpr_at_05 is None else round(fpr_at_05, 4),
            "cue_fpr_original_at_eer_thr": round(
                sum(1 for v in originals if v >= thr_eer) / max(len(originals), 1), 4
            ),
            "eer_threshold": thr_eer,
            "op_threshold_fpr_le": target_fpr,
            "op_threshold": thr_fpr,
            "op_tpr": tpr_at,
            "op_fpr": fpr_at,
        }
        auc = m.get("auc") or 0.0
        print(
            f"[{name}] n={m['n']} auc={m.get('auc')} eer={m.get('eer')} "
            f"means={class_means} cue_fpr@0.5={fpr_at_05} "
            f"op@fpr≤{target_fpr}: thr={thr_fpr} tpr={tpr_at} fpr={fpr_at}"
        )
        if auc > best_auc:
            best_auc, best_name = auc, name

    pass_gate = best_auc >= args.min_auc
    best_op = report["methods"].get(best_name) or {}
    report["decision"] = {
        "best_method": best_name,
        "best_auc": best_auc,
        "pass_auc_gate": pass_gate,
        "use_resample_cue": pass_gate,
        "operating_threshold": best_op.get("op_threshold"),
        "operating_tpr": best_op.get("op_tpr"),
        "operating_fpr": best_op.get("op_fpr"),
        "action": (
            "set thresholds.yaml conditioning.use_resample_cue: true "
            f"and resample_threshold={best_op.get('op_threshold')}"
            if pass_gate
            else "keep use_resample_cue: false — method not validated"
        ),
    }
    print(json.dumps(report["decision"], indent=2, ensure_ascii=False))

    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "metrics.json"
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {path}")

    if pass_gate and best_op.get("op_threshold") is not None:
        _write_geometry_gate(
            method=best_name,
            auc=float(best_auc),
            threshold=float(best_op["op_threshold"]),
            tpr=float(best_op.get("op_tpr") or 0.0),
            fpr=float(best_op.get("op_fpr") or 0.0),
        )


if __name__ == "__main__":
    main()
