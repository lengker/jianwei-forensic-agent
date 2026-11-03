"""Fail CI when an e2e report misses the product acceptance bars.

Reads ``eval/acceptance.yaml`` and one or more e2e report dirs / runs.jsonl /
metrics.json files. Exit 1 on any hard miss (same spirit as
``alarm_mean_factor_too_high``).

Image bars may be flat (legacy) or nested by CASIA category
(``splice`` / ``copy_move``). Category is taken from the filename prefix via
``eval_per_category.category_of``.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from eval.verdict_metrics import (  # noqa: E402
    filter_runs,
    hard_verdict_table,
    load_runs,
)
from eval_per_category import category_of  # noqa: E402
from services.orchestrator.evidence_fusion import (  # noqa: E402
    decide_verdict,
    estimate_sensitivity,
)

CATEGORY_KEYS = ("splice", "copy_move")


def _load_acceptance(path: Path) -> Dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def _band_from_acceptance(acc: Dict[str, Any], key: str = "image") -> tuple:
    cfg = acc.get("decision_band", [0.4, 0.6])
    if isinstance(cfg, dict):
        pair = cfg.get(key) or cfg.get("default") or cfg.get("image") or [0.4, 0.6]
    else:
        pair = cfg
    return float(pair[0]), float(pair[1])


def _band_for_row(acc: Dict[str, Any], row: Dict[str, Any]) -> tuple:
    source = str(row.get("source") or "")
    if "genimage" in source or source.startswith("aigc"):
        return _band_from_acceptance(acc, "aigc")
    return _band_from_acceptance(acc, "image")


def _container_from_path(path: str) -> str:
    ext = Path(str(path)).suffix.lower().lstrip(".")
    return {
        "jpg": "JPEG",
        "jpeg": "JPEG",
        "tif": "TIFF",
        "tiff": "TIFF",
        "png": "PNG",
        "bmp": "BMP",
    }.get(ext, ext.upper())


def _quality_profile(row: Dict[str, Any]) -> Dict[str, Any]:
    profile: Dict[str, Any] = {
        "quality_estimate": float(row.get("quality_estimate") or -1),
        "container_format": _container_from_path(str(row.get("path") or "")),
    }
    if row.get("encode_generations") is not None:
        profile["encode_generations"] = row.get("encode_generations")
    conditions = row.get("conditions") or {}
    if isinstance(conditions, dict):
        if conditions.get("quality_estimate") is not None:
            profile["quality_estimate"] = float(conditions["quality_estimate"])
        if conditions.get("encode_generations") is not None:
            profile["encode_generations"] = conditions["encode_generations"]
        if conditions.get("container_format"):
            profile["container_format"] = str(conditions["container_format"]).upper()
    return profile


def _rescore_rows(
    rows: List[Dict[str, Any]],
    *,
    acc: Dict[str, Any],
    conf_floor: float,
    thresholds: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """Rescore via the unique ``decide_verdict`` entry (band + sensitivity)."""
    out: List[Dict[str, Any]] = []
    for r in rows:
        if "authenticity" not in r:
            out.append(r)
            continue
        band = _band_for_row(acc, r)
        # Image channel gets sensitivity; AIGC stays band-only.
        source = str(r.get("source") or "")
        sens = None
        if "genimage" not in source and not source.startswith("aigc"):
            sens = estimate_sensitivity(_quality_profile(r), {"image"}, thresholds)
        verdict, _ = decide_verdict(
            float(r["authenticity"]),
            float(r.get("coverage", 1.0)),
            float(r.get("confidence", 1.0)),
            int(r.get("n_usable", 2)),
            band=band,
            conf_floor=conf_floor,
            min_usable=2,
            sensitivity=sens,
        )
        out.append({**r, "verdict": verdict})
    return out


def _is_category_tree(bars: Dict[str, Any]) -> bool:
    return any(k in bars for k in CATEGORY_KEYS)


def _check_table(
    table: Dict[str, Any],
    *,
    prefix: str,
    bars: Dict[str, Any],
    n_min_authentic: int,
    inconclusive: Optional[float] = None,
) -> List[str]:
    errors: List[str] = []
    soft = bool(bars.get("soft"))
    observational = bool(
        bars.get("observational") or bars.get("observe_only") or bars.get("supported") is False
    )

    def _fail(msg: str) -> None:
        if observational:
            print(f"  observe (非承诺项): {msg}")
        elif soft:
            print(f"  warn (soft): {msg}")
        else:
            errors.append(msg)

    if bars.get("supported") is False and not bars.get("hard_tpr_min"):
        # Explicit out-of-scope category: only observe FA if present.
        fa = table["hard_false_accuse"]
        if fa is not None and "hard_false_accuse" in bars and fa > float(bars["hard_false_accuse"]):
            _fail(
                f"{prefix}: hard_false_accuse={fa:.4f} > {bars['hard_false_accuse']}"
                f" (ci95={table['hard_false_accuse_ci95']})"
            )
        print(f"  observe: {prefix} supported=false (copy_move×重编码等)")
        return errors

    if table["n_authentic"] < n_min_authentic:
        _fail(
            f"{prefix}: n_authentic={table['n_authentic']} < {n_min_authentic} "
            f"(CI not trustworthy for ≤1% claims)"
        )
    fa = table["hard_false_accuse"]
    if fa is not None and "hard_false_accuse" in bars and fa > float(bars["hard_false_accuse"]):
        _fail(
            f"{prefix}: hard_false_accuse={fa:.4f} > {bars['hard_false_accuse']}"
            f" (ci95={table['hard_false_accuse_ci95']})"
        )
    tpr = table["hard_tpr"]
    if tpr is not None and "hard_tpr_min" in bars and tpr < float(bars["hard_tpr_min"]):
        _fail(f"{prefix}: hard_tpr={tpr:.4f} < {bars['hard_tpr_min']}")
    miss = table["hard_miss"]
    if miss is not None and "hard_miss_max" in bars and miss > float(bars["hard_miss_max"]):
        _fail(f"{prefix}: hard_miss(manip→genuine)={miss:.4f} > {bars['hard_miss_max']}")
    inc = inconclusive if inconclusive is not None else table["inconclusive_rate"]
    if "inconclusive_max" in bars and inc is not None and inc > float(bars["inconclusive_max"]):
        _fail(f"{prefix}: inconclusive={inc:.4f} > {bars['inconclusive_max']}")
    return errors


def _check_subset(
    rows: List[Dict[str, Any]],
    *,
    source: str,
    subset: str,
    bars: Dict[str, Any],
    n_min_authentic: int,
) -> List[str]:
    subset_rows = filter_runs(rows, source=source, subset=subset)
    if not subset_rows:
        return [f"{source}/{subset}: no rows"]
    if not _is_category_tree(bars):
        table = hard_verdict_table(subset_rows)
        return _check_table(
            table,
            prefix=f"{source}/{subset}",
            bars=bars,
            n_min_authentic=n_min_authentic,
        )

    errors: List[str] = []
    authentic = [r for r in subset_rows if int(r.get("label", -1)) == 0]
    for cat in CATEGORY_KEYS:
        cat_bars = bars.get(cat) or {}
        if not cat_bars:
            continue
        positives = [
            r
            for r in subset_rows
            if int(r.get("label", -1)) == 1 and category_of(r) == cat
        ]
        if not positives:
            errors.append(f"{source}/{subset}/{cat}: no positive rows")
            continue
        cohort = authentic + positives
        table = hard_verdict_table(cohort)
        hard_inc = sum(1 for r in positives if str(r.get("verdict")) == "inconclusive") / len(
            positives
        )
        errors.extend(
            _check_table(
                table,
                prefix=f"{source}/{subset}/{cat}",
                bars=cat_bars,
                n_min_authentic=n_min_authentic,
                inconclusive=hard_inc,
            )
        )
    return errors


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--acceptance",
        type=Path,
        default=ROOT / "eval" / "acceptance.yaml",
    )
    ap.add_argument(
        "--runs",
        nargs="+",
        type=Path,
        required=True,
        help="runs.jsonl / metrics.json / report dirs",
    )
    ap.add_argument(
        "--require-subsets",
        default="casia2:clean,casia2:jpeg_q50",
        help="comma source:subset pairs that must be present",
    )
    args = ap.parse_args()

    if not args.acceptance.exists():
        print(f"missing {args.acceptance}")
        raise SystemExit(2)

    acc = _load_acceptance(args.acceptance)
    n_min = int(acc.get("n_min_authentic", 300))

    paths: List[Path] = []
    for raw in args.runs:
        p = Path(raw)
        if p.is_dir():
            if (p / "runs.jsonl").exists():
                paths.append(p / "runs.jsonl")
            elif (p / "metrics.json").exists():
                paths.append(p / "metrics.json")
        else:
            paths.append(p)

    rows = load_runs(paths)
    conf_floor = float(acc.get("decisive_confidence", 0.30))
    image_band = _band_from_acceptance(acc, "image")
    aigc_band = _band_from_acceptance(acc, "aigc")
    # Live thresholds.yaml so sensitivity numbers match fuse().
    thr_path = ROOT / "configs" / "thresholds.yaml"
    thresholds = yaml.safe_load(thr_path.read_text(encoding="utf-8")) if thr_path.exists() else {}
    rows = _rescore_rows(rows, acc=acc, conf_floor=conf_floor, thresholds=thresholds)
    print(
        f"loaded {len(rows)} runs from {len(paths)} files; "
        f"rescored image={list(image_band)} aigc={list(aigc_band)} "
        f"conf_floor={conf_floor}"
    )

    errors: List[str] = []
    image_bars = acc.get("image") or {}
    mapping = {
        "clean": ("casia2", "clean", image_bars.get("clean") or {}),
        "jpeg_q50": ("casia2", "jpeg_q50", image_bars.get("jpeg_q50") or {}),
        "columbia": ("columbia", "clean", image_bars.get("columbia") or {}),
    }
    required = set()
    for item in args.require_subsets.split(","):
        item = item.strip()
        if not item:
            continue
        src, subset = item.split(":", 1)
        required.add((src, subset))

    for key, (source, subset, bars) in mapping.items():
        if not bars:
            continue
        present = bool(filter_runs(rows, source=source, subset=subset))
        is_required = (source, subset) in required
        if not present:
            if is_required:
                errors.append(f"{source}/{subset}: no rows (required)")
            continue
        errors.extend(
            _check_subset(
                rows,
                source=source,
                subset=subset,
                bars=bars,
                n_min_authentic=n_min if is_required else min(n_min, 50),
            )
        )

    aigc_bars = (acc.get("aigc") or {}).get("genimage") or {}
    if aigc_bars and filter_runs(rows, source="genimage_tiny", subset="clean"):
        errors.extend(
            _check_subset(
                rows,
                source="genimage_tiny",
                subset="clean",
                bars=aigc_bars,
                n_min_authentic=min(n_min, 100),
            )
        )

    if errors:
        print("ACCEPTANCE FAILED:")
        for e in errors:
            print(f"  - {e}")
        raise SystemExit(1)
    print("acceptance OK")


if __name__ == "__main__":
    main()
