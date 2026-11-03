"""Write eval/reports/per-category.json under the deployed decision path.

AUC / TPR@FA are config-free.

hard-* columns come from the **unique** entry
``services.orchestrator.evidence_fusion.decide_verdict``
(band → sensitivity suppression). A ``band_only`` view (sensitivity=None) is
kept so residual miss before suppression is visible — it must not be cited as
the product number.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from eval.verdict_metrics import filter_runs, load_runs  # noqa: E402
from eval_per_category import summarise, to_markdown  # noqa: E402
from services.orchestrator.evidence_fusion import (  # noqa: E402
    decide_verdict,
    estimate_sensitivity,
)

BAND = (0.31, 0.59)
CONF = 0.30
RUNS = {
    "clean": ROOT / "eval" / "reports" / "casia2-cond-e2e-clean" / "runs.jsonl",
    "jpeg_q50": ROOT / "eval" / "reports" / "casia2-cond-e2e-jpeg_q50-full" / "runs.jsonl",
}


def _thresholds() -> Dict[str, Any]:
    return yaml.safe_load((ROOT / "configs" / "thresholds.yaml").read_text(encoding="utf-8"))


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
    """Mirror the live quality_profile shape for ``estimate_sensitivity``."""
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
        # double_compression_score is diagnostic-only — deliberately not copied.
    # Lossless originals with *no* recoverable QT → calibrated band (runtime
    # LOSSLESS_CONTAINERS branch). Never wipe a known quality_estimate: older
    # jpeg_qNN builds still live in PNG containers after decode→re-encode.
    return profile


def rescore(
    rows: List[Dict[str, Any]],
    *,
    thresholds: Dict[str, Any] | None,
    with_sensitivity: bool,
) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for r in rows:
        if "authenticity" not in r:
            out.append(r)
            continue
        sens = None
        if with_sensitivity and thresholds is not None:
            sens = estimate_sensitivity(_quality_profile(r), {"image"}, thresholds)
        verdict, _ = decide_verdict(
            float(r["authenticity"]),
            float(r.get("coverage", 1.0)),
            float(r.get("confidence", 1.0)),
            int(r.get("n_usable", 2)),
            band=BAND,
            conf_floor=CONF,
            min_usable=2,
            sensitivity=sens,
        )
        out.append({**r, "verdict": verdict})
    return out


def _assert_q50_miss_zero(deployed: Dict[str, Any]) -> None:
    cats = deployed.get("categories") or {}
    leaks = {
        name: entry.get("hard_miss")
        for name, entry in cats.items()
        if (entry.get("hard_miss") or 0) > 1e-12
    }
    if leaks:
        raise SystemExit(
            f"BUG: q50 hard_miss must be 0 after decide_verdict(+sensitivity); got {leaks}"
        )


def main() -> None:
    thr = _thresholds()
    payload: Dict[str, Any] = {
        "band": list(BAND),
        "conf_floor": CONF,
        "decision_entry": "services.orchestrator.evidence_fusion.decide_verdict",
        "note": (
            "deployed = decide_verdict(band, sensitivity); "
            "band_only = decide_verdict(band, sensitivity=None)"
        ),
        "subsets": {},
    }
    for label, path in RUNS.items():
        rows = filter_runs(load_runs([path]), source="casia2", subset=label)
        band_only = summarise(rescore(rows, thresholds=None, with_sensitivity=False), [0.02, 0.05])
        deployed = summarise(rescore(rows, thresholds=thr, with_sensitivity=True), [0.02, 0.05])
        if label == "jpeg_q50":
            _assert_q50_miss_zero(deployed)
        payload["subsets"][label] = {
            "band_only": band_only,
            "deployed": deployed,
        }
        print(f"## {label}  (deployed via decide_verdict)")
        print(to_markdown(deployed, [0.02, 0.05]))
        if label == "jpeg_q50":
            print("  (band_only residual miss — absorbed by sensitivity:)")
            for name, entry in (band_only.get("categories") or {}).items():
                print(
                    f"    {name}: band_miss={entry.get('hard_miss')} "
                    f"→ deployed_miss={deployed['categories'][name].get('hard_miss')}"
                )
        print()
    dest = ROOT / "eval" / "reports" / "per-category.json"
    dest.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {dest}")


if __name__ == "__main__":
    main()
