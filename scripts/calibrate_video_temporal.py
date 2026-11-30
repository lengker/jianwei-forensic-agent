"""Calibrate and gate `video_temporal` strictly on `video_deepfake#dev`."""
from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from eval.calibrate import clear_caches  # noqa: E402
from eval.harness import load_manifest  # noqa: E402
from scripts.run_turbo_polish_and_full_eval import (  # noqa: E402
    CAL_YAML,
    GATES_YAML,
    THR_YAML,
    _fast_payload,
    _fit_cal,
)
from services.core.config import reload_settings  # noqa: E402
from services.core.registry import get_adapter  # noqa: E402


def main() -> None:
    dev_rows = load_manifest(ROOT / "eval" / "manifests" / "video_deepfake.jsonl", split="dev")
    ad = get_adapter("video_temporal")
    ad.load_model()
    recs = []
    for r in dev_rows:
        p = r.resolve()
        res = ad.run(_fast_payload(r, p))
        recs.append({"label": int(r.label), "score": float(res.fake_score), "status": res.status})

    gate, cal, thr = _fit_cal("video_temporal", recs, min_iso=120, fpr_target=0.05)
    passed = bool(gate["pass"])
    weight = 0.75 if passed else 0.0

    gates_doc = yaml.safe_load(GATES_YAML.read_text(encoding="utf-8"))
    cal_doc = yaml.safe_load(CAL_YAML.read_text(encoding="utf-8"))
    thr_doc = yaml.safe_load(THR_YAML.read_text(encoding="utf-8"))
    models_doc = yaml.safe_load((ROOT / "configs" / "models.yaml").read_text(encoding="utf-8"))

    gates_doc["tools"]["video_temporal"] = {
        "pass": passed,
        "weight": weight,
        "eer": gate["eer"],
        "auc": gate["auc"],
        "n": gate["n"],
        "uniq": gate["uniq"],
        "uniq_ratio": gate["uniq_ratio"],
        "validated": True,
        "provenance": "self-trained:celeb_df_v2_train_disjoint",
        "evaluated_on": "eval/manifests/video_deepfake.jsonl#dev#celeb_df_v2",
        "decided_at": str(date.today()),
        "reason": f"Celeb-DF-v2 dev AUC {gate['auc']:.3f} / EER {gate['eer']:.3f} — temporal face-ROI BiGRU complement",
    }
    models_doc["models"]["video_temporal"]["weight"] = weight
    if passed:
        cal_doc["tools"]["video_temporal"] = cal
        thr_doc["tool_thresholds"]["video_temporal"] = thr

    GATES_YAML.write_text(yaml.safe_dump(gates_doc, allow_unicode=True, sort_keys=False), encoding="utf-8")
    (ROOT / "configs" / "models.yaml").write_text(yaml.safe_dump(models_doc, allow_unicode=True, sort_keys=False), encoding="utf-8")
    CAL_YAML.write_text(yaml.safe_dump(cal_doc, allow_unicode=True, sort_keys=False), encoding="utf-8")
    THR_YAML.write_text(yaml.safe_dump(thr_doc, allow_unicode=True, sort_keys=False), encoding="utf-8")
    clear_caches()
    reload_settings()
    print("video_temporal dev calibration:", json.dumps(gate, ensure_ascii=False))


if __name__ == "__main__":
    main()
