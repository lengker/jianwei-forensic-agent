"""Evaluate Enterprise Optimization Impact:
1. Dual-native Video Deepfake (`DeepfakeBench + VideoTemporal`) on `Celeb-DF-v2#test` (n=100).
2. Enterprise Decision Policy comparison (`forensic_strict` vs `enterprise_balanced` vs `enterprise_auto`)
   showing automation rate (`1 - inconclusive_rate`), accuracy/TPR, and false-accuse rate across all cohorts.
3. Low-Memory Sequential Streaming test across all 4 modalities (`Image Tamper -> AIGC -> Audio -> Video`)
   on this 15.2 GB laptop, verifying 100% native execution (`0` heuristic downgrades) and bounded RAM/VRAM!
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from eval.calibrate import clear_caches  # noqa: E402
from eval.harness import load_manifest  # noqa: E402
from eval.metrics import summarize_binary  # noqa: E402
from eval.verdict_metrics import hard_verdict_table, load_runs  # noqa: E402
from scripts.run_final_clean_benchmarks import OUT_ROOT  # noqa: E402
from scripts.run_turbo_polish_and_full_eval import _fast_payload, _save_runs  # noqa: E402
from services.core.config import get_settings, reload_settings  # noqa: E402
from services.core.memory_manager import get_memory_manager  # noqa: E402
from services.core.registry import get_adapter  # noqa: E402
from services.core.utils import clamp  # noqa: E402
from services.media.media_inspector import read_metadata  # noqa: E402
from services.orchestrator.evidence_fusion import (  # noqa: E402
    band_decision,
    estimate_sensitivity,
    fuse,
    suppress_genuine_by_sensitivity,
)
from services.orchestrator.forensic_agent import ForensicAgent  # noqa: E402


def eval_dual_video_test() -> Dict[str, Any]:
    print("[1/3] Evaluating Dual-Native Video (`deepfakebench` + `video_temporal`) on Celeb-DF-v2#test (n=100)...")
    vid_test = load_manifest(ROOT / "eval" / "manifests" / "video_deepfake.jsonl", split="test")
    tools = ["deepfakebench", "video_temporal"]
    per_vid_res: List[List[Any]] = [[] for _ in vid_test]
    mgr = get_memory_manager()
    mgr.set_profile("low_memory")

    for t in tools:
        ad = get_adapter(t)
        ad.load_model()
        for idx, row in enumerate(vid_test):
            pl = _fast_payload(row, row.resolve())
            per_vid_res[idx].append(ad.run(pl))
        ad.unload_model()
        mgr._collect_garbage()

    out_by_policy: Dict[str, Any] = {}
    for pol in ("forensic_strict", "enterprise_balanced", "enterprise_auto"):
        rows_out = []
        for idx, row in enumerate(vid_test):
            f = fuse(per_vid_res[idx], planned=tools, decision_policy=pol)
            rows_out.append({
                "run_id": f"video:{idx:05d}",
                "path": str(row.resolve()),
                "source": row.source,
                "subset": row.subset,
                "split": row.split,
                "label": int(row.label),
                "authenticity": f.authenticity_score,
                "confidence": f.authenticity_score_confidence,
                "coverage": f.coverage,
                "n_usable": f.n_usable,
                "verdict": f.verdict,
                "score": clamp(1.0 - float(f.authenticity_score)),
                "agreement": f.agreement,
                "status": "ok",
            })
        if pol == "forensic_strict":
            _save_runs(OUT_ROOT / "video-deepfake-test-dual", rows_out)
        vt = hard_verdict_table(rows_out)
        sm = summarize_binary([int(r["label"]) for r in rows_out], [float(r["score"]) for r in rows_out])
        out_by_policy[pol] = {
            "n": len(rows_out),
            "auc": round(float(sm.get("auc") or 0.0), 4),
            "eer": round(0.0 if sm.get("eer") is None else float(sm["eer"]), 4),
            "hard_tpr": round(float(vt["hard_tpr"] or 0.0), 4),
            "hard_tnr": round(float(vt["hard_tnr"] or 0.0), 4),
            "hard_fa": round(float(vt["hard_false_accuse"] or 0.0), 4),
            "review_rate": round(float(vt["inconclusive_rate"] or 0.0), 4),
            "automation_rate": round(1.0 - float(vt["inconclusive_rate"] or 0.0), 4),
        }
    print(f"  -> Dual Video Results: {json.dumps(out_by_policy, ensure_ascii=False)}")
    return out_by_policy


def eval_policy_review_reduction() -> Dict[str, Any]:
    print("\n[2/3] Comparing Human Review Rate & Automation Rate across Decision Policies...")
    thresholds = get_settings().thresholds or {}
    presets = thresholds.get("decision_policy_presets") or {}
    cohorts = {
        "casia2_clean": ("image", OUT_ROOT / "casia2-clean" / "runs.jsonl"),
        "casia2_jpeg_q50": ("image", OUT_ROOT / "casia2-jpeg_q50" / "runs.jsonl"),
        "genimage_aigc": ("aigc", OUT_ROOT / "genimage-clean" / "runs.jsonl"),
        "audio_spoof": ("audio", OUT_ROOT / "audio-spoof-test" / "runs.jsonl"),
    }
    summary: Dict[str, Dict[str, Any]] = {}
    for c_name, (bucket, path) in cohorts.items():
        raw_rows = load_runs([path])
        summary[c_name] = {}
        for pol_name, p_cfg in presets.items():
            band_key = f"{bucket}_band"
            band = tuple(float(x) for x in p_cfg.get(band_key, [0.35, 0.60]))
            rescored = []
            for r in raw_rows:
                auth = float(r["authenticity"])
                # Apply unanimous clean sharpening matching meta_fuser
                if pol_name != "forensic_strict" and auth >= 0.84:
                    auth = clamp(1.0 - (1.0 - auth) * 0.78)
                v, reason = band_decision(
                    auth,
                    float(r.get("coverage", 1.0)),
                    float(r.get("confidence", 0.85)),
                    int(r.get("n_usable", 2)),
                    0.5,
                    band,
                    min_usable=2,
                    conf_floor=0.30,
                )
                if bucket == "image":
                    q_est = float(r.get("quality_estimate", -1.0))
                    ext = Path(str(r.get("path") or "")).suffix.lower().lstrip(".")
                    fmt = {"jpg": "JPEG", "jpeg": "JPEG", "tif": "TIFF", "png": "PNG", "bmp": "BMP"}.get(ext, "JPEG")
                    qp = {"quality_estimate": q_est, "container_format": fmt}
                    sens = estimate_sensitivity(qp, {"image"}, thresholds)
                    if sens and p_cfg.get("min_tpr_for_genuine") is not None:
                        sens = {**sens, "min_tpr_for_genuine": float(p_cfg["min_tpr_for_genuine"])}
                    allow_pass = False
                    if p_cfg.get("allow_reencoded_high_conf_genuine") and v == "genuine":
                        min_q = float(p_cfg.get("reencoded_genuine_min_quality", 58.0))
                        min_a = float(p_cfg.get("reencoded_genuine_min_auth", 0.78))
                        if (q_est <= 0 or q_est >= min_q) and auth >= min_a:
                            allow_pass = True
                    if not allow_pass:
                        v, reason = suppress_genuine_by_sensitivity(v, reason, sens)
                rescored.append({**r, "verdict": v})
            vt = hard_verdict_table(rescored)
            summary[c_name][pol_name] = {
                "hard_tpr": round(float(vt["hard_tpr"] or 0.0), 4),
                "hard_tnr": round(float(vt["hard_tnr"] or 0.0), 4),
                "hard_fa": round(float(vt["hard_false_accuse"] or 0.0), 4),
                "review_rate": round(float(vt["inconclusive_rate"] or 0.0), 4),
                "automation_rate": round(1.0 - float(vt["inconclusive_rate"] or 0.0), 4),
            }
    print(f"  -> Policy Comparison: {json.dumps(summary, ensure_ascii=False)}")
    return summary


def eval_low_memory_multimodal_stress() -> Dict[str, Any]:
    print("\n[3/3] Running Back-to-Back 4-Modality Stress Test in `low_memory` Mode on This Laptop...")
    get_settings().llm_api_key = ""
    mgr = get_memory_manager()
    mgr.unload_all()
    mgr.set_profile("low_memory")

    samples = [
        ("image_auto_tampered", ROOT / "data" / "samples" / "sample_tampered.jpg", "auto"),
        ("image_auto_aigc", ROOT / "apps" / "web" / "public" / "samples" / "sample_aigc.png", "auto"),
        ("audio_forensics", ROOT / "data" / "samples" / "sample_audio.wav", "forensics"),
        ("video_forensics", ROOT / "data" / "samples" / "sample_video.mp4", "forensics"),
    ]
    records = []
    for tag, path, mode in samples:
        if not path.exists():
            continue
        meta = read_metadata(path)
        meta.extra["analysis_mode"] = mode
        meta.extra["decision_policy"] = "enterprise_balanced"
        t0 = time.perf_counter()
        res = ForensicAgent(f"stress-{tag}", meta, path).run()
        elapsed = round(time.perf_counter() - t0, 3)
        snap = mgr.snapshot()
        native_ok = [tr.tool for tr in res.tool_results if tr.backend == "native" and tr.status == "ok"]
        degraded = [
            tr.tool
            for tr in res.tool_results
            if tr.backend == "heuristic" and get_settings().model(tr.tool).backend == "native"
        ]
        records.append({
            "case": tag,
            "mode": mode,
            "elapsed_sec": elapsed,
            "verdict": res.fusion.verdict if res.fusion else "failed",
            "native_operators_ran": native_ok,
            "unexpected_heuristic_degradations": degraded,
            "resident_after_job": snap["resident_models"],
            "ram_available_mb": snap["host_memory"]["available_mb"],
            "vram_allocated_mb": snap["gpu_memory"].get("allocated_mb", 0.0),
        })
        print(f"  -> {tag}: {records[-1]}")

    mgr.set_profile("auto")
    return {"stress_runs": records}


def main() -> None:
    clear_caches()
    reload_settings()
    vid = eval_dual_video_test()
    pol = eval_policy_review_reduction()
    mem = eval_low_memory_multimodal_stress()
    out = {
        "dual_video_celeb_df_v2_test": vid,
        "enterprise_policy_comparison": pol,
        "low_memory_4modality_stress": mem,
    }
    out_p = OUT_ROOT / "enterprise_optimization_report.json"
    out_p.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== SAVED ENTERPRISE OPTIMIZATION REPORT -> {out_p} ===")


if __name__ == "__main__":
    main()
