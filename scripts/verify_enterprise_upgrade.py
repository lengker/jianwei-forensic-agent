"""Verify Enterprise & Low-Memory Upgrades:
1. Video Dual-Native Fusion (`deepfakebench` + `video_temporal`) on `Celeb-DF-v2#test` (n=100).
2. Enterprise Triage Policy Comparison (`forensic_strict` vs `enterprise_balanced` vs `enterprise_auto`)
   on saved v2 test cohorts (`casia2-clean`, `genimage-clean`, `audio-spoof-test`, `video-deepfake-test`).
3. Live Low-Memory Streaming Benchmark (`analysis_mode="auto"`, `resource_profile="low_memory"`)
   on clean, tampered, and AIGC samples with RAM/VRAM telemetry.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import psutil

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from eval.calibrate import clear_caches  # noqa: E402
from eval.harness import load_manifest  # noqa: E402
from eval.metrics import summarize_binary  # noqa: E402
from eval.verdict_metrics import hard_verdict_table, load_runs  # noqa: E402
from schemas.forensic_result import ToolResult  # noqa: E402
from scripts.run_turbo_polish_and_full_eval import _fast_payload  # noqa: E402
from services.core.config import get_settings, reload_settings  # noqa: E402
from services.core.memory_manager import get_memory_manager  # noqa: E402
from services.core.registry import get_adapter  # noqa: E402
from services.core.utils import clamp  # noqa: E402
from services.media.media_inspector import read_metadata  # noqa: E402
from services.orchestrator.evidence_fusion import decide_verdict, estimate_sensitivity, fuse  # noqa: E402
from services.orchestrator.forensic_agent import ForensicAgent  # noqa: E402


def _eval_video_dual_native() -> Dict[str, Any]:
    print("[1/3] Evaluating Video Dual-Native Fusion (deepfakebench + video_temporal) on Celeb-DF-v2#test (n=100)...")
    vid_test = load_manifest(ROOT / "eval" / "manifests" / "video_deepfake.jsonl", split="test")
    vid_tools = ["deepfakebench", "video_temporal"]
    for t in vid_tools:
        get_adapter(t).load_model()

    strict_rows: List[Dict[str, Any]] = []
    ent_rows: List[Dict[str, Any]] = []
    agreements: List[float] = []
    for idx, row in enumerate(vid_test):
        p = row.resolve()
        pl = _fast_payload(row, p)
        res_l = [get_adapter(t).run(pl) for t in vid_tools]
        f_strict = fuse(res_l, planned=vid_tools, decision_policy="forensic_strict")
        f_ent = fuse(res_l, planned=vid_tools, decision_policy="enterprise_balanced")
        if f_strict.agreement is not None:
            agreements.append(float(f_strict.agreement))
        strict_rows.append({
            "label": int(row.label),
            "verdict": f_strict.verdict,
            "score": clamp(1.0 - float(f_strict.authenticity_score)),
        })
        ent_rows.append({
            "label": int(row.label),
            "verdict": f_ent.verdict,
            "score": clamp(1.0 - float(f_ent.authenticity_score)),
        })

    # Reclaim video weights before low-memory image test
    get_memory_manager().unload_all()

    sm_s = summarize_binary([r["label"] for r in strict_rows], [r["score"] for r in strict_rows])
    vt_s = hard_verdict_table(strict_rows)
    sm_e = summarize_binary([r["label"] for r in ent_rows], [r["score"] for r in ent_rows])
    vt_e = hard_verdict_table(ent_rows)
    out = {
        "n": len(strict_rows),
        "tools": vid_tools,
        "mean_agreement": round(float(sum(agreements) / max(1, len(agreements))), 4),
        "forensic_strict": {
            "auc": round(float(sm_s.get("auc") or 0.0), 4),
            "eer": round(float(sm_s.get("eer") or 0.0), 4),
            "hard_tpr": round(float(vt_s["hard_tpr"] or 0.0), 4),
            "hard_tnr": round(float(vt_s["hard_tnr"] or 0.0), 4),
            "hard_fa": round(float(vt_s["hard_false_accuse"] or 0.0), 4),
            "inconclusive_rate": round(float(vt_s["inconclusive_rate"] or 0.0), 4),
        },
        "enterprise_balanced": {
            "auc": round(float(sm_e.get("auc") or 0.0), 4),
            "eer": round(float(sm_e.get("eer") or 0.0), 4),
            "hard_tpr": round(float(vt_e["hard_tpr"] or 0.0), 4),
            "hard_tnr": round(float(vt_e["hard_tnr"] or 0.0), 4),
            "hard_fa": round(float(vt_e["hard_false_accuse"] or 0.0), 4),
            "inconclusive_rate": round(float(vt_e["inconclusive_rate"] or 0.0), 4),
        },
    }
    print("  -> Video Dual-Native:", json.dumps(out, ensure_ascii=False))
    return out


def _rescore_policy_table(rows: List[Dict[str, Any]], bucket: str, policy_name: str) -> Dict[str, Any]:
    thr = get_settings().thresholds or {}
    preset = (thr.get("decision_policy_presets") or {})[policy_name]
    band_key = {"image": "image_band", "aigc": "aigc_band", "audio": "audio_band"}[bucket]
    band = (float(preset[band_key][0]), float(preset[band_key][1]))

    rescored = []
    for r in rows:
        auth = float(r["authenticity"])
        sens = None
        if bucket == "image":
            sens = estimate_sensitivity(
                {"quality_estimate": float(r.get("quality_estimate") or -1.0), "container_format": "JPEG"},
                {"image"},
                thr,
            )
            if sens and preset.get("min_tpr_for_genuine") is not None:
                sens = {**sens, "min_tpr_for_genuine": float(preset["min_tpr_for_genuine"])}
        verdict, _ = decide_verdict(
            auth,
            float(r.get("coverage", 1.0)),
            float(r.get("confidence", 1.0)),
            int(r.get("n_usable", 2)),
            band=band,
            conf_floor=0.30,
            min_usable=2,
            sensitivity=sens,
        )
        if preset.get("allow_reencoded_high_conf_genuine") and auth >= float(preset.get("reencoded_genuine_min_auth", 0.78)):
            q_est = float(r.get("quality_estimate") or -1.0)
            if q_est <= 0 or q_est >= float(preset.get("reencoded_genuine_min_quality", 58.0)):
                verdict = "genuine"
        rescored.append({**r, "verdict": verdict})
    vt = hard_verdict_table(rescored)
    auto_decided = 1.0 - float(vt["inconclusive_rate"] or 0.0)
    return {
        "hard_tpr": round(float(vt["hard_tpr"] or 0.0), 4),
        "hard_tnr": round(float(vt["hard_tnr"] or 0.0), 4),
        "hard_fa": round(float(vt["hard_false_accuse"] or 0.0), 4),
        "inconclusive_rate": round(float(vt["inconclusive_rate"] or 0.0), 4),
        "auto_decision_rate": round(auto_decided, 4),
    }


def _eval_enterprise_triage_rates() -> Dict[str, Any]:
    print("\n[2/3] Comparing Triage Automation Rate across Policies (strict vs enterprise_balanced vs enterprise_auto)...")
    base = ROOT / "eval" / "reports" / "v2-2026-11-21"
    cohorts = {
        "casia2_clean": ("image", load_runs([base / "casia2-clean" / "runs.jsonl"])),
        "genimage_clean": ("aigc", load_runs([base / "genimage-clean" / "runs.jsonl"])),
        "audio_spoof": ("audio", load_runs([base / "audio-spoof-test" / "runs.jsonl"])),
    }
    summary: Dict[str, Any] = {}
    for c_name, (bucket, rows) in cohorts.items():
        summary[c_name] = {
            pol: _rescore_policy_table(rows, bucket, pol)
            for pol in ("forensic_strict", "enterprise_balanced", "enterprise_auto")
        }
    print("  -> Triage comparison:", json.dumps(summary, ensure_ascii=False))
    return summary


def _eval_low_memory_auto_cascade() -> Dict[str, Any]:
    print("\n[3/3] Benchmarking Low-Memory Streaming + Auto Cascade on Real Samples...")
    os.environ["LLM_API_KEY"] = ""
    get_settings().llm_api_key = ""
    mgr = get_memory_manager()
    mgr.set_profile("low_memory")
    proc = psutil.Process(os.getpid())

    samples = [
        ("clean_photo", ROOT / "apps" / "web" / "public" / "samples" / "sample_photo.jpg"),
        ("tampered_splice", ROOT / "apps" / "web" / "public" / "samples" / "sample_tampered.jpg"),
        ("aigc_synth", ROOT / "apps" / "web" / "public" / "samples" / "sample_aigc.png"),
    ]
    runs = []
    for idx, (tag, p) in enumerate(samples):
        meta = read_metadata(p)
        meta.extra["analysis_mode"] = "auto"
        meta.extra["decision_policy"] = "enterprise_balanced"
        t0 = time.perf_counter()
        res = ForensicAgent(f"ent-lowmem-{idx}", meta, p).run()
        dt = round(time.perf_counter() - t0, 3)
        rss_mb = round(proc.memory_info().rss / (1024 * 1024), 1)
        snap = mgr.snapshot()
        runs.append({
            "sample": tag,
            "elapsed_sec": dt,
            "verdict": res.fusion.verdict,
            "authenticity": res.fusion.authenticity_score,
            "enterprise_triage": (res.fusion.quality_profile or {}).get("enterprise_triage"),
            "native_tools_used": [t.tool for t in res.tool_results if t.backend == "native" and t.status == "ok"],
            "heuristic_degraded_count": sum(1 for t in res.tool_results if t.backend == "heuristic" and t.role != "conditioning" and get_settings().model(t.tool).backend == "native"),
            "process_rss_mb": rss_mb,
            "resident_after": snap["resident_models"],
        })
    mgr.set_profile("auto")
    print("  -> Low-memory Auto Cascade:", json.dumps(runs, ensure_ascii=False))
    return {"runs": runs}


def main() -> None:
    clear_caches()
    reload_settings()
    vid = _eval_video_dual_native()
    triage = _eval_enterprise_triage_rates()
    lowmem = _eval_low_memory_auto_cascade()

    out = {"video_dual_native": vid, "enterprise_triage_policies": triage, "low_memory_auto_cascade": lowmem}
    out_p = ROOT / "eval" / "reports" / "v2-2026-11-21" / "enterprise_upgrade_report.json"
    out_p.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved -> {out_p}")


if __name__ == "__main__":
    main()
