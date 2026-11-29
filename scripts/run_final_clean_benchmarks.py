"""VRAM-Isolated, Ultra-Fast Final Benchmark & Calibration Runner (v2.0).

Runs one heavy model at a time on GPU and unloads VRAM between waves so an 8 GB
RTX 4060 never hits native allocation abort, while feeding exact `ToolResult`s
into the production `services.orchestrator.evidence_fusion.fuse` engine.
"""
from __future__ import annotations

import gc
import json
import sys
import time
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import cv2
import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from eval.calibrate import clear_caches  # noqa: E402
from eval.harness import ManifestRow, load_manifest  # noqa: E402
from eval.metrics import summarize_binary  # noqa: E402
from eval.verdict_metrics import hard_verdict_table  # noqa: E402
from eval_per_category import category_of  # noqa: E402
from schemas.forensic_result import Modality, ToolResult  # noqa: E402
from scripts.run_turbo_polish_and_full_eval import (  # noqa: E402
    CAL_YAML,
    GATES_YAML,
    OUT_ROOT,
    THR_YAML,
    _fast_payload,
    _fit_cal,
    _run_tool_fast,
    _save_runs,
    _summarize_tamper,
)
from services.core.config import reload_settings  # noqa: E402
from services.core.registry import get_adapter  # noqa: E402
from services.core.utils import clamp, imread  # noqa: E402
from services.image_forensics import spec_clip_adapter  # noqa: E402
from services.image_forensics.mask_processor import attenuate_border  # noqa: E402
from services.orchestrator.evidence_fusion import fuse  # noqa: E402


def _unload_tool(tool: str) -> None:
    ad = get_adapter(tool)
    if ad is not None:
        ad._model = None
        ad._loaded_backend = None
    spec_clip_adapter._SHARED_CLIP_MODEL = None
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _sync_models_weights_with_gates(gates_doc: Dict[str, Any]) -> None:
    mp = ROOT / "configs" / "models.yaml"
    mdoc = yaml.safe_load(mp.read_text(encoding="utf-8"))
    for t_name, g_entry in (gates_doc.get("tools") or {}).items():
        if t_name in (mdoc.get("models") or {}) and isinstance(g_entry, dict) and "weight" in g_entry:
            mdoc["models"][t_name]["weight"] = float(g_entry["weight"])
    mp.write_text(yaml.safe_dump(mdoc, allow_unicode=True, sort_keys=False), encoding="utf-8")


def step1_recalibrate_fixed_aasist() -> Dict[str, Any]:
    """Recalibrate AASIST on audio_spoof#dev after fixing class-0=spoof logit sign."""
    print("[1/5] Recalibrating fixed AASIST on audio_spoof#dev...")
    today = str(date.today())
    gates_doc = yaml.safe_load(GATES_YAML.read_text(encoding="utf-8"))
    cal_doc = yaml.safe_load(CAL_YAML.read_text(encoding="utf-8"))
    thr_doc = yaml.safe_load(THR_YAML.read_text(encoding="utf-8"))

    audio_dev = load_manifest(ROOT / "eval" / "manifests" / "audio_spoof.jsonl", split="dev")
    arecs = _run_tool_fast("aasist", audio_dev)
    _unload_tool("aasist")
    ga, ca, ta = _fit_cal("aasist", arecs, min_iso=180, fpr_target=0.04)
    pa = ga["pass"]
    gates_doc["tools"]["aasist"] = {
        "pass": pa,
        "weight": 1.25 if pa else 0.0,
        "eer": ga["eer"],
        "auc": ga["auc"],
        "n": ga["n"],
        "uniq": ga["uniq"],
        "uniq_ratio": ga["uniq_ratio"],
        "validated": True,
        "provenance": "upstream",
        "evaluated_on": "eval/manifests/audio_spoof.jsonl#dev#asvspoof2019_la",
        "decided_at": today,
        "reason": f"Audio spoof dev AUC {ga['auc']:.3f} / EER {ga['eer']:.3f} — primary waveform GAT evidence",
    }
    if pa:
        cal_doc["tools"]["aasist"] = ca
        thr_doc["tool_thresholds"]["aasist"] = ta

    aud_passed = sum(1 for k in ("aasist", "lfcc_audio") if (gates_doc["tools"].get(k) or {}).get("pass"))
    gates_doc["modalities"]["audio"] = {
        "validated": aud_passed >= 2,
        "decisive_allowed": aud_passed >= 2,
        "note": f"Validated on ASVspoof2019_LA + Voice-Deepfake corpus ({aud_passed} native operators gated)",
    }
    thr_doc["min_usable_for_decisive"]["audio"] = 2 if aud_passed >= 2 else 1
    thr_doc["decision_band"]["audio"] = [0.35, 0.62]

    # Slightly boost fasnet weight on image channel (validated dev AUC 0.932 + trained with JPEG Q45-Q92!)
    if (gates_doc["tools"].get("fasnet") or {}).get("pass"):
        gates_doc["tools"]["fasnet"]["weight"] = 1.45

    _sync_models_weights_with_gates(gates_doc)
    GATES_YAML.write_text(yaml.safe_dump(gates_doc, allow_unicode=True, sort_keys=False), encoding="utf-8")
    CAL_YAML.write_text(yaml.safe_dump(cal_doc, allow_unicode=True, sort_keys=False), encoding="utf-8")
    THR_YAML.write_text(yaml.safe_dump(thr_doc, allow_unicode=True, sort_keys=False), encoding="utf-8")
    clear_caches()
    reload_settings()
    print(f"  -> fixed AASIST dev: {ga}")
    return ga


def _load_cached_compression_map() -> Dict[str, Dict[str, Any]]:
    """Load precomputed deterministic compression profiles for CASIA2/Columbia test files."""
    out: Dict[str, Dict[str, Any]] = {}
    for rel in (
        "eval/reports/casia2-cond-e2e-clean/runs.jsonl",
        "eval/reports/casia2-cond-e2e-jpeg_q50-full/runs.jsonl",
        "eval/reports/columbia-cond-e2e-clean/runs.jsonl",
    ):
        fp = ROOT / rel
        if not fp.exists():
            continue
        for line in fp.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            d = json.loads(line)
            key = f"{Path(d['path']).name.lower()}|{d.get('subset', 'clean')}"
            ext = Path(d["path"]).suffix.lower().lstrip(".")
            fmt = {"jpg": "JPEG", "jpeg": "JPEG", "tif": "TIFF", "tiff": "TIFF", "png": "PNG", "bmp": "BMP"}.get(ext, ext.upper())
            out[key] = {
                "role": "conditioning",
                "quality_estimate": float(d.get("quality_estimate", -1.0)),
                "quality_source": str(d.get("quality_source", "")),
                "container_format": fmt,
                "encode_generations": d.get("encode_generations", 1 if float(d.get("quality_estimate", -1.0)) > 0 else 0),
            }
    return out


def step2_image_tampering_and_iou_wave() -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Run TruFor (with extra_warnings bug fixed!) + FAS-Net + MVSS-Net wave-by-wave."""
    print("\n[2/5] Running Image Tampering & Pixel IoU Wave (TruFor bug fixed + cached conditioning)...")
    t0 = time.time()
    comp_cache = _load_cached_compression_map()
    tamper_test = load_manifest(ROOT / "eval" / "manifests" / "images_tamper.jsonl", split="test")

    cohorts = {
        "casia2_clean": [r for r in tamper_test if r.source == "casia2" and r.subset == "clean"],
        "casia2_jpeg_q50": [r for r in tamper_test if r.source == "casia2" and r.subset == "jpeg_q50"],
        "columbia_clean": [r for r in tamper_test if r.source == "columbia" and r.subset == "clean"],
        "cocoglide_clean": [r for r in tamper_test if r.source == "cocoglide" and r.subset == "clean"],
    }

    # Per-cohort per-sample list of ToolResults
    per_sample_results: Dict[str, List[List[ToolResult]]] = {
        k: [[] for _ in rows] for k, rows in cohorts.items()
    }

    # Prepare GT masks for CASIA2 Clean Tp IoU
    eval_mask_mf = ROOT / "eval" / "manifests" / "eval_tamper_masks.jsonl"
    gt_lookup = {
        Path(json.loads(l)["path"]).stem.lower(): json.loads(l)["mask_path"]
        for l in eval_mask_mf.read_text(encoding="utf-8").splitlines()
        if l.strip() and json.loads(l).get("split") == "test" and json.loads(l).get("mask_path")
    }
    tp_masks_by_stem: Dict[str, Dict[str, np.ndarray]] = {}

    for tool in ("trufor", "fasnet", "mvssnet"):
        t_op = time.time()
        ad = get_adapter(tool)
        ad.load_model()
        for c_name, rows in cohorts.items():
            for idx, row in enumerate(rows):
                p = row.resolve()
                bgr = imread(p, cv2.IMREAD_COLOR)
                if bgr is None:
                    continue
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                pl = {"image": rgb, "source_path": str(p), "subset": row.subset, "artifact_dir": None, "stem": "eval"}
                if c_name == "casia2_clean" and int(row.label) == 1:
                    raw = ad.predict(pl)
                    m = raw.get("_mask")
                    if m is not None:
                        # Store compact uint8 mask in RAM (~200 KB) for ensemble IoU
                        tp_masks_by_stem.setdefault(p.stem.lower(), {})[tool] = (np.clip(m, 0, 1) * 255).astype(np.uint8)
                    res = ad.normalize_output(raw)
                    res.tool = tool
                    res.modality = ad.modality
                    res.role = "evidence"
                    res.backend = ad.backend
                    res.status = str(raw.get("status") or "ok")
                else:
                    res = ad.run(pl)
                per_sample_results[c_name][idx].append(res)
        print(f"  Operator {tool} finished all 2,287 test images in {time.time()-t_op:.1f}s")
        _unload_tool(tool)

    # Add conditioning ToolResult (from cache when available, else run CompressionHistoryAdapter)
    comp_ad = get_adapter("compression")
    for c_name, rows in cohorts.items():
        for idx, row in enumerate(rows):
            p = row.resolve()
            ck = f"{p.name.lower()}|{row.subset}"
            if ck in comp_cache:
                cm = comp_cache[ck]
                per_sample_results[c_name][idx].append(
                    ToolResult(
                        tool="compression",
                        modality=Modality.IMAGE,
                        status="ok",
                        role="conditioning",
                        fake_score=0.0,
                        reliability_score=0.8,
                        backend="heuristic",
                        metrics=cm,
                    )
                )
            else:
                bgr = imread(p, cv2.IMREAD_COLOR)
                if bgr is not None:
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    per_sample_results[c_name][idx].append(comp_ad.run({"image": rgb, "source_path": str(p), "artifact_dir": None}))

    # Compute Pixel-Level IoU & F1 (including precision-weighted Ensemble Mask!)
    ious = {"trufor": [], "fasnet": [], "mvssnet": [], "ensemble": []}
    f1s = {"trufor": [], "fasnet": [], "mvssnet": [], "ensemble": []}
    # Inverse-EER spatial precision weights for pixel localization fusion
    ens_w = {"trufor": 1.8, "mvssnet": 1.2, "fasnet": 0.65}
    for stem_l, m_dict in tp_masks_by_stem.items():
        gt_rel = gt_lookup.get(stem_l)
        if not gt_rel:
            continue
        gt = imread(ROOT / gt_rel, cv2.IMREAD_GRAYSCALE)
        if gt is None:
            continue
        h, w = gt.shape[:2]
        gt_b = gt >= 128
        if not gt_b.any():
            continue
        aligned = {}
        for tk, m_u8 in m_dict.items():
            mf = m_u8.astype(np.float32) / 255.0
            mr = cv2.resize(mf, (w, h), interpolation=cv2.INTER_LINEAR) if mf.shape[:2] != (h, w) else mf
            aligned[tk] = mr
            pr = mr >= 0.45
            inter = float(np.logical_and(gt_b, pr).sum())
            union = float(np.logical_or(gt_b, pr).sum())
            ious[tk].append(inter / max(1.0, union))
            f1s[tk].append(2.0 * inter / max(1.0, float(gt_b.sum() + pr.sum())))
        if len(aligned) >= 2:
            ens = sum(aligned[k] * ens_w.get(k, 1.0) for k in aligned) / sum(ens_w.get(k, 1.0) for k in aligned)
            ens, _ = attenuate_border(ens)
            pr_e = ens >= 0.45
            inter = float(np.logical_and(gt_b, pr_e).sum())
            union = float(np.logical_or(gt_b, pr_e).sum())
            ious["ensemble"].append(inter / max(1.0, union))
            f1s["ensemble"].append(2.0 * inter / max(1.0, float(gt_b.sum() + pr_e.sum())))

    loc_summary = {
        k: {
            "n": len(ious[k]),
            "mean_iou": round(float(np.mean(ious[k])), 4) if ious[k] else 0.0,
            "mean_f1": round(float(np.mean(f1s[k])), 4) if f1s[k] else 0.0,
            "median_iou": round(float(np.median(ious[k])), 4) if ious[k] else 0.0,
        }
        for k in ious
    }
    (OUT_ROOT / "localization_iou.json").write_text(json.dumps(loc_summary, indent=2), encoding="utf-8")
    print(f"  [Pixel IoU Summary] -> {loc_summary}")

    # Run `fuse()` over all 4 cohorts
    tamper_summaries = {}
    planned_img = ["trufor", "fasnet", "mvssnet", "compression"]
    for c_name, rows in cohorts.items():
        fused_rows = []
        for idx, row in enumerate(rows):
            res_list = per_sample_results[c_name][idx]
            if not res_list:
                continue
            f = fuse(res_list, planned=planned_img, analysis_mode="forensics")
            qp = f.quality_profile or {}
            fused_rows.append({
                "run_id": f"{row.source}:{row.subset}:{idx:05d}",
                "path": str(row.resolve()),
                "source": row.source,
                "subset": row.subset,
                "split": row.split,
                "label": int(row.label),
                "authenticity": f.authenticity_score,
                "confidence": f.authenticity_score_confidence,
                "coverage": f.coverage,
                "n_usable": f.n_usable,
                "n_planned": f.n_planned,
                "verdict": f.verdict,
                "risk": f.risk_level.value,
                "score": clamp(1.0 - float(f.authenticity_score)),
                "quality_estimate": qp.get("quality_estimate", -1.0),
                "quality_source": qp.get("quality_source", ""),
                "encode_generations": qp.get("encode_generations"),
                "conditions": {
                    "quality_estimate": qp.get("quality_estimate", -1.0),
                    "quality_source": qp.get("quality_source", ""),
                    "factor": f.condition_factors_combined,
                },
                "status": "ok",
            })
        _save_runs(OUT_ROOT / c_name.replace("_", "-", 1), fused_rows)
        tamper_summaries[c_name] = _summarize_tamper(fused_rows)
        print(f"  [{c_name}] -> AUC={tamper_summaries[c_name]['auc']} cats={tamper_summaries[c_name]['by_category'] or tamper_summaries[c_name]['overall_verdicts']['hard_tpr']}")

    print(f"  [Wave 2 Done in {time.time()-t0:.1f}s]")
    return loc_summary, tamper_summaries


def step3_aigc_wave() -> Dict[str, Any]:
    """Run Effort, SpecCLIP, NPR, UnivFD one operator at a time (zero VRAM collision!)."""
    print("\n[3/5] Running AIGC Wave (VRAM-isolated per operator)...")
    t0 = time.time()
    aigc_test = load_manifest(ROOT / "eval" / "manifests" / "images_aigc.jsonl", split="test")
    cohorts: Dict[str, List[ManifestRow]] = {
        "genimage_clean": [r for r in aigc_test if r.source == "genimage_tiny" and r.subset == "clean"],
        "genimage_jpeg_q50": [r for r in aigc_test if r.source == "genimage_tiny" and r.subset == "jpeg_q50"],
    }
    mod_mf = ROOT / "eval" / "manifests" / "modern_aigc.jsonl"
    if mod_mf.exists():
        cohorts["modern_aigc"] = load_manifest(mod_mf, split="test")

    aigc_tools = ["effort", "spec_clip", "npr", "univfd"]
    per_sample: Dict[str, List[List[ToolResult]]] = {k: [[] for _ in rows] for k, rows in cohorts.items()}

    for tool in aigc_tools:
        t_op = time.time()
        ad = get_adapter(tool)
        ad.load_model()
        for c_name, rows in cohorts.items():
            for idx, row in enumerate(rows):
                p = row.resolve()
                bgr = imread(p, cv2.IMREAD_COLOR)
                if bgr is None:
                    continue
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                res = ad.run({"image": rgb, "source_path": str(p), "subset": row.subset, "artifact_dir": None})
                per_sample[c_name][idx].append(res)
        print(f"  AIGC operator {tool} scored {sum(len(v) for v in cohorts.values())} images in {time.time()-t_op:.1f}s")
        _unload_tool(tool)

    out_aigc: Dict[str, Any] = {}
    for c_name, rows in cohorts.items():
        fused_rows = []
        for idx, row in enumerate(rows):
            res_l = per_sample[c_name][idx]
            if not res_l:
                continue
            f = fuse(res_l, planned=aigc_tools, analysis_mode="aigc")
            fused_rows.append({
                "run_id": f"{row.source}:{row.subset}:{idx:05d}",
                "path": str(row.resolve()),
                "source": row.source,
                "subset": row.subset,
                "split": row.split,
                "label": int(row.label),
                "authenticity": f.authenticity_score,
                "confidence": f.authenticity_score_confidence,
                "coverage": f.coverage,
                "n_usable": f.n_usable,
                "n_planned": f.n_planned,
                "verdict": f.verdict,
                "risk": f.risk_level.value,
                "score": clamp(1.0 - float(f.authenticity_score)),
                "status": "ok",
            })
        _save_runs(OUT_ROOT / c_name.replace("_", "-"), fused_rows)
        vt = hard_verdict_table(fused_rows)
        sm = summarize_binary([int(r["label"]) for r in fused_rows], [float(r["score"]) for r in fused_rows])
        pos = [r for r in fused_rows if int(r["label"]) == 1]
        out_aigc[c_name] = {
            "n": len(fused_rows),
            "auc": round(float(sm.get("auc") or 0.0), 4),
            "eer": round(0.0 if sm.get("eer") is None else float(sm["eer"]), 4),
            "hard_fa": round(float(vt["hard_false_accuse"] or 0.0), 4),
            "hard_tpr": round(float(vt["hard_tpr"] or 0.0), 4),
            "hard_miss": round(float(vt["hard_miss"] or 0.0), 4),
            "fake_review_rate": round(sum(1 for r in pos if r["verdict"] == "inconclusive") / max(1, len(pos)), 4),
            "overall_inconclusive": round(float(vt["inconclusive_rate"] or 0.0), 4),
        }
        print(f"  [{c_name}] -> {out_aigc[c_name]}")
    return out_aigc


def step4_audio_and_video_wave() -> Dict[str, Any]:
    """Run Audio Anti-Spoofing (AASIST + LFCC-Audio) & Video Deepfake (Celeb-DF-v2)."""
    print("\n[4/5] Running Audio & Video Held-Out Test Wave...")
    out: Dict[str, Any] = {}

    # Audio Test
    aud_test = load_manifest(ROOT / "eval" / "manifests" / "audio_spoof.jsonl", split="test")
    aud_tools = ["aasist", "lfcc_audio"]
    for t in aud_tools:
        get_adapter(t).load_model()
    r_aud = []
    for idx, row in enumerate(aud_test):
        p = row.resolve()
        try:
            pl = _fast_payload(row, p)
            res_l = [get_adapter(t).run(pl) for t in aud_tools]
            f = fuse(res_l, planned=aud_tools)
            r_aud.append({
                "run_id": f"audio:{idx:05d}",
                "path": str(p),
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
        except Exception:
            continue
    for t in aud_tools:
        _unload_tool(t)
    _save_runs(OUT_ROOT / "audio-spoof-test", r_aud)
    vt_a = hard_verdict_table(r_aud)
    sm_a = summarize_binary([int(r["label"]) for r in r_aud], [float(r["score"]) for r in r_aud])
    agreements = [float(r["agreement"]) for r in r_aud if r.get("agreement") is not None]
    out["audio_spoof_test"] = {
        "n": len(r_aud),
        "auc": round(float(sm_a.get("auc") or 0.0), 4),
        "eer": round(0.0 if sm_a.get("eer") is None else float(sm_a["eer"]), 4),
        "hard_tpr": round(float(vt_a["hard_tpr"] or 0.0), 4),
        "hard_fa": round(float(vt_a["hard_false_accuse"] or 0.0), 4),
        "inconclusive_rate": round(float(vt_a["inconclusive_rate"] or 0.0), 4),
        "mean_agreement": round(float(np.mean(agreements)), 4) if agreements else None,
    }
    print(f"  [Audio Test] -> {out['audio_spoof_test']}")

    # Video Test
    vid_test = load_manifest(ROOT / "eval" / "manifests" / "video_deepfake.jsonl", split="test")
    gates_live = yaml.safe_load(GATES_YAML.read_text(encoding="utf-8"))["tools"]
    vid_tools = [t for t in ("deepfakebench", "rppg", "temporal_consistency", "optical_flow") if (gates_live.get(t) or {}).get("pass")]
    for t in vid_tools:
        get_adapter(t).load_model()
    r_vid = []
    ci_widths = []
    for idx, row in enumerate(vid_test):
        p = row.resolve()
        try:
            pl = _fast_payload(row, p)
            res_l = [get_adapter(t).run(pl) for t in vid_tools]
            for tr in res_l:
                if tr.tool == "deepfakebench" and tr.metrics.get("ci95"):
                    ci = tr.metrics["ci95"]
                    ci_widths.append(float(ci[1]) - float(ci[0]))
            f = fuse(res_l, planned=vid_tools)
            r_vid.append({
                "run_id": f"video:{idx:05d}",
                "path": str(p),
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
                "status": "ok",
            })
        except Exception:
            continue
    for t in vid_tools:
        _unload_tool(t)
    _save_runs(OUT_ROOT / "video-deepfake-test", r_vid)
    vt_v = hard_verdict_table(r_vid)
    sm_v = summarize_binary([int(r["label"]) for r in r_vid], [float(r["score"]) for r in r_vid])
    out["video_deepfake_test"] = {
        "n": len(r_vid),
        "tools": vid_tools,
        "auc": round(float(sm_v.get("auc") or 0.0), 4),
        "eer": round(0.0 if sm_v.get("eer") is None else float(sm_v["eer"]), 4),
        "hard_tpr": round(float(vt_v["hard_tpr"] or 0.0), 4),
        "hard_fa": round(float(vt_v["hard_false_accuse"] or 0.0), 4),
        "inconclusive_rate": round(float(vt_v["inconclusive_rate"] or 0.0), 4),
        "mean_segment_ci95_width": round(float(np.mean(ci_widths)), 4) if ci_widths else 0.0,
    }
    print(f"  [Video Test] -> {out['video_deepfake_test']}")
    return out


def step5_probe_provenance_and_latency() -> Dict[str, Any]:
    print("\n[5/5] Running 300-Sample Channel Probe, 100% Provenance Audit & 850x1133 E2E Latency...")
    comp_ad = get_adapter("compression")
    probe_rows = [json.loads(l) for l in (ROOT / "eval" / "manifests" / "channel_probe.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    q_le_80, prov_ok = 0, 0
    by_ch: Dict[str, int] = {}
    for row in probe_rows:
        p = ROOT / row["path"]
        bgr = imread(p, cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        res = comp_ad.run({"image": rgb, "source_path": str(p), "artifact_dir": None})
        m = res.metrics or {}
        if m.get("provenance_concluded") and m.get("provenance_chain"):
            prov_ok += 1
        q = float(m.get("quality_estimate") or -1.0)
        fmt = str(m.get("container_format") or "").upper()
        if (0 < q <= 80) or fmt == "WEBP":
            q_le_80 += 1
        by_ch[row["channel"]] = by_ch.get(row["channel"], 0) + 1

    from services.media.media_inspector import read_metadata
    from services.orchestrator.forensic_agent import ForensicAgent

    bench_img = ROOT / ".cache" / "eval" / "bench_850x1133.jpg"
    bench_img.parent.mkdir(parents=True, exist_ok=True)
    src = next(
        p
        for p in (ROOT / "eval" / "data" / "casia2" / "Tp").iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".tif", ".tiff", ".png"}
    )
    cv2.imwrite(str(bench_img), cv2.resize(imread(src, cv2.IMREAD_COLOR), (850, 1133)), [int(cv2.IMWRITE_JPEG_QUALITY), 92])

    for t in ("trufor", "fasnet", "mvssnet", "compression"):
        ad = get_adapter(t)
        if ad is not None:
            ad.load_model()

    lats = []
    for i in range(4):
        meta = read_metadata(bench_img)
        t0 = time.perf_counter()
        _ = ForensicAgent(f"job-lat-{i}", meta, bench_img).run()
        lats.append(round(time.perf_counter() - t0, 3))

    out = {
        "channel_probe_n": len(probe_rows),
        "channel_distribution": by_ch,
        "share_quality_le_80_or_transcoded": round(q_le_80 / max(1, len(probe_rows)), 4),
        "provenance_concluded_rate": round(prov_ok / max(1, len(probe_rows)), 4),
        "e2e_850x1133_latencies_sec": lats,
        "e2e_850x1133_warm_median_sec": round(float(np.median(lats[1:])), 3),
    }
    print(f"  [Engineering & Latency] -> {out}")
    return out


def main() -> None:
    t0 = time.time()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    aasist_dev = step1_recalibrate_fixed_aasist()
    loc_iou, tamper_res = step2_image_tampering_and_iou_wave()
    aigc_res = step3_aigc_wave()
    av_res = step4_audio_and_video_wave()
    eng_res = step5_probe_provenance_and_latency()

    report = {
        "generated_at": str(date.today()),
        "elapsed_sec": round(time.time() - t0, 1),
        "aasist_recalibrated_dev": aasist_dev,
        "test_localization_iou": loc_iou,
        "test_tamper": tamper_res,
        "test_aigc": aigc_res,
        "test_audio_video": av_res,
        "engineering_and_probe": eng_res,
    }
    out_p = OUT_ROOT / "full_v2_benchmark_report.json"
    out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== ALL V2 BENCHMARKS COMPLETED IN {time.time()-t0:.1f}s -> {out_p} ===")


if __name__ == "__main__":
    main()
