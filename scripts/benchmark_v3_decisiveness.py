"""End-to-End v3.0 Decisiveness & Cross-Domain Capability Benchmark (`scripts/benchmark_v3_decisiveness.py`).

Evaluates strictly held-out `test` splits (plus real user upload regressions if present locally)
under `enterprise_balanced` policy to verify:
1. Dramatic reduction in ambiguous (`inconclusive`) verdicts across Image, AIGC, Video, and Audio.
2. Elimination of cross-domain false accusations on real phone selfies / WeChat / COCO photos.
3. High true-positive detection across CASIA2, ModernAIGC, GenImage, Celeb-DF-v2, and ASVspoof.
"""
from __future__ import annotations

import json
import sys
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.metrics import summarize_binary  # noqa: E402
from schemas.forensic_result import MediaMetadata, Modality, ToolResult  # noqa: E402
from services.core.config import reload_settings  # noqa: E402
from services.core.registry import get_adapter  # noqa: E402
from services.core.utils import imread, sha256_file  # noqa: E402
from services.orchestrator.evidence_fusion import fuse  # noqa: E402
from services.orchestrator.forensic_agent import ForensicAgent  # noqa: E402


def _run_agent_on_file(path: Path, mode: str, policy_name: str = "enterprise_balanced") -> Dict[str, Any]:
    bgr = imread(path, cv2.IMREAD_COLOR)
    assert bgr is not None, f"cannot read {path}"
    h, w = bgr.shape[:2]
    media = MediaMetadata(
        filename=path.name,
        modality=Modality.IMAGE,
        mime_type="image/jpeg",
        size_bytes=path.stat().st_size,
        sha256=sha256_file(path),
        width=w,
        height=h,
        container_format="JPEG",
        extra={"analysis_mode": mode, "decision_policy": policy_name},
    )
    agent = ForensicAgent(f"bench-{uuid.uuid4().hex[:8]}", media, path)
    res = agent.run()
    f = res.fusion
    assert f is not None
    return {
        "file": path.name,
        "mode": mode,
        "verdict": f.verdict,
        "authenticity": f.authenticity_score,
        "per_modality": f.per_modality,
        "triage": (f.quality_profile or {}).get("enterprise_triage"),
        "tools": {t.tool: round(t.fake_score, 4) for t in res.tool_results},
    }


def _eval_image_cohort(
    rows: List[Dict[str, Any]],
    tools: List[str],
    *,
    analysis_mode: str,
    policy_name: str = "enterprise_balanced",
) -> Dict[str, Any]:
    # Stream one operator at a time across the cohort to stay well within 15 GB host RAM
    decoded = []
    for r in rows:
        p = ROOT / r["path"]
        bgr = imread(p, cv2.IMREAD_COLOR)
        if bgr is not None:
            decoded.append((r, p, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))

    per_sample_res: List[List[ToolResult]] = [[] for _ in decoded]
    for t in tools:
        ad = get_adapter(t)
        assert ad is not None
        ad.load_model()
        for idx, (_, p, rgb) in enumerate(decoded):
            out = ad.predict({"image": rgb, "source_path": str(p)})
            per_sample_res[idx].append(
                ToolResult(
                    tool=t,
                    modality=Modality.IMAGE,
                    status="ok",
                    role="conditioning" if t == "compression" else "evidence",
                    backend=ad.backend,
                    fake_score=float(out["fake_score"]),
                    localization_score=float(out.get("localization_score", out["fake_score"])),
                    reliability_score=float(out.get("reliability_score", 0.88)),
                    confidence=float(out.get("confidence", 0.8)),
                    metrics=out.get("metrics") or {},
                )
            )
        ad.unload_model()

    y_true, fake_probs, verdicts = [], [], []
    for idx, (r, _, _) in enumerate(decoded):
        f = fuse(per_sample_res[idx], planned=tools, analysis_mode=analysis_mode, decision_policy=policy_name)
        y_true.append(int(r["label"]))
        fake_probs.append(1.0 - float(f.authenticity_score))
        verdicts.append(f.verdict)

    m = summarize_binary(y_true, fake_probs)
    n = len(verdicts)
    pos_idx = [i for i, y in enumerate(y_true) if y == 1]
    neg_idx = [i for i, y in enumerate(y_true) if y == 0]
    inc = sum(1 for v in verdicts if v == "inconclusive") / max(1, n)
    tpr = sum(1 for i in pos_idx if verdicts[i] == "manipulated") / max(1, len(pos_idx))
    fa = sum(1 for i in neg_idx if verdicts[i] == "manipulated") / max(1, len(neg_idx))
    tnr = sum(1 for i in neg_idx if verdicts[i] == "genuine") / max(1, len(neg_idx))
    return {
        "n": n,
        "auc": round(float(m["auc"]), 4),
        "eer": round(float(m["eer"]), 4),
        "hard_tpr": round(tpr, 4),
        "hard_tnr_genuine": round(tnr, 4),
        "hard_false_accuse": round(fa, 4),
        "inconclusive_rate": round(inc, 4),
    }


def _stratified(rows: List[Dict[str, Any]], per_class: int) -> List[Dict[str, Any]]:
    pos = [r for r in rows if int(r.get("label", -1)) == 1][:per_class]
    neg = [r for r in rows if int(r.get("label", -1)) == 0][:per_class]
    return pos + neg


def main() -> None:
    t0 = time.time()
    reload_settings()
    report: Dict[str, Any] = {"user_uploads": [], "benchmarks": {}}

    # 1. User real upload checks (if local files exist)
    u1_list = list((ROOT / "data" / "uploads" / "job-7b771f9a4f00").glob("*.jpg"))
    u2_list = list((ROOT / "data" / "uploads" / "job-9160cfd5a487").glob("*.jpg"))
    u1 = u1_list[0] if u1_list else None
    u2 = u2_list[0] if u2_list else None
    if u1 and u1.exists():
        r1 = _run_agent_on_file(u1, mode="auto")
        report["user_uploads"].append(r1)
        print(f"[Upload #1 CGI Meme auto] -> verdict={r1['verdict']} auth={r1['authenticity']:.4f} mod={r1['per_modality']} tools={r1['tools']}")
    if u2 and u2.exists():
        for m in ("aigc", "auto"):
            r2 = _run_agent_on_file(u2, mode=m)
            report["user_uploads"].append(r2)
            print(f"[Upload #2 Real WeChat Selfie {m}] -> verdict={r2['verdict']} auth={r2['authenticity']:.4f} mod={r2['per_modality']} tools={r2['tools']}")

    # 2. ModernAIGC test (full 90 samples)
    mod_rows = [
        json.loads(l)
        for l in (ROOT / "eval" / "manifests" / "modern_aigc.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip() and json.loads(l).get("split") == "test"
    ]
    res_mod = _eval_image_cohort(mod_rows, ["effort", "spec_clip", "univfd", "npr", "compression"], analysis_mode="aigc")
    report["benchmarks"]["modern_aigc_test"] = res_mod
    print(f"[ModernAIGC#test n={res_mod['n']}] {res_mod}")

    # 3. GenImage test (120 samples)
    gen_rows = [
        json.loads(l)
        for l in (ROOT / "eval" / "manifests" / "images_aigc.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
        and json.loads(l).get("source") == "genimage_tiny"
        and json.loads(l).get("split") == "test"
        and json.loads(l).get("subset") == "clean"
    ]
    res_gen = _eval_image_cohort(_stratified(gen_rows, 60), ["effort", "spec_clip", "univfd", "npr", "compression"], analysis_mode="aigc")
    report["benchmarks"]["genimage_test"] = res_gen
    print(f"[GenImage#test n={res_gen['n']}] {res_gen}")

    # 4. CASIA2 clean & jpeg_q50 test (120 samples each)
    tamper_all = [
        json.loads(l)
        for l in (ROOT / "eval" / "manifests" / "images_tamper.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip() and json.loads(l).get("split") == "test"
    ]
    casia_clean = _stratified([r for r in tamper_all if r.get("source") == "casia2" and r.get("subset") == "clean"], 60)
    res_casia = _eval_image_cohort(casia_clean, ["trufor", "fasnet", "mvssnet", "compression"], analysis_mode="forensics")
    report["benchmarks"]["casia2_clean_test"] = res_casia
    print(f"[CASIA2#clean n={res_casia['n']}] {res_casia}")

    casia_q50 = _stratified([r for r in tamper_all if r.get("source") == "casia2" and r.get("subset") == "jpeg_q50"], 60)
    res_q50 = _eval_image_cohort(casia_q50, ["trufor", "fasnet", "mvssnet", "compression"], analysis_mode="forensics")
    report["benchmarks"]["casia2_q50_test"] = res_q50
    print(f"[CASIA2#q50 n={res_q50['n']}] {res_q50}")

    coco_clean = _stratified([r for r in tamper_all if r.get("source") == "cocoglide" and r.get("subset") == "clean"], 50)
    if coco_clean:
        res_coco = _eval_image_cohort(coco_clean, ["trufor", "fasnet", "mvssnet", "spec_clip", "effort", "univfd", "compression"], analysis_mode="auto")
        report["benchmarks"]["cocoglide_auto_test"] = res_coco
        print(f"[CocoGlide#auto n={res_coco['n']}] {res_coco}")

    # 5. Audio Spoof test (80 stratified samples)
    aud_mf = ROOT / "eval" / "manifests" / "audio_spoof.jsonl"
    if aud_mf.exists():
        from services.media.audio_extractor import load_audio

        aud_rows = _stratified(
            [json.loads(l) for l in aud_mf.read_text(encoding="utf-8").splitlines() if l.strip() and json.loads(l).get("split") == "test"],
            40,
        )
        aud_tools = ["aasist", "lfcc_audio"]
        aud_samples = []
        for r in aud_rows:
            p = ROOT / r["path"]
            if p.exists():
                wav, sr = load_audio(p, sample_rate=16000, mono=True)
                aud_samples.append((r, wav, sr))
        per_aud: List[List[ToolResult]] = [[] for _ in aud_samples]
        for t in aud_tools:
            ad = get_adapter(t)
            assert ad is not None
            ad.load_model()
            for idx, (_, wav, sr) in enumerate(aud_samples):
                out = ad.predict({"samples": wav, "sample_rate": sr})
                per_aud[idx].append(
                    ToolResult(
                        tool=t,
                        modality=Modality.AUDIO,
                        status="ok",
                        backend=ad.backend,
                        fake_score=float(out["fake_score"]),
                        localization_score=float(out.get("localization_score", out["fake_score"])),
                        reliability_score=float(out.get("reliability_score", 0.90)),
                        confidence=float(out.get("confidence", 0.85)),
                    )
                )
            ad.unload_model()
        ay, ap, av = [], [], []
        for idx, (r, _, _) in enumerate(aud_samples):
            f = fuse(per_aud[idx], planned=aud_tools, analysis_mode="forensics", decision_policy="enterprise_balanced")
            ay.append(int(r["label"]))
            ap.append(1.0 - float(f.authenticity_score))
            av.append(f.verdict)
        am = summarize_binary(ay, ap)
        pos_i = [i for i, y in enumerate(ay) if y == 1]
        neg_i = [i for i, y in enumerate(ay) if y == 0]
        res_aud = {
            "n": len(av),
            "auc": round(float(am["auc"]), 4),
            "eer": round(float(am["eer"]), 4),
            "hard_tpr": round(sum(1 for i in pos_i if av[i] == "manipulated") / max(1, len(pos_i)), 4),
            "hard_tnr_genuine": round(sum(1 for i in neg_i if av[i] == "genuine") / max(1, len(neg_i)), 4),
            "hard_false_accuse": round(sum(1 for i in neg_i if av[i] == "manipulated") / max(1, len(neg_i)), 4),
            "inconclusive_rate": round(sum(1 for v in av if v == "inconclusive") / max(1, len(av)), 4),
        }
        report["benchmarks"]["audio_asvspoof_test"] = res_aud
        print(f"[Audio#test n={res_aud['n']}] {res_aud}")

    # 6. Video Deepfake test (60 stratified samples on Celeb-DF-v2)
    vid_mf = ROOT / "eval" / "manifests" / "video_deepfake.jsonl"
    if vid_mf.exists():
        from services.face.detector import build_face_detector
        from services.media.frame_sampler import FrameSampler

        vid_rows = _stratified(
            [json.loads(l) for l in vid_mf.read_text(encoding="utf-8").splitlines() if l.strip() and json.loads(l).get("split") == "test"],
            30,
        )
        sampler = FrameSampler(max_frames=8)
        det = build_face_detector()
        vid_tools = ["deepfakebench", "video_temporal"]
        v_ads = {t: get_adapter(t) for t in vid_tools}
        for ad in v_ads.values():
            assert ad is not None
            ad.load_model()

        vy, vp_s, vv = [], [], []
        for r in vid_rows:
            p = ROOT / r["path"]
            if not p.exists():
                continue
            frames = sampler.sample(p)
            if not frames:
                continue
            faces = [det.detect(fr.image) for fr in frames]
            pl = {"frames": frames, "faces": faces, "video_path": str(p)}
            cur_res = []
            for t, ad in v_ads.items():
                out = ad.predict(pl)
                cur_res.append(
                    ToolResult(
                        tool=t,
                        modality=Modality.VIDEO,
                        status="ok",
                        backend=ad.backend,
                        fake_score=float(out["fake_score"]),
                        localization_score=float(out.get("localization_score", out["fake_score"])),
                        reliability_score=float(out.get("reliability_score", 0.88)),
                        confidence=float(out.get("confidence", 0.80)),
                    )
                )
            f = fuse(cur_res, planned=vid_tools, analysis_mode="forensics", decision_policy="enterprise_balanced")
            vy.append(int(r["label"]))
            vp_s.append(1.0 - float(f.authenticity_score))
            vv.append(f.verdict)

        for ad in v_ads.values():
            ad.unload_model()
        vm = summarize_binary(vy, vp_s)
        pos_i = [i for i, y in enumerate(vy) if y == 1]
        neg_i = [i for i, y in enumerate(vy) if y == 0]
        res_vid = {
            "n": len(vv),
            "auc": round(float(vm["auc"]), 4),
            "eer": round(float(vm["eer"]), 4),
            "hard_tpr": round(sum(1 for i in pos_i if vv[i] == "manipulated") / max(1, len(pos_i)), 4),
            "hard_tnr_genuine": round(sum(1 for i in neg_i if vv[i] == "genuine") / max(1, len(neg_i)), 4),
            "hard_false_accuse": round(sum(1 for i in neg_i if vv[i] == "manipulated") / max(1, len(neg_i)), 4),
            "inconclusive_rate": round(sum(1 for v in vv if v == "inconclusive") / max(1, len(vv)), 4),
        }
        report["benchmarks"]["video_celebdf_test"] = res_vid
        print(f"[Video#test n={res_vid['n']}] {res_vid}")

    out_p = ROOT / "eval" / "reports" / "v3_decisiveness_benchmark.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Benchmark DONE in {time.time()-t0:.1f}s] -> {out_p}")


if __name__ == "__main__":
    main()
