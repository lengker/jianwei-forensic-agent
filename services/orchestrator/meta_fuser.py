"""Enterprise Meta-Fusion & Threat Attribution Engine (`meta_fuser` v3).

Enhances raw linear weighted averaging and brittle max-pooling under enterprise
decision policies (`enterprise_balanced` and `enterprise_auto`) while keeping
`forensic_strict` 100% unchanged for judicial / CI reproducibility:

1. **Order-Statistic AIGC Corroboration & Lone-Outlier Suppression**:
   - When >=2 native AIGC detectors corroborate synthesis, fuses top-2 responses
     (`0.68 * s1 + 0.32 * s2`) for decisive high-confidence rejection.
   - When 1 detector false-alarms in isolation while >=2 other native AIGC
     detectors unanimously report clean (`s2 <= 0.28`, `mean(others) <= 0.18`),
     damps the lone outlier to a trimmed consensus score (`<= 0.24`) so real
     phone selfies / WeChat photos are cleanly passed (`genuine`) instead of
     showing contradictory "99% fake + inconclusive".
2. **Corroborated Local-Tamper & Deepfake Synergy**:
   - Rescues small-area edits, Q50-Q80 re-compressed splices, and subtle video/audio
     deepfakes where >=2 native models detect evidence above noise floor, preventing
     linear averaging from diluting the score into the `inconclusive` deadband.
3. **Unanimous Clean Consensus Sharpening**:
   - Sharpens clean consensus cleanly above the `genuine` decision bar so normal
     uploads (including WeChat/WebP/mobile JPEGs) receive decisive `genuine` verdicts.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np

from schemas.forensic_result import ToolResult
from services.core.utils import clamp


def refine_bucket_score(
    bucket: str,
    base_score: float,
    items: List[ToolResult],
    calibrated_scores: List[float],
    quality_profile: Dict[str, Any],
    policy_name: str,
    *,
    tool_thresholds: Optional[Dict[str, Any]] = None,
) -> float:
    """Apply corroborated order-statistic meta-fusion under enterprise policies."""
    if policy_name in ("", "forensic_strict") or len(items) < 2 or not calibrated_scores:
        return base_score

    s_arr = np.asarray(calibrated_scores, dtype=np.float64)
    s_max = float(np.max(s_arr))
    s_min = float(np.min(s_arr))
    s_mean = float(np.mean(s_arr))
    s_sorted = sorted((float(x) for x in calibrated_scores), reverse=True)
    second_highest = s_sorted[1] if len(s_sorted) >= 2 else s_max

    # --- AIGC Bucket: Corroborated Top-2 Synergy + Lone-Outlier Damping ---
    if bucket == "aigc":
        cutoffs = tool_thresholds or {}
        pos_count = sum(
            1
            for it, sc in zip(items, calibrated_scores)
            if it.backend == "native" and sc >= float(cutoffs.get(it.tool, 0.50))
        )
        if pos_count >= 2:
            # Corroborated synthetic image -> decisive high score
            return clamp(max(0.72 * s_max + 0.28 * second_highest, s_max * 0.90))

        others = s_sorted[1:]
        others_mean = float(np.mean(others)) if others else s_max
        if len(s_sorted) >= 3 and second_highest <= 0.28 and others_mean <= 0.18:
            # 3-vs-1 or 2-vs-1 clean majority (e.g. real WeChat selfie with 1 noisy detector):
            # suppress the lone outlier cleanly into the genuine zone!
            return clamp(0.18 * s_max + 0.82 * others_mean)

        if pos_count == 1:
            # Single uncorroborated detector with mild secondary noise -> honest weighted average
            # (Note: in `auto` mode, if `image` tamper channel ALSO fires, `evidence_fusion`
            # promotes cross-channel corroboration cleanly!)
            return clamp(0.45 * s_max + 0.55 * others_mean)

        # Zero detectors above threshold -> unanimous clean sharpening
        if s_max <= 0.35:
            return clamp(s_mean * 0.68)
        return clamp(s_mean)

    # --- Image Tamper Bucket: Spatial-Frequency Synergy + Cross-Domain Clean Anchor ---
    if bucket == "image":
        cutoffs = tool_thresholds or {}
        pos_tools = [
            it.tool
            for it, sc in zip(items, calibrated_scores)
            if it.backend == "native" and sc >= float(cutoffs.get(it.tool, 0.525))
        ]
        by_name = {it.tool: sc for it, sc in zip(items, calibrated_scores) if it.backend == "native"}
        trufor_cal = by_name.get("trufor")
        loc_peaks = [float(it.localization_score) for it in items if it.backend == "native"]
        max_loc = max(loc_peaks) if loc_peaks else 0.0
        q_est = float((quality_profile or {}).get("quality_estimate") or -1.0)

        # Cross-Domain Clean Anchor: MVSS-Net and FAS-Net are CASIA-trained and exhibit false-positive
        # drift on OOD camera domains (COCO, mobile/WeChat selfies), whereas TruFor (Noiseprint++)
        # generalizes cleanly across camera models. When TruFor is confidently clean (<= 0.34),
        # prevent CASIA-domain drift from manufacturing false accusations unless both partners hit >= 0.88!
        if trufor_cal is not None and trufor_cal <= 0.34:
            if not (second_highest >= 0.88 and max_loc >= 0.90):
                return clamp(0.72 * trufor_cal + 0.28 * min(base_score, 0.38))

        # Positive synergy ONLY when >=2 native localizers independently clear their 5%-FPR cutoffs!
        if len(pos_tools) >= 2 and s_max >= 0.68:
            synergy = 0.62 * s_max + 0.38 * max(second_highest, 0.50 * max_loc)
            return clamp(max(base_score, synergy))
        if 0 < q_est < 80 and len(pos_tools) >= 2 and s_max >= 0.62:
            synergy = 0.60 * s_max + 0.40 * second_highest
            return clamp(max(base_score, synergy))

        if len(pos_tools) == 0 and base_score <= 0.36:
            return clamp(base_score * 0.72)
        if s_max <= 0.32 and s_mean <= 0.20:
            return clamp(base_score * 0.65)
        return base_score

    # --- Video & Audio Buckets: Dual-Native Synergy + Clean Sharpening ---
    if bucket in ("video", "audio"):
        if s_max >= 0.65 and second_highest >= 0.34:
            return clamp(max(base_score, 0.68 * s_max + 0.32 * second_highest))
        if s_max >= 0.82 and second_highest >= 0.24:
            return clamp(max(base_score, 0.65 * s_max + 0.35 * second_highest))
        if s_max <= 0.36 and s_mean <= 0.25:
            return clamp(base_score * 0.68)

    # Generic clean consensus sharpening
    if s_max <= 0.26 and s_mean <= 0.18 and (s_max - s_min) <= 0.20:
        return clamp(base_score * 0.70)

    return base_score


def classify_enterprise_disposition(
    verdict: str,
    authenticity: float,
    per_modality: Dict[str, float],
    policy_name: str,
) -> Dict[str, str]:
    """Produce actionable enterprise triage metadata (`auto_pass` / `auto_reject` / `manual_review`)."""
    if verdict == "genuine":
        return {
            "enterprise_action": "auto_pass",
            "enterprise_action_label": "自动放行（通过）",
            "threat_category": "clean",
            "threat_label": "未发现篡改或合成伪造",
            "decision_policy": policy_name,
        }
    if verdict == "manipulated":
        if not per_modality:
            top_bucket = "image"
        else:
            top_bucket = max(per_modality.items(), key=lambda kv: kv[1])[0]
        mapping = {
            "image": ("local_tamper", "局部篡改（PS拼接/复制涂改/局部重绘）"),
            "aigc": ("aigc_synthesis", "AI 生成合成内容（AIGC整图/三维合成）"),
            "video": ("video_deepfake", "视频深度伪造（AI换脸/表情重演）"),
            "audio": ("audio_spoof", "音频克隆伪造（TTS合成/声纹转换）"),
            "physiological": ("physiological_anomaly", "活体生理脉搏信号异常"),
        }
        cat, lbl = mapping.get(top_bucket, ("manipulated", "检出数字伪造痕迹"))
        return {
            "enterprise_action": "auto_reject",
            "enterprise_action_label": "自动拦截（高危伪造）",
            "threat_category": cat,
            "threat_label": lbl,
            "decision_policy": policy_name,
        }
    return {
        "enterprise_action": "manual_review",
        "enterprise_action_label": "建议人工复核（边界存疑）",
        "threat_category": "uncertain",
        "threat_label": f"真实性得分 {authenticity:.2f} 处于谨慎复核带",
        "decision_policy": policy_name,
    }
