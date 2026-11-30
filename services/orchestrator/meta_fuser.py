"""Enterprise Meta-Fusion & Threat Attribution Engine (`meta_fuser`).

Enhances raw linear weighted averaging under enterprise decision policies
(`enterprise_balanced` and `enterprise_auto`) while keeping `forensic_strict`
100% unchanged for judicial / CI reproducibility:

1. **Corroborated Local-Tamper Synergy**: Rescues subtle small-area edits
   (e.g., modified digits on invoices/contracts or subtle copy-move) where
   one primary localizer has strong calibrated response + high localization peak
   and a second native localizer corroborates above the noise floor, preventing
   linear averaging from diluting the score into the `inconclusive` deadband.
2. **Unanimous Clean Consensus Sharpening**: When >=2 independent native
   operators unanimously report low suspicion (`max(s) <= 0.24`, `mean(s) <= 0.16`),
   sharpens authenticity cleanly out of the grey zone so normal enterprise
   uploads (including WeChat/WebP/mobile JPEGs) pass automatically.
3. **Structured Enterprise Disposition & Threat Attribution**: Tags every verdict
   with `enterprise_action` (`auto_pass` | `auto_reject` | `manual_review`) and
   `threat_category` (`clean` | `local_tamper` | `aigc_synthesis` |
   `video_deepfake` | `audio_spoof` | `uncertain`).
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
) -> float:
    """Apply non-linear corroborated meta-fusion under enterprise policies."""
    if policy_name in ("", "forensic_strict") or len(items) < 2 or not calibrated_scores:
        return base_score

    s_arr = np.asarray(calibrated_scores, dtype=np.float64)
    s_max = float(np.max(s_arr))
    s_min = float(np.min(s_arr))
    s_mean = float(np.mean(s_arr))
    s_sorted = sorted(calibrated_scores, reverse=True)
    second_highest = float(s_sorted[1]) if len(s_sorted) >= 2 else s_max

    # 1. Corroborated positive synergy (small-area splice / copy-move / subtle deepfake)
    if bucket == "image":
        loc_peaks = [float(it.localization_score) for it in items if it.backend == "native"]
        max_loc = max(loc_peaks) if loc_peaks else 0.0
        q_est = float((quality_profile or {}).get("quality_estimate") or -1.0)
        if s_max >= 0.78 and second_highest >= 0.42 and max_loc >= 0.65:
            # Strong localizer + corroborating partner -> prevent dilution into [0.48, 0.62]
            synergy = 0.62 * s_max + 0.38 * second_highest
            return clamp(max(base_score, synergy))
        if 0 < q_est < 80 and s_max >= 0.74 and second_highest >= 0.36:
            # Re-encoded image where FAS-Net / TruFor caught boundary trace
            synergy = 0.58 * s_max + 0.42 * second_highest
            return clamp(max(base_score, synergy))

    elif bucket in ("video", "audio"):
        if s_max >= 0.80 and second_highest >= 0.45:
            return clamp(max(base_score, 0.60 * s_max + 0.40 * second_highest))

    # 2. Unanimous clean consensus sharpening (reduces false inconclusive on clean traffic)
    if s_max <= 0.24 and s_mean <= 0.16 and (s_max - s_min) <= 0.18:
        return clamp(base_score * 0.78)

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
            "aigc": ("aigc_synthesis", "AI 生成合成内容（AIGC整图/视频生成）"),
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
