"""Evidence fusion: combine operator results into a defensible verdict.

The rules that matter (and that the first version got wrong):

1. **"Not measured" is not "no finding".** An operator that failed, timed out or
   was never registered contributes *nothing*; it must not be silently dropped
   from a weighted mean that then looks confident. The share of the planned
   operators that actually produced evidence is reported as ``coverage`` and
   gates the verdict.
2. **Fewer than two operators cannot "agree".** ``agreement`` is ``None`` in
   that case instead of the meaningless ``1.0`` the old code reported.
3. **A degraded (heuristic) operator is not as trustworthy as the native
   network it replaced.** ``trust`` from ``configs/thresholds.yaml`` scales the
   contribution, and the adapter layer already down-rates its ``reliability``.
4. **Localisation is a separate dimension, not a second vote.** The old
   ``max(fake_score, 0.9 * localisation)`` double-counted one observation and
   let a hot heat-map outvote a calibrated classifier. Localisation is now
   blended in with a small, fixed share.
5. **No evidence, no risk level.** When the run cannot decide, the verdict is
   ``inconclusive`` — never "medium risk, 50 % authentic".
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from schemas.forensic_result import FusionResult, Modality, RiskLevel, ToolResult
from services.core.config import get_settings
from services.core.logging import get_logger
from services.core.utils import clamp
from services.orchestrator import policy

logger = get_logger(__name__)

# Which modality bucket a tool contributes to.
MODALITY_OF_TOOL: Dict[str, str] = {
    "trufor": "image",
    "fasnet": "image",
    "mvssnet": "image",
    "psccnet": "image",
    "catnet": "image",
    "compression": "image",
    "fft": "image",
    "wavelet": "image",
    "noise": "image",
    "effort": "aigc",
    "spec_clip": "aigc",
    "npr": "aigc",
    "univfd": "aigc",
    "deepfakebench": "video",
    "video_temporal": "video",
    "optical_flow": "video",
    "temporal_consistency": "video",
    "rppg": "physiological",
    "rppg_toolbox": "physiological",
    "pyvhr": "physiological",
    "aasist": "audio",
    "lfcc_audio": "audio",
    "spectrogram": "audio",
}

MODALITY_LABEL_CN: Dict[str, str] = {
    "image": "图像篡改",
    "video": "视频伪造",
    "audio": "音频伪造",
    "physiological": "生理信号",
    "aigc": "AIGC 生成",
}

#: Weight of the localisation evidence inside a single operator's score.
LOCALISATION_SHARE = 0.2
#: Localisation from a heuristic fallback is an artefact of the fallback itself.
LOCALISATION_HEURISTIC_FACTOR = 0.5

#: Containers that never carry JPEG quantisation loss themselves. Used only to
#: avoid treating a lossless original as "unknown encoding history".
LOSSLESS_CONTAINERS = {"PNG", "TIFF", "TIF", "BMP"}

#: Containers whose loss is palette/colour quantisation (GIF, WebP). The JPEG
#: cues are blind to them, so they keep the conservative sensitivity.
PALETTE_CONTAINERS = {"GIF", "WEBP"}


def _settings_trust(backend: str) -> float:
    settings = get_settings()
    table = settings.thresholds.get("trust", {}) or {}
    default = 1.0 if backend in ("native", "") else 0.55
    return float(table.get(backend, default))


#: Metrics too large to carry into a report / API payload.
_BULKY_METRICS = {"block_best_q", "segment_profile", "timeline", "detail_energies"}


def _slim_profile(metrics: Dict[str, Any]) -> Dict[str, Any]:
    """Keep the conditioning profile small enough to serialise everywhere."""
    slim: Dict[str, Any] = {}
    for key, value in (metrics or {}).items():
        if key in _BULKY_METRICS:
            continue
        if isinstance(value, (list, tuple)) and len(value) > 64:
            continue
        if isinstance(value, dict):
            slim[key] = _slim_profile(value)
            continue
        slim[key] = value
    return slim


def conditioning_names() -> set:
    settings = get_settings()
    config = (settings.thresholds or {}).get("conditioning", {}) or {}
    return set(config.get("tools") or ["compression"])


def _condition_factors(
    profile: Dict[str, Any],
    tools: Sequence[str],
) -> Tuple[Dict[str, float], Dict[str, float], float]:
    """Reliability multipliers for localisation models, from the input profile.

    Returns ``(per_tool_factors, parts, combined)`` where ``parts`` breaks out
    the quality / resample contributions before the combined floor is applied.
    Multiplying two cues without a floor (q50≈0.74 × resample 0.75 ≈ 0.55) can
    push borderline cases into inconclusive with no way to attribute which cue
    did it — ``min_combined_factor`` caps that collapse.
    """
    settings = get_settings()
    config = (settings.thresholds or {}).get("conditioning", {}) or {}
    conditioned = set(config.get("conditioned_tools") or ["trufor", "mvssnet", "psccnet"])
    degraded_boost = {
        str(k): float(v) for k, v in (config.get("degraded_boost_tools") or {}).items()
    }
    min_quality = float(config.get("min_quality", 80))
    quality_penalty = float(config.get("quality_penalty", 0.65))
    resample_threshold = float(config.get("resample_threshold", 0.5))
    resample_penalty = float(config.get("resample_penalty", 0.75))
    use_resample = bool(config.get("use_resample_cue", False))
    min_combined = float(config.get("min_combined_factor", 0.55))

    empty_parts = {
        "quality_factor": 1.0,
        "resample_factor": 1.0,
        "product": 1.0,
        "floor": min_combined,
        "combined": 1.0,
    }
    if not profile:
        return {}, empty_parts, 1.0

    quality_factor = 1.0
    quality_t = 0.0
    quality = float(profile.get("quality_estimate") or -1.0)
    if 0 < quality < min_quality:
        # Linear ramp: TruFor EER 0.091@clean → 0.239@q70 → 0.259@q50.
        quality_t = clamp((min_quality - quality) / max(1.0, min_quality * 0.5))
        quality_factor = 1.0 - (1.0 - quality_penalty) * quality_t

    resample_factor = 1.0
    if use_resample:
        resample = float(
            profile.get("resample_score")
            or profile.get("geometry_score")
            or 0.0
        )
        if resample >= resample_threshold:
            resample_factor = resample_penalty

    product = clamp(quality_factor * resample_factor)
    combined = max(min_combined, product) if product < 1.0 else 1.0
    combined = clamp(combined)
    parts = {
        "quality_factor": round(quality_factor, 4),
        "resample_factor": round(resample_factor, 4),
        "product": round(product, 4),
        "floor": min_combined,
        "combined": round(combined, 4),
    }

    factors: Dict[str, float] = {}
    for tool in tools:
        if tool in conditioned:
            factors[tool] = round(combined, 4)
        elif tool in degraded_boost and quality_t > 0.0:
            factors[tool] = round(1.0 + (degraded_boost[tool] - 1.0) * quality_t, 4)
    return factors, parts, round(combined, 4)


def effective_fake(
    item: ToolResult,
    *,
    warnings_out: Optional[List[str]] = None,
    shrink: float = 1.0,
) -> float:
    """A single operator's tampering score, 0..1.

    Raw ``fake_score`` is mapped through ``configs/calibration.yaml`` first
    (identity when the tool has no entry — and that fact is recorded in
    ``warnings_out`` / fusion ``confidence_reasons``). Localisation only
    nudges the calibrated classifier; a heuristic backend gets its
    localisation evidence halved because the fallback localises by
    construction (see the ``noise``/``fft`` analysers).

    ``shrink`` pulls the score toward 0.5 when the input is outside the model's
    calibration range (compression conditioning). Shrinking matters: a uniform
    weight multiplier cancels out of a weighted mean, so it would change nothing
    but the reported weights — the honest way to say "less certain" is to move
    the score toward the decision boundary.
    """
    from eval.calibrate import apply_calibration

    fake, cal_warn = apply_calibration(item.tool, float(item.fake_score))
    if cal_warn and warnings_out is not None and cal_warn not in warnings_out:
        warnings_out.append(cal_warn)
    loc = float(item.localization_score)
    if item.backend and item.backend != "native":
        loc *= LOCALISATION_HEURISTIC_FACTOR
    blended = (1.0 - LOCALISATION_SHARE) * fake + LOCALISATION_SHARE * clamp(loc)
    if shrink < 1.0:
        blended = 0.5 + (blended - 0.5) * clamp(shrink)
    return clamp(blended)


def _split_results(
    results: Sequence[ToolResult],
) -> Tuple[List[ToolResult], List[Dict[str, str]]]:
    """Return (usable results, missing/degraded descriptions)."""
    usable: List[ToolResult] = []
    missing: List[Dict[str, str]] = []
    min_rel = policy.min_reliability()
    for result in results:
        status = (result.status or "ok").lower()
        if result.backend == "heuristic" and get_settings().model(result.tool).backend == "native":
            missing.append({"tool": result.tool, "status": "unavailable",
                            "reason": "检测模型未成功运行；备用规则仅作参考，不参与真假判断"})
            continue
        if status in ("ok", ""):
            # Conditioning operators are allowed to be less "reliable" by design:
            # a heavily degraded input is exactly when the profile matters, and
            # they never contribute a score anyway.
            if result.reliability_score < min_rel and result.role != "conditioning":
                missing.append(
                    {
                        "tool": result.tool,
                        "status": "low_reliability",
                        "reason": f"可信度 {result.reliability_score:.2f} 低于下限 {min_rel:.2f}",
                    }
                )
                continue
            usable.append(result)
            continue
        reason = (result.warnings or [""])[0]
        missing.append(
            {
                "tool": result.tool,
                "status": status,
                "reason": reason or status,
            }
        )
    return usable, missing


def _confidence_reasons(
    usable: List[ToolResult],
    agreement: Optional[float],
    mean_reliability: float,
    per_modality: Dict[str, float],
    coverage: float,
    n_planned: int,
    missing: List[Dict[str, str]],
    degraded: int,
) -> List[str]:
    reasons: List[str] = []
    reasons.append(f"{len(usable)}/{n_planned} 项计划内算子产出可用证据（覆盖度 {coverage:.0%}）")
    if agreement is None:
        reasons.append("可用算子不足 2 项，方法间一致性不适用")
    elif agreement >= 0.75:
        reasons.append(f"各算子结论基本一致（一致度 {agreement:.0%}）")
    elif agreement >= 0.5:
        reasons.append(f"各算子结论同向但存在差异（一致度 {agreement:.0%}）")
    else:
        reasons.append(f"各算子分歧较大（一致度 {agreement:.0%}），建议人工复核")
    reasons.append(f"平均可信度 {mean_reliability:.0%}")
    if degraded:
        reasons.append(f"{degraded} 项算子走降级路径，其权重已下调")
    if missing:
        names = "、".join(item["tool"] for item in missing[:6])
        reasons.append(f"未产出证据：{names}" + ("等" if len(missing) > 6 else ""))
    for bucket, score in sorted(per_modality.items()):
        label = MODALITY_LABEL_CN.get(bucket, bucket)
        reasons.append(f"「{label}」嫌疑约 {score:.0%}")
    return reasons


def _min_usable_required(
    usable: Sequence[ToolResult],
    table: Dict[str, Any],
) -> int:
    """Hard absolute floor: max of per-modality floors for buckets that appear."""
    if not usable:
        return int(table.get("default", 2))
    buckets = {
        MODALITY_OF_TOOL.get(r.tool, (r.modality or Modality.IMAGE).value) for r in usable
    }
    floors = [int(table.get(b, table.get("default", 2))) for b in buckets]
    return max(floors) if floors else int(table.get("default", 2))


def estimate_sensitivity(
    quality_profile: Dict[str, Any],
    active_buckets: Iterable[str],
    thresholds: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    """Expected hard-TPR given encode generation (primary) / quality (proxy).

    B3 cliff: first re-encode halves TPR (86% → ~46%), then the curve is flat
    through q80→q50 (~31–46%). Axis is encode generation, not "medium quality".
    """
    buckets = {str(b) for b in (active_buckets or [])}
    cfg = (thresholds or {}).get("sensitivity") or {}
    if not cfg or "image" not in buckets:
        return None

    profile = quality_profile or {}
    quality = float(profile.get("quality_estimate") or -1.0)
    try:
        generations = int(profile.get("encode_generations") or 0)
    except (TypeError, ValueError):
        generations = 0
    if generations <= 0:
        # The generation axis must come from a validated detector. The ghost
        # double-compression score is unvalidated and fires at 1.0 on single
        # encoded camera JPEGs, so promoting it to `generations = 2` silently
        # blocked every `genuine` verdict — clean originals included. It stays a
        # diagnostic; only an explicit operator report may set generations.
        generations = 0

    expected: Optional[float] = None
    matched: Optional[Dict[str, Any]] = None
    axis = "quality"

    gen_bands = [
        b
        for b in (cfg.get("encode_generation_bands") or [])
        if b.get("active", True) is not False
    ]
    if generations >= 2 and gen_bands:
        # Highest min_generations that still matches.
        gen_bands_sorted = sorted(
            gen_bands,
            key=lambda b: int(b.get("min_generations", 0)),
            reverse=True,
        )
        for band in gen_bands_sorted:
            try:
                need = int(band.get("min_generations", 0))
            except (TypeError, ValueError):
                continue
            if generations >= need:
                expected = float(band.get("hard_tpr", 0.0))
                matched = band
                axis = "encode_generations"
                break

    if expected is None:
        bands = cfg.get("bands") or []
        for band in bands:
            try:
                upper = float(band.get("max_quality", 101))
            except (TypeError, ValueError):
                continue
            if quality > 0 and quality <= upper:
                expected = float(band.get("hard_tpr", 0.0))
                matched = band
                break
    if expected is None:
        # Lossless container with no recoverable JPEG history: the pixels were
        # never recompressed, so this input sits in the calibrated regime even
        # though no quality figure exists. Treating it as "unknown" would ban
        # `genuine` for every TIFF/BMP/PNG original, including the lossless half
        # of the CASIA clean test set used to measure 90.7 / 79.4.
        container = str(profile.get("container_format") or "").upper()
        if quality <= 0 and generations == 0 and container in LOSSLESS_CONTAINERS:
            bands = cfg.get("bands") or []
            clean = next(
                (b for b in bands if float(b.get("max_quality", 101)) >= 101),
                None,
            )
            if clean is not None:
                expected = float(clean.get("hard_tpr", 0.0))
                matched = {"label": "无损容器（无 JPEG 历史）", "source": clean.get("source", "")}
                axis = "container_lossless"

    if expected is None:
        # Palette / colour-quantised containers (GIF, WebP): JPEG quality and
        # ghost analysis say nothing about them, so "encoding history unknown"
        # was the wrong story — the loss is palette quantisation, which is not
        # measurable by our JPEG cues and therefore stays conservative.
        if container in PALETTE_CONTAINERS:
            expected = float(cfg.get("unknown_quality_tpr", 0.0)) or None
            matched = {
                "label": f"{container} 调色板量化（无 JPEG 编码史）",
                "source": "conservative<palette-container>",
            }
        else:
            expected = float(cfg.get("unknown_quality_tpr", 0.0)) or None
            matched = {"label": "编码史未知", "source": "conservative-fallback"}

    out = {
        "quality": quality,
        "encode_generations": generations if generations > 0 else None,
        "expected_tpr": expected,
        "band_label": (matched or {}).get("label", ""),
        "source": (matched or {}).get("source", ""),
        "measured": bool((matched or {}).get("source")),
        "min_tpr_for_genuine": float(cfg.get("min_tpr_for_genuine", 0.6)),
        "axis": axis,
        "out_of_support": bool(
            generations >= 2 or (quality > 0 and quality < 80)
        ),
        # Report/UI only — runtime already uses worst-case bands above.
        "by_category": dict(cfg.get("by_category") or {}),
        "category_unknown_policy": str(
            cfg.get("category_unknown_policy") or "worst_case"
        ),
    }
    return out


def resolve_decision_band(
    thresholds: Dict[str, Any],
    active_buckets: Iterable[str] | None = None,
    quality_profile: Optional[Dict[str, Any]] = None,
) -> Tuple[float, float]:
    """Decision band by modality, optionally further narrowed by input quality.

    Legacy forms keep working::

        decision_band: [lo, hi]                      # every modality
        decision_band: {image: [...], default: ...}  # per modality

    The quality axis exists because a single image band is calibrated on clean
    input while the low-quality score distribution is shifted. On CASIA2 the
    fused ROC at q50 still reaches ~53 % TPR at a 2 % FA budget, but the
    clean-calibrated band only realises ~31 % — the deployed operating point, not
    the model, is the binding constraint::

        decision_band:
          image:
            default: [0.31, 0.59]
            by_quality:
              - {max_quality: 80, band: [0.31, 0.59], fa_target: 0.02}
    """
    cfg = thresholds.get("decision_band", [0.4, 0.6])
    if isinstance(cfg, (list, tuple)) and len(cfg) >= 2:
        return float(cfg[0]), float(cfg[1])
    if not isinstance(cfg, dict):
        return 0.4, 0.6

    buckets = {str(b) for b in (active_buckets or [])}
    if len(buckets) == 1:
        key = next(iter(buckets))
        entry = cfg.get(key) if key in cfg else cfg.get("default")
    else:
        entry = cfg.get("default")
    if entry is None:
        return 0.4, 0.6
    if isinstance(entry, (list, tuple)) and len(entry) >= 2:
        return float(entry[0]), float(entry[1])

    # Nested form: {"default": [...], "by_quality": [{max_quality, band}, ...]}
    band = entry.get("default") or [0.4, 0.6]
    quality = float((quality_profile or {}).get("quality_estimate") or -1.0)
    generations = (quality_profile or {}).get("encode_generations")
    for rule in entry.get("by_quality") or []:
        # Unknown quality must not silently inherit the degraded-input band.
        if quality <= 0:
            break
        try:
            max_quality = float(rule.get("max_quality", 101))
        except (TypeError, ValueError):
            continue
        min_generations = rule.get("min_generations")
        if quality > 0 and quality > max_quality:
            continue
        if min_generations is not None:
            if generations is None or float(generations) < float(min_generations):
                continue
        band = rule.get("band") or band
        break
    if isinstance(band, (list, tuple)) and len(band) >= 2:
        return float(band[0]), float(band[1])
    return 0.4, 0.6


def band_decision(
    authenticity: float,
    coverage: float,
    confidence: float,
    n_usable: int,
    min_coverage: float,
    band: Tuple[float, float],
    *,
    min_usable: int = 0,
    conf_floor: float = 0.3,
) -> Tuple[str, str]:
    """Band / coverage / confidence only — no sensitivity. Return (verdict, reason)."""
    if n_usable == 0:
        return "inconclusive", "没有任何算子产出可用证据"
    if min_usable > 0 and n_usable < min_usable:
        return (
            "inconclusive",
            f"可用算子仅 {n_usable} 项，低于决断门槛 {min_usable}，单算子结论不足以支撑",
        )
    if coverage < min_coverage:
        return (
            "inconclusive",
            f"证据覆盖度仅 {coverage:.0%}，低于判定阈值 {min_coverage:.0%}，结论不足以支撑",
        )
    if confidence < conf_floor:
        return "inconclusive", f"结论置信度仅 {confidence:.0%}，不足以支撑判定"
    if authenticity >= band[1]:
        return "genuine", ""
    if authenticity <= band[0]:
        return "manipulated", ""
    return "inconclusive", f"真实性得分 {authenticity:.2f} 落在不确定区间 {band[0]:.2f}–{band[1]:.2f}"


# Back-compat alias — prefer ``band_decision`` / ``decide_verdict``.
_decision = band_decision


def suppress_genuine_by_sensitivity(
    verdict: str,
    reason: str,
    sensitivity: Optional[Dict[str, Any]],
) -> Tuple[str, str]:
    """Downgrade ``genuine`` → ``inconclusive`` when expected_tpr is below floor.

    This is the product rule that forbids "未发现篡改" on re-encoded input.
    Every offline rescoring path must call this (via ``decide_verdict``), not
    re-implement it.
    """
    if verdict != "genuine" or not sensitivity or sensitivity.get("expected_tpr") is None:
        return verdict, reason
    min_tpr = float(sensitivity.get("min_tpr_for_genuine", 0.6))
    expected = float(sensitivity["expected_tpr"])
    if expected >= min_tpr:
        return verdict, reason
    gens = sensitivity.get("encode_generations")
    qv = float(sensitivity.get("quality") or 0)
    if gens and int(gens) >= 2:
        hist = f"多次重编码（估计世代≥{int(gens)}）"
    elif qv > 0 and qv < 80:
        hist = f"输入已重新编码（估计 q{qv:.0f}）"
    elif sensitivity.get("band_label"):
        hist = str(sensitivity.get("band_label"))
    else:
        hist = f"估计 q{qv:.0f}" if qv > 0 else "编码史未知"
    return (
        "inconclusive",
        f"{hist}：本类输入实测检出率约 {expected:.0%} "
        f"（最差类别 copy_move@重编码），低于决断门槛 {min_tpr:.0%}——"
        f"阴性不构成排除",
    )


def decide_verdict(
    authenticity: float,
    coverage: float,
    confidence: float,
    n_usable: int,
    *,
    band: Tuple[float, float],
    conf_floor: float = 0.3,
    min_coverage: float = 0.5,
    min_usable: int = 0,
    sensitivity: Optional[Dict[str, Any]] = None,
) -> Tuple[str, str]:
    """Unique entry: band decision → optional sensitivity suppression.

    ``fuse()`` and every eval/acceptance rescoring path must call this (or
    ``suppress_genuine_by_sensitivity`` after an unavoidable intermediate gate
    such as C1). Do not re-open ``apply_decision`` + hand-rolled sensitivity.
    """
    verdict, reason = band_decision(
        authenticity,
        coverage,
        confidence,
        n_usable,
        min_coverage,
        band,
        min_usable=min_usable,
        conf_floor=conf_floor,
    )
    return suppress_genuine_by_sensitivity(verdict, reason, sensitivity)


def fuse(
    results: List[ToolResult],
    planned: Optional[Iterable[str]] = None,
    *,
    analysis_mode: Optional[str] = None,
    decision_policy: Optional[str] = None,
) -> FusionResult:
    """Fuse tool results into a global verdict."""
    settings = get_settings()
    thresholds = settings.thresholds or {}
    modality_weights = thresholds.get("modality_weights", {}) or {}
    min_coverage = float(thresholds.get("min_coverage", 0.5))
    min_usable_table = thresholds.get("min_usable_for_decisive") or {}
    unvalidated_conf = float(thresholds.get("unvalidated_decisive_confidence", 0.75))
    validated_conf = float(thresholds.get("decisive_confidence", 0.3))

    from services.core.gates import (
        decide as gate_decide,
        modality_decisive_allowed,
        modality_validated,
    )

    planned_list = list(planned) if planned is not None else [r.tool for r in results]

    # Gate first: failed tools stay visible (feature-only) but never dilute
    # coverage or the fused score.
    gated_tools: List[Dict[str, Any]] = []
    gated_results: List[ToolResult] = []
    fusion_pool: List[ToolResult] = []
    for result in results:
        # A camera-looking generated image can be pristine (no local edit).
        # Localisation negatives therefore cannot refute generation evidence.
        outside_task = (
            analysis_mode == "aigc"
            and MODALITY_OF_TOOL.get(result.tool) not in ("aigc", "audio")
            and result.tool not in conditioning_names()
        )
        if outside_task:
            gated_tools.append({"tool": result.tool, "pass": False, "weight": 0.0,
                                "feature_only": True, "reason": "局部修改检查仅供参考，不参与 AI 生成判断"})
            gated_results.append(result)
            continue
        decision = gate_decide(result.tool)
        if not decision.passed:
            gated_tools.append(decision.to_dict())
            gated_results.append(result)
            continue
        fusion_pool.append(result)

    planned_for_fusion = [t for t in planned_list if gate_decide(t).passed]
    if analysis_mode == "aigc":
        planned_for_fusion = [t for t in planned_for_fusion
                              if MODALITY_OF_TOOL.get(t) in ("aigc", "audio") or t in conditioning_names()]
    usable, missing = _split_results(fusion_pool)

    # Conditioning operators describe the input; they never enter the score,
    # the coverage denominator or the agreement calculation.
    cond_names = conditioning_names()
    conditioning = [r for r in usable if r.role == "conditioning" or r.tool in cond_names]
    conditioning_ids = {id(r) for r in conditioning}
    evidence = [r for r in usable if id(r) not in conditioning_ids]

    quality_profile: Dict[str, Any] = {}
    for item in conditioning:
        quality_profile = {**_slim_profile(item.metrics or {}), **quality_profile}
    quality_profile.pop("role", None)
    condition_factors, condition_factor_parts, condition_factors_combined = _condition_factors(
        quality_profile, [r.tool for r in evidence]
    )

    planned_evidence = [t for t in planned_for_fusion if t not in cond_names]
    n_planned = max(len(planned_evidence), len(evidence))
    coverage = len(evidence) / n_planned if n_planned else 0.0
    min_usable = _min_usable_required(evidence, min_usable_table)

    if not evidence:
        return FusionResult(
            authenticity_score=0.5,
            authenticity_score_confidence=0.0,
            risk_level=RiskLevel.INCONCLUSIVE,
            verdict="inconclusive",
            coverage=round(coverage, 6),
            n_usable=0,
            n_planned=n_planned,
            n_conditioning=len(conditioning),
            quality_profile=quality_profile,
            condition_factors=condition_factors,
            condition_factor_parts=condition_factor_parts,
            condition_factors_combined=condition_factors_combined,
            inconclusive_reason="没有任何算子产出可用证据",
            missing_tools=missing,
            gated_tools=gated_tools,
            agreement=None,
            low_independence=True,
            min_usable_required=min_usable,
            confidence_reasons=["本次没有可用的检测结果，无法给出结论"],
        )

    by_modality: Dict[str, List[ToolResult]] = {}
    for result in evidence:
        bucket = MODALITY_OF_TOOL.get(result.tool, (result.modality or Modality.IMAGE).value)
        by_modality.setdefault(bucket, []).append(result)

    per_modality: Dict[str, float] = {}
    contributions: List[Dict[str, Any]] = []
    modality_scores: List[Tuple[str, float, float]] = []
    calibration_warnings: List[str] = []

    # Resolve active decision policy preset (forensic_strict | enterprise_balanced | enterprise_auto)
    # Note: default remains ``forensic_strict`` when caller does not specify ``decision_policy``
    # so judicial / CI regression suites remain 100% deterministic; enterprise API & Web UI
    # explicitly pass ``decision_policy`` (defaulting to ``enterprise_balanced``).
    policy_name = (decision_policy or "forensic_strict").strip().lower()
    policy_presets = thresholds.get("decision_policy_presets") or {}
    active_preset = policy_presets.get(policy_name) if policy_name in policy_presets else None

    for bucket, items in by_modality.items():
        total_weight = 0.0
        acc = 0.0
        scores = [
            effective_fake(
                item,
                warnings_out=calibration_warnings,
                shrink=min(1.0, condition_factors.get(item.tool, 1.0)),
            )
            for item in items
        ]
        for item, score in zip(items, scores):
            gate_w = gate_decide(item.tool).weight
            trust = _settings_trust(item.backend)
            cond = condition_factors.get(item.tool, 1.0)
            weight = gate_w * max(item.reliability_score, 0.01) * trust * cond
            acc += score * weight
            total_weight += weight
            contributions.append(
                {
                    "tool": item.tool,
                    "modality": bucket,
                    "fake_score": round(score, 6),
                    "reliability": round(item.reliability_score, 6),
                    "reliability_effective": round(min(1.0, item.reliability_score * cond), 6),
                    "trust": round(trust, 3),
                    "condition_factor": cond,
                    "weight": round(weight, 6),
                    "contribution": round(score * weight, 6),
                    "backend": item.backend,
                    "role": "evidence",
                    "feature_only": False,
                }
            )
        if total_weight <= 0:
            continue
        # AIGC: one *calibrated* generative hit is enough (max). Raw/uncalibrated
        # scores must never enter that max — fall back to the reliability-weighted
        # mean so the noisiest uncalibrated operator cannot dominate (A3).
        if bucket == "aigc":
            from eval.calibrate import tool_entry as _cal_entry

            all_calibrated = all(
                bool((_cal_entry(it.tool) or {}).get("calibrated")) for it in items
            )
            score = (
                float(max(scores))
                if all_calibrated and scores
                else float(acc / total_weight)
            )
            if active_preset is not None and all_calibrated and scores:
                from services.orchestrator.meta_fuser import refine_bucket_score

                score = refine_bucket_score(
                    bucket,
                    float(score),
                    items,
                    scores,
                    quality_profile,
                    policy_name,
                    tool_thresholds=thresholds.get("tool_thresholds") or {},
                )
        else:
            score = acc / total_weight
            if active_preset is not None:
                from services.orchestrator.meta_fuser import refine_bucket_score

                score = refine_bucket_score(
                    bucket,
                    float(score),
                    items,
                    scores,
                    quality_profile,
                    policy_name,
                    tool_thresholds=thresholds.get("tool_thresholds") or {},
                )
        per_modality[bucket] = round(float(score), 6)
        modality_scores.append((bucket, float(score), float(modality_weights.get(bucket, 1.0))))

    # Auxiliary rows: listed for transparency, contribute no weight.
    for item in gated_results:
        if (item.status or "ok").lower() not in ("ok", ""):
            continue
        bucket = MODALITY_OF_TOOL.get(item.tool, (item.modality or Modality.IMAGE).value)
        score = effective_fake(item)
        contributions.append(
            {
                "tool": item.tool,
                "modality": bucket,
                "fake_score": round(score, 6),
                "reliability": round(item.reliability_score, 6),
                "trust": 0.0,
                "weight": 0.0,
                "contribution": 0.0,
                "backend": item.backend,
                "feature_only": True,
            }
        )

    total_mod_weight = sum(w for _, _, w in modality_scores) or 1.0
    combined_fake = sum(score * w for _, score, w in modality_scores) / total_mod_weight
    orthogonal_av = "video" in per_modality and "audio" in per_modality
    if analysis_mode == "auto" and "image" in per_modality and "aigc" in per_modality:
        # In unified auto mode, local tampering and whole-image AIGC are orthogonal threats:
        # a clean AI-generated image has image≈0, aiga≈0.98; a real camera splice has image≈0.95, aigc≈0.
        # Taking max prevents two orthogonal channels from cancelling each other out into inconclusive!
        combined_fake = max(float(per_modality["image"]), float(per_modality["aigc"]))
    elif orthogonal_av:
        # In AV clips, visual face-swap and audio voice-cloning are orthogonal attack surfaces:
        # a deepfake face with genuine voice (or real video dubbed with TTS) must not cancel out!
        v_score = float(per_modality["video"])
        a_score = float(per_modality["audio"])
        if max(v_score, a_score) >= 0.62:
            combined_fake = max(v_score, a_score)
    authenticity = clamp(1.0 - combined_fake)

    tool_scores = [effective_fake(r) for r in evidence]
    agreement: Optional[float] = None
    if analysis_mode == "auto" and "image" in per_modality and "aigc" in per_modality:
        dom_bucket = "aigc" if float(per_modality["aigc"]) >= float(per_modality["image"]) else "image"
        dom_scores = [effective_fake(r) for r in by_modality.get(dom_bucket, [])]
        if len(dom_scores) >= 2:
            agreement = clamp(1.0 - (max(dom_scores) - min(dom_scores)))
        elif len(tool_scores) >= 2:
            agreement = clamp(1.0 - (max(tool_scores) - min(tool_scores)))
    elif orthogonal_av:
        dom_bucket = "audio" if float(per_modality["audio"]) >= float(per_modality["video"]) else "video"
        dom_scores = [effective_fake(r) for r in by_modality.get(dom_bucket, [])]
        if len(dom_scores) >= 2:
            agreement = clamp(1.0 - (max(dom_scores) - min(dom_scores)))
        elif len(tool_scores) >= 2:
            agreement = clamp(1.0 - (max(tool_scores) - min(tool_scores)))
    elif len(tool_scores) >= 2:
        agreement = clamp(1.0 - (max(tool_scores) - min(tool_scores)))
    low_independence = len(evidence) < 3

    mean_reliability = float(np.mean([r.reliability_score for r in evidence]))
    agreement_term = agreement if agreement is not None else 0.5
    confidence = clamp(
        0.40 * coverage
        + 0.30 * mean_reliability
        + 0.20 * agreement_term
        + 0.10 * min(1.0, len(evidence) / 4.0)
    )

    n_consistent = sum(1 for r in evidence if policy.is_positive(r))
    n_conflicting = len(evidence) - n_consistent

    # Modalities that still carry unvalidated operators need a higher bar.
    active_buckets = {
        MODALITY_OF_TOOL.get(r.tool, (r.modality or Modality.IMAGE).value) for r in evidence
    }
    has_unvalidated = any(not modality_validated(b) for b in active_buckets)
    blocked_buckets = sorted(
        b for b in active_buckets if not modality_decisive_allowed(b)
    )
    conf_floor = unvalidated_conf if has_unvalidated else validated_conf
    band = resolve_decision_band(thresholds, active_buckets, quality_profile)
    if active_preset:
        if active_buckets == {"image"} and active_preset.get("image_band"):
            band = (float(active_preset["image_band"][0]), float(active_preset["image_band"][1]))
        elif active_buckets == {"aigc"} and active_preset.get("aigc_band"):
            band = (float(active_preset["aigc_band"][0]), float(active_preset["aigc_band"][1]))
        elif active_buckets == {"video"} and active_preset.get("video_band"):
            band = (float(active_preset["video_band"][0]), float(active_preset["video_band"][1]))
        elif active_buckets == {"audio"} and active_preset.get("audio_band"):
            band = (float(active_preset["audio_band"][0]), float(active_preset["audio_band"][1]))
        elif active_buckets == {"video", "audio"}:
            dom = "audio" if float(per_modality.get("audio", 0.0)) >= float(per_modality.get("video", 0.0)) else "video"
            key = f"{dom}_band"
            if active_preset.get(key):
                band = (float(active_preset[key][0]), float(active_preset[key][1]))
        elif analysis_mode == "auto" and active_buckets == {"image", "aigc"} and active_preset.get("image_band"):
            band = (float(active_preset["image_band"][0]), float(active_preset["image_band"][1]))

    # Band first; C1 may force inconclusive; then the shared sensitivity gate.
    # Sensitivity MUST go through suppress_genuine_by_sensitivity / decide_verdict
    # — never a parallel copy in eval scripts.
    verdict, inconclusive_reason = band_decision(
        authenticity,
        coverage,
        confidence,
        len(evidence),
        min_coverage,
        band,
        min_usable=min_usable,
        conf_floor=conf_floor,
    )

    # Max aggregation is useful for recall, but one outlier is not corroboration.
    # Preserve the suspicious evidence for review instead of labelling a real
    # photograph synthetic on one detector's response alone — UNLESS in `auto` mode
    # the spatial-frequency tamper channel independently convicts or cross-corroborates!
    if verdict == "manipulated" and "aigc" in active_buckets:
        required = int(thresholds.get("aigc_min_positive_methods", 2))
        cutoffs = thresholds.get("tool_thresholds", {}) or {}
        aigc_positive = {
            r.tool
            for r in by_modality.get("aigc", [])
            if r.backend == "native" and effective_fake(r) >= float(cutoffs.get(r.tool, 0.5))
        }
        image_positive = {
            r.tool
            for r in by_modality.get("image", [])
            if r.backend == "native"
            and effective_fake(r, shrink=min(1.0, condition_factors.get(r.tool, 1.0)))
            >= float(cutoffs.get(r.tool, 0.5))
        }
        img_score = float(per_modality.get("image", 0.0))
        img_independently_convicts = (
            analysis_mode == "auto"
            and "image" in active_buckets
            and img_score >= (1.0 - float(band[0]))
        )
        cross_channel_corroborated = (
            analysis_mode == "auto"
            and len(aigc_positive) >= 1
            and len(image_positive) >= 1
            and max(float(per_modality.get("aigc", 0.0)), img_score) >= (1.0 - float(band[0]))
        )
        if (
            len(aigc_positive) < required
            and not img_independently_convicts
            and not cross_channel_corroborated
        ):
            verdict = "inconclusive"
            inconclusive_reason = (
                "仅有单一检测方法提示生成痕迹，其他方法未能相互印证；"
                "暂不能认定为 AI 生成，请结合原始文件复核"
            )

    # C1: unvalidated / decisive_allowed=false modalities may never issue a
    # hard genuine/manipulated call. Evidence rows stay in the report.
    if blocked_buckets and verdict in ("genuine", "manipulated"):
        labels = "、".join(MODALITY_LABEL_CN.get(b, b) for b in blocked_buckets)
        inconclusive_reason = (
            f"含未在真实语料上验证的模态（{labels}），"
            f"不得给出决断结论；证据条目仍保留供参考"
        )
        verdict = "inconclusive"

    sensitivity = estimate_sensitivity(quality_profile, active_buckets, settings.thresholds or {})
    if active_preset and sensitivity:
        sensitivity = dict(sensitivity)
        if active_preset.get("min_tpr_for_genuine") is not None:
            sensitivity["min_tpr_for_genuine"] = float(active_preset["min_tpr_for_genuine"])

    allow_reenc_pass = False
    if active_preset and active_preset.get("allow_reencoded_high_conf_genuine") and verdict == "genuine":
        q_est = float(quality_profile.get("quality_estimate") or -1.0)
        min_q = float(active_preset.get("reencoded_genuine_min_quality", 58.0))
        min_a = float(active_preset.get("reencoded_genuine_min_auth", 0.78))
        min_ag = float(active_preset.get("reencoded_genuine_min_agreement", 0.78))
        if (q_est <= 0 or q_est >= min_q) and authenticity >= min_a and (agreement is None or agreement >= min_ag):
            allow_reenc_pass = True

    if not allow_reenc_pass:
        verdict, inconclusive_reason = suppress_genuine_by_sensitivity(
            verdict, inconclusive_reason, sensitivity
        )

    try:
        from services.orchestrator.meta_fuser import classify_enterprise_disposition

        quality_profile = dict(quality_profile)
        quality_profile["enterprise_triage"] = classify_enterprise_disposition(
            verdict, authenticity, per_modality, policy_name
        )
    except Exception:
        pass

    if verdict == "inconclusive":
        risk = RiskLevel.INCONCLUSIVE
    else:
        risk = RiskLevel(policy.risk_level(authenticity))

    degraded = sum(1 for r in evidence if r.backend and r.backend != "native")
    reasons = _confidence_reasons(
        evidence,
        agreement,
        mean_reliability,
        per_modality,
        coverage,
        n_planned,
        missing,
        degraded,
    )
    if conditioning:
        quality = float(quality_profile.get("quality_estimate") or -1.0)
        resample = float(quality_profile.get("resample_score") or 0.0)
        use_resample = bool(
            (settings.thresholds or {}).get("conditioning", {}).get("use_resample_cue", False)
        )
        parts = []
        if quality > 0:
            parts.append(f"估计 JPEG 质量 ≈{quality:.0f}")
        if use_resample and resample >= 0.3:
            parts.append(f"重采样强度 {resample:.2f}")
        if parts:
            applied = {k: v for k, v in condition_factors.items() if v < 0.999}
            suffix = (
                "，定位类算子权重已下调（"
                + "、".join(f"{k}×{v:.2f}" for k, v in sorted(applied.items()))
                + "）"
                if applied
                else ""
            )
            reasons.append("输入质量画像：" + "，".join(parts) + suffix)
            qf = float(condition_factor_parts.get("quality_factor") or 1.0)
            rf = float(condition_factor_parts.get("resample_factor") or 1.0)
            if qf < 0.999 or rf < 0.999:
                floored = float(condition_factor_parts.get("product") or 1.0) + 1e-9 < float(
                    condition_factor_parts.get("combined") or 1.0
                )
                reasons.append(
                    "条件因子分解：质量×"
                    f"{qf:.2f} · 几何×{rf:.2f} → 合并 "
                    f"{condition_factors_combined:.2f}"
                    + ("（已触达下限）" if floored else "")
                )
    # ``low_independence`` stays in the structured payload (it lowers confidence
    # and is shown as a badge), but the sentence was pure noise in the UI.
    unvalidated_modalities = (
        [b for b in sorted(active_buckets) if not modality_validated(b)]
        if has_unvalidated
        else []
    )
    if blocked_buckets:
        reasons.append(
            f"含未验证模态（{'、'.join(MODALITY_LABEL_CN.get(b, b) for b in blocked_buckets)}），"
            f"已强制 inconclusive（decisive_allowed=false）"
        )
    elif unvalidated_modalities:
        reasons.append(
            f"含未验证模态（{'、'.join(MODALITY_LABEL_CN.get(b, b) for b in unvalidated_modalities)}），"
            f"决断置信度门槛提高到 {unvalidated_conf:.0%}"
        )
    if gated_tools:
        names = "、".join(g["tool"] for g in gated_tools[:6])
        reasons.append(f"{len(gated_tools)} 项算子作为辅助参考（不参与加权）：{names}")
    if calibration_warnings:
        reasons.extend(calibration_warnings)
    if inconclusive_reason:
        reasons.insert(0, f"结论不足以判定：{inconclusive_reason}")

    return FusionResult(
        authenticity_score=round(authenticity, 6),
        authenticity_score_confidence=round(confidence, 6),
        risk_level=risk,
        verdict=verdict,
        coverage=round(coverage, 6),
        n_usable=len(evidence),
        n_planned=n_planned,
        n_conditioning=len(conditioning),
        quality_profile=quality_profile,
        condition_factors=condition_factors,
        sensitivity=sensitivity or {},
        condition_factor_parts=condition_factor_parts,
        condition_factors_combined=condition_factors_combined,
        inconclusive_reason=inconclusive_reason,
        missing_tools=missing,
        gated_tools=gated_tools,
        per_modality=per_modality,
        weighted_contributions=sorted(
            contributions, key=lambda c: c["contribution"], reverse=True
        ),
        agreement=None if agreement is None else round(agreement, 6),
        low_independence=low_independence,
        min_usable_required=min_usable,
        unvalidated_modalities=unvalidated_modalities,
        n_consistent=n_consistent,
        n_conflicting=n_conflicting,
        confidence_reasons=reasons,
    )
