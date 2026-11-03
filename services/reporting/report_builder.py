"""Structured report construction from a forensic result."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List

from schemas.forensic_result import ForensicResult
from schemas.report import Report, ReportSection
from services.core.logging import get_logger

logger = get_logger(__name__)

MODALITY_LABEL = {
    "image": "图像篡改检测",
    "video": "视频 Deepfake 检测",
    "audio": "音频伪造检测",
    "physiological": "生理信号 (rPPG) 检测",
    "av": "音视频联合检测",
}

RISK_LABEL = {
    "minimal": "极低风险",
    "low": "低风险",
    "medium": "中风险",
    "high": "高风险",
    "critical": "极高风险",
    "inconclusive": "无法判定",
}

VERDICT_LABEL = {
    "genuine": "未发现篡改证据",
    "manipulated": "检出篡改证据",
    "inconclusive": "证据不足，无法判定",
}


def _reencode_banner(sensitivity: Dict[str, Any], quality: Dict[str, Any]) -> str | None:
    """Top-of-conclusion notice when input is outside the genuine-support scope."""
    sens = sensitivity or {}
    q = quality or {}
    try:
        qe = float(sens.get("quality") if sens.get("quality") is not None else q.get("quality_estimate") or -1)
    except (TypeError, ValueError):
        qe = -1.0
    try:
        gens = int(sens.get("encode_generations") or q.get("encode_generations") or 0)
    except (TypeError, ValueError):
        gens = 0
    tpr = sens.get("expected_tpr")
    out = bool(sens.get("out_of_support")) or gens >= 2 or (qe > 0 and qe < 80)
    if not out:
        return None
    # Worst-case (copy_move) is the runtime number; call out the specialty gap.
    tpr_txt = f"{float(tpr):.0%}" if tpr is not None else "约 25%"
    return (
        f"输入已重新编码"
        + (f"（估计世代≥{gens}）" if gens >= 2 else (f"（估计 q{qe:.0f}）" if qe > 0 else ""))
        + f"：按最差类别（复制粘贴）检出率约 {tpr_txt}；"
        "若为复制粘贴类篡改，重编码后检出率约 11%，阴性不构成排除"
    )


def _category_rate_bullets(sensitivity: Dict[str, Any]) -> List[str]:
    by_cat = sensitivity.get("by_category") or {}
    if not by_cat:
        return []
    labels = {"splice": "拼接", "copy_move": "复制粘贴"}
    lines = ["按类检出率（CASIA2 标定；运行期类别未知时取最差）："]
    for key in ("splice", "copy_move"):
        entry = by_cat.get(key) or {}
        if not isinstance(entry, dict) or not entry:
            continue
        clean = entry.get("clean")
        reenc = entry.get("reencoded")
        clean_txt = f"{float(clean):.0%}" if clean is not None else "—"
        reenc_txt = f"{float(reenc):.0%}" if reenc is not None else "—"
        lines.append(f"  · {labels.get(key, key)}：原件 {clean_txt} / 重编码 {reenc_txt}")
    return lines


def verdict_copy(verdict: str, sensitivity: Dict[str, Any] | None = None) -> str:
    """E2: verdict × sensitivity copy matrix."""
    sens = sensitivity or {}
    tpr = sens.get("expected_tpr")
    min_tpr = float(sens.get("min_tpr_for_genuine", 0.6))
    out_of_support = bool(sens.get("out_of_support"))
    if verdict == "genuine":
        if tpr is not None and float(tpr) >= min_tpr:
            return "未发现篡改证据"
        return (
            f"未发现篡改证据，但输入已重新编码"
            f"（实测检出率 ≈{float(tpr or 0):.0%}），不能据此排除篡改"
        )
    if verdict == "manipulated":
        return "判定为篡改"
    if out_of_support:
        return (
            "证据不足，无法判定；"
            "若为复制粘贴类篡改，重编码后检出率约 11%，阴性不构成排除"
        )
    return "证据不足，无法判定"


def build_report(result: ForensicResult) -> Report:
    """Assemble a :class:`Report` from the raw forensic result."""
    fusion = result.fusion
    sections: List[ReportSection] = []
    sensitivity = getattr(fusion, "sensitivity", None) or {}
    quality = getattr(fusion, "quality_profile", None) or {}

    # -- overview --------------------------------------------------------- #
    copy = verdict_copy(fusion.verdict, sensitivity if isinstance(sensitivity, dict) else None)
    banner = _reencode_banner(
        sensitivity if isinstance(sensitivity, dict) else {},
        quality if isinstance(quality, dict) else {},
    )
    overview_bullets = [
        f"真实性得分：{fusion.authenticity_score:.3f} / 1.000",
        f"判定：{VERDICT_LABEL.get(fusion.verdict, fusion.verdict)}",
        f"结论文案：{copy}",
        f"风险等级：{RISK_LABEL.get(fusion.risk_level.value, fusion.risk_level.value)}",
        f"结论置信度：{fusion.authenticity_score_confidence:.3f}",
        "跨算子一致性："
        + ("不适用（可用算子不足 2 项）" if fusion.agreement is None else f"{fusion.agreement:.3f}"),
        f"证据覆盖度：{fusion.coverage:.0%}（{fusion.n_usable}/{fusion.n_planned} 项计划算子）",
        f"分析耗时：{result.duration_ms} ms",
    ]
    if banner:
        overview_bullets.insert(0, f"【适用范围】{banner}")
    if fusion.inconclusive_reason:
        overview_bullets.insert(3 if not banner else 4, f"未能判定的原因：{fusion.inconclusive_reason}")
    if fusion.missing_tools:
        names = "、".join(item["tool"] for item in fusion.missing_tools[:8])
        overview_bullets.append(f"未产出证据的算子：{names}")
    if result.media:
        overview_bullets.insert(
            0,
            f"样本：{result.media.filename}"
            + (f"（{result.media.width}×{result.media.height}）" if result.media.width else ""),
        )
    sections.append(
        ReportSection(
            key="overview",
            title="总体结论",
            bullets=overview_bullets,
            body=_conclusion_text(
                fusion.authenticity_score,
                fusion.risk_level.value,
                fusion.verdict,
                sensitivity if isinstance(sensitivity, dict) else None,
            ),
            data={
                "authenticity_score": fusion.authenticity_score,
                "risk_level": fusion.risk_level.value,
                "confidence": fusion.authenticity_score_confidence,
                "agreement": fusion.agreement,
                "verdict_copy": copy,
            },
        )
    )

    # -- analysis narrative (reasoning layer) ----------------------------- #
    # Optional prose layer: it may only restate the numbers above. Any failure
    # (no key, timeout, ungrounded sentence) falls back to the template text, so
    # the report never degrades in correctness — only in wording.
    # Reuse the narrative produced during the job; only call the layer again
    # when the result predates it (old dumps, external callers).
    narrative: Dict[str, Any] = dict(getattr(result, "narrative", None) or {})
    if not narrative.get("conclusion"):
        try:
            from services.reasoning.narrator import narrate as _narrate

            narrative = _narrate(result) or {}
        except Exception as exc:  # pragma: no cover - defensive
            logger.warning("narrative layer failed: %s", exc)

    if narrative.get("conclusion"):
        narrative_bullets: List[str] = []
        for item in narrative.get("conclusion", [])[:3]:
            narrative_bullets.append(item)
        bodies: List[str] = []
        for key, title in (
            ("localization_note", "可疑区域解读"),
            ("consistency", "一致性分析"),
            ("limitations", "局限与不确定性"),
            ("review_points", "建议的人工复核"),
        ):
            lines = narrative.get(key) or []
            if lines:
                bodies.append(f"【{title}】" + " ".join(lines))
        sections.append(
            ReportSection(
                key="narrative",
                title="分析意见",
                bullets=narrative_bullets,
                body="\n".join(bodies),
                data={
                    "source": "narrative",
                    "dropped_lines": (narrative.get("_digest") or {}).get("dropped_lines", 0),
                },
            )
        )

    # -- E1: input quality profile ---------------------------------------- #
    q_bullets = []
    if quality:
        qe = quality.get("quality_estimate")
        qs = quality.get("quality_source") or "unknown"
        q_bullets.append(f"估计 JPEG 质量：{qe if qe is not None else '未知'}（来源 {qs}）")
        if quality.get("resample_score") is not None:
            q_bullets.append(f"重采样强度：{float(quality.get('resample_score') or 0):.3f}")
    else:
        q_bullets.append("未产出质量画像（无 conditioning 算子或未触发）")
    sections.append(
        ReportSection(
            key="input_quality",
            title="输入质量画像",
            bullets=q_bullets,
            data=dict(quality) if isinstance(quality, dict) else {},
        )
    )

    # -- E1: sensitivity -------------------------------------------------- #
    sens_bullets = []
    if sensitivity:
        tpr = sensitivity.get("expected_tpr")
        sens_bullets.append(
            f"检出灵敏度（运行期取最差类别）："
            f"{float(tpr):.0%}" if tpr is not None else "检出灵敏度：未知"
        )
        if sensitivity.get("band_label"):
            sens_bullets.append(f"编码档：{sensitivity.get('band_label')}")
        if sensitivity.get("encode_generations"):
            sens_bullets.append(f"估计编码世代：{sensitivity.get('encode_generations')}")
        if sensitivity.get("axis"):
            sens_bullets.append(f"灵敏度轴：{sensitivity.get('axis')}")
        if sensitivity.get("source"):
            sens_bullets.append(f"来源：{sensitivity.get('source')}")
        sens_bullets.extend(_category_rate_bullets(sensitivity if isinstance(sensitivity, dict) else {}))
        if tpr is not None and float(tpr) < float(sensitivity.get("min_tpr_for_genuine", 0.6)):
            sens_bullets.append("低于决断门槛：阴性不构成排除；genuine 徽标禁用")
            sens_bullets.append(
                "文案矩阵：copy_move × 重编码 → 该类篡改在重编码后检出率约 11%，阴性不构成排除"
            )
    else:
        sens_bullets.append("未写入灵敏度画像")
    sections.append(
        ReportSection(
            key="sensitivity",
            title="检出灵敏度",
            bullets=sens_bullets,
            data=dict(sensitivity) if isinstance(sensitivity, dict) else {},
        )
    )

    # -- per-modality ----------------------------------------------------- #
    modality_bullets: List[str] = []
    for bucket, score in fusion.per_modality.items():
        label = MODALITY_LABEL.get(bucket, bucket)
        modality_bullets.append(f"{label}：得分 {score:.3f}")
    if modality_bullets:
        sections.append(
            ReportSection(
                key="modality_breakdown",
                title="分维度评估",
                bullets=modality_bullets,
                data=fusion.per_modality,
            )
        )

    # -- tool results ----------------------------------------------------- #
    tool_rows = []
    for tool_result in result.tool_results:
        tool_rows.append(
            {
                "tool": tool_result.tool,
                "backend": tool_result.backend,
                "status": tool_result.status,
                "fake_score": round(tool_result.fake_score, 4),
                "localization_score": round(tool_result.localization_score, 4),
                "reliability": round(tool_result.reliability_score, 4),
                "latency_ms": tool_result.latency_ms,
                "artifacts": list(tool_result.artifacts),
                "warnings": list(tool_result.warnings),
            }
        )
    sections.append(
        ReportSection(
            key="tool_results",
            title="算子执行明细",
            bullets=[f"{row['tool']}：fake_score={row['fake_score']} reliability={row['reliability']}"
                     for row in tool_rows],
            data={"tools": tool_rows},
        )
    )

    # -- evidence chain --------------------------------------------------- #
    evidence_bullets = [
        f"[{item.step}] {item.title} — {item.description}" for item in result.evidence
    ]
    sections.append(
        ReportSection(
            key="evidence_chain",
            title="结构化证据链",
            bullets=evidence_bullets,
            data={
                "items": [item.model_dump(mode="json") for item in result.evidence],
            },
        )
    )

    # -- conflicts -------------------------------------------------------- #
    if result.conflicts:
        conflict_bullets = [
            f"{c.description}；处置：{c.resolution or '待人工复核'}" for c in result.conflicts
        ]
        sections.append(
            ReportSection(
                key="conflicts",
                title="证据冲突与二次验证",
                bullets=conflict_bullets,
                data={"conflicts": [c.model_dump(mode="json") for c in result.conflicts]},
            )
        )
    else:
        sections.append(
            ReportSection(
                key="conflicts",
                title="证据冲突与二次验证",
                bullets=["未检测到算子之间的显著结论冲突"],
            )
        )

    # -- timeline --------------------------------------------------------- #
    if result.timeline:
        sections.append(
            ReportSection(
                key="timeline",
                title="时间轴风险分布",
                bullets=[f"共 {len(result.timeline)} 个时间点记录"],
                data={"timeline": result.timeline},
            )
        )

    # -- physiological / audio details ----------------------------------- #
    for tool_result in result.tool_results:
        metrics = tool_result.metrics or {}
        if tool_result.tool in ("rppg", "rppg_toolbox", "pyvhr") and metrics:
            sections.append(
                ReportSection(
                    key="physiological",
                    title="生理信号分析",
                    bullets=[
                        f"心率估计：{metrics.get('bpm', 0)} BPM",
                        f"信噪比 SNR：{metrics.get('snr_db', 0)} dB",
                        f"信号质量：{metrics.get('quality_score', 0)}",
                        f"生理合理性：{metrics.get('physiological_plausibility', 0)}",
                    ],
                    data=metrics,
                )
            )
        if tool_result.tool == "aasist" and metrics:
            sections.append(
                ReportSection(
                    key="audio",
                    title="音频伪造分析",
                    bullets=[
                        f"AASIST fake_score：{tool_result.fake_score:.3f}",
                        f"频谱异常指标：{metrics.get('spectral_curvature', 0)}",
                        f"时长：{metrics.get('duration_sec', 0)} s",
                    ],
                    data=metrics,
                )
            )

    # -- E1: operator gate table ------------------------------------------ #
    try:
        from services.core.gates import decide as gate_decide

        gate_bullets = []
        gate_rows = []
        for tr in result.tool_results:
            d = gate_decide(tr.tool)
            if d.unevaluated:
                status = "未评估"
            elif d.passed:
                status = "通过"
            else:
                status = "辅助参考"
            gate_bullets.append(f"{tr.tool}：{status}" + (f"（{d.reason}）" if d.reason else ""))
            gate_rows.append(
                {
                    "tool": tr.tool,
                    "pass": d.passed,
                    "weight": d.weight,
                    "reason": d.reason,
                    "feature_only": bool(d.feature_only or (not d.passed and not d.unevaluated)),
                }
            )
        sections.append(
            ReportSection(
                key="operator_gates",
                title="算子准入表",
                bullets=gate_bullets or ["无算子结果"],
                data={"gates": gate_rows},
            )
        )
    except Exception as exc:  # pragma: no cover
        logger.warning("gate table skipped: %s", exc)

    # -- E1: evidence gaps ------------------------------------------------ #
    gap_bullets = []
    for item in fusion.missing_tools or []:
        gap_bullets.append(f"{item.get('tool')}: {item.get('reason') or item.get('status') or 'missing'}")
    if not gap_bullets:
        gap_bullets.append("计划算子均已产出可用证据")
    sections.append(
        ReportSection(
            key="evidence_gaps",
            title="证据缺口表",
            bullets=gap_bullets,
            data={"missing_tools": list(fusion.missing_tools or [])},
        )
    )

    # -- E1: manifest digest + scope -------------------------------------- #
    manifest_digest = None
    try:
        from pathlib import Path
        from services.core.config import get_settings

        man = get_settings().artifact_dir / result.job_id / "manifest.json"
        if man.exists():
            import json

            payload = json.loads(man.read_text(encoding="utf-8"))
            manifest_digest = payload.get("manifest_digest")
    except Exception:
        manifest_digest = None
    scope_bullets = [
        f"完整性摘要（manifest digest）：{manifest_digest or '（本任务未写入 manifest）'}",
        "适用边界：图像通道以 CASIA2 clean + jpeg_q50 为产品基线；"
        "视频/音频模态尚未标定，仅作为辅助参考并强制输出「无法判定」；"
        "AIGC 以 GenImage-tiny ≥224px 为标定。",
        "本报告不得替代有鉴定资质机构出具的鉴定意见。",
    ]
    sections.append(
        ReportSection(
            key="integrity_scope",
            title="完整性与适用边界",
            bullets=scope_bullets,
            data={"manifest_digest": manifest_digest},
        )
    )

    # -- artifacts -------------------------------------------------------- #
    if result.artifacts:
        sections.append(
            ReportSection(
                key="artifacts",
                title="可视化产物",
                bullets=[f"{name} → {uri}" for name, uri in result.artifacts.items()],
                data=result.artifacts,
            )
        )

    return Report(
        report_id=f"report-{result.job_id}",
        job_id=result.job_id,
        title="多模态数字取证分析报告",
        generated_at=datetime.now(timezone.utc).isoformat(),
        media=result.media,
        fusion=fusion,
        tool_results=result.tool_results,
        evidence=result.evidence,
        conflicts=result.conflicts,
        timeline=result.timeline,
        sections=sections,
        artifacts=result.artifacts,
    )


def _conclusion_text(
    authenticity: float,
    risk: str,
    verdict: str = "",
    sensitivity: Dict[str, Any] | None = None,
) -> str:
    if verdict == "inconclusive" or risk == "inconclusive":
        copy = verdict_copy("inconclusive", sensitivity)
        return (
            f"{copy}。"
            "可用检测方法不足、证据覆盖度偏低，或输入质量低于标定区间。"
            "请联系鉴定人补充检材或改由人工复核，不要将本记录直接用作免责结论。"
        )
    if verdict == "genuine":
        return verdict_copy("genuine", sensitivity) + "。如用于关键用途，仍建议保留原文件备查。"
    if authenticity >= 0.75:
        return (
            "综合多项检测，未发现明显的篡改或伪造痕迹，"
            "更像是真实内容。如用于关键用途，仍建议保留原文件备查。"
        )
    if authenticity >= 0.55:
        return (
            "没有发现决定性的伪造证据，但个别检测有轻度异常，"
            "建议结合原始文件和业务背景再人工看一眼。"
        )
    if authenticity >= 0.35:
        return (
            "不同检测方法给出的信号不完全一致，存在一定篡改/生成可能，"
            "建议人工复核后再下结论。"
        )
    return (
        "多项检测都指向该样本存在篡改或 AI 生成痕迹，"
        "建议立即保留原始文件，并进入人工复核流程。"
    )
