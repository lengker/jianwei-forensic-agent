"""Analytical narrative built from the platform's own evidence digest.

The narrator exists to fix a real weakness of the deterministic output: a table
of numbers plus「证据不足」 tells an examiner *what* the operators said but not
*why* they disagree or *what to do next*. A language model is good at exactly
that.

Non-negotiables, because this text goes into an evidence report:

1. **It cannot change the decision.** Numbers, verdict and confidence come from
   the fusion layer; the narrator may only restate them.
2. **No fabricated figures.** Every number in the output must be traceable to the
   digest (with a tolerance); sentences that invent a number are dropped.
3. **No new operators or methods.** Only the registered operators that actually ran.
4. **No model/tool self-reference.** The text reads as the examiner's analysis;
   provenance is recorded machine-side in ``manifest.json`` (``extra.narrative``),
   never in the report body.
5. **Always degradable.** No key, timeout, or a guard rejection → the template
   narrative is used instead, and the job still completes.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from schemas.forensic_result import ForensicResult
from services.core.logging import get_logger
from services.reasoning import llm_client

logger = get_logger(__name__)

TOOL_LABEL_CN: Dict[str, str] = {
    "trufor": "图像篡改定位",
    "fasnet": "频域伪影分割",
    "mvssnet": "多视角篡改检测",
    "psccnet": "像素级拼接检测",
    "fft": "频谱异常分析",
    "wavelet": "纹理异常分析",
    "noise": "噪声一致性检查",
    "compression": "输入质量画像与溯源",
    "effort": "AIGC 生成检测",
    "spec_clip": "频空联合生成检测",
    "npr": "生成伪影残差检测",
    "univfd": "通用伪造判别",
    "deepfakebench": "视频伪造检测",
    "video_temporal": "视频时序伪影检测",
    "optical_flow": "光流一致性",
    "temporal_consistency": "时序一致性",
    "rppg": "生理信号（rPPG）",
    "pyvhr": "远程心率估计",
    "aasist": "音频伪造检测",
    "lfcc_audio": "线性频谱相位鉴伪",
    "spectrogram": "声谱分析",
}

#: Phrases that would reveal the drafting aid. The report must read as one voice.
FORBIDDEN_PATTERNS = [
    r"\bAI\b", r"\bA\.I\.", r"人工智能", r"大模型", r"语言模型", r"LLM",
    r"ChatGPT", r"GPT", r"DeepSeek", r"Claude", r"通义", r"文心", r"豆包",
    r"生成式", r"自动生成", r"本文由", r"以上内容由",
]

SYSTEM_PROMPT = (
    "你是一名数字图像取证分析员，负责把检测系统给出的结构化证据整理成可直接入库的"
    "分析意见。你的读者是法官、律师和同行鉴定人。\n"
    "硬性约束：\n"
    "1. 只能使用输入 JSON 中出现的数字、算子名称和结论；不得引入任何新数字、新算子、"
    "新方法或新结论。\n"
    "2. 不得改变判定结果：verdict、authenticity、confidence 必须与输入完全一致。\n"
    "3. 数值必须原样引用（最多保留两位小数），不得换算、四舍五入成新值或估算。\n"
    "4. 语言客观克制，不使用'显然''肯定''绝对'等断言词；结论不确定时明确写出不确定的"
    "原因与需要人工复核的具体事项。\n"
    "5. 只输出 JSON，字段固定为 conclusion、consistency、limitations、review_points，"
    "每项为字符串数组（review_points 为可执行的复核动作，最多 4 条）。\n"
    "6. 不要提及分析过程使用了何种工具、算法或辅助系统，只陈述证据与推断。\n"
)


#: Internal identifiers the report must never expose. A sentence that still
#: carries one after substitution is dropped: "fake_score=0.956" and
#: "out_of_support=true" are developer vocabulary, not forensic findings.
INTERNAL_TOKEN_PATTERN = re.compile(
    r"(fake_score|localization_score|reliability\s*=|expected_tpr|out_of_support|"
    r"n_usable|n_planned|encode_generations|quality_estimate|quality_source|"
    r"copy_move|splice|inconclusive|genuine|manipulated|json|trufor|mvssnet|"
    r"psccnet|effort|univfd|npr|aasist|\bfft\b|wavelet|spectrogram)",
    re.IGNORECASE,
)

#: Plain-language substitutions applied before the residual check.
TERM_REWRITES = [
    (r"inconclusive", "无法判定"),
    (r"genuine", "未发现篡改证据"),
    (r"manipulated", "检出篡改证据"),
    (r"copy[_ ]?move", "复制粘贴"),
    (r"splice", "拼接"),
    (r"expected[_ ]?tpr", "参考检出率"),
    (r"fake[_ ]?score", "伪造嫌疑"),
    (r"reliability", "可信度"),
    (r"n_usable", "可用检验项"),
    (r"n_planned", "计划检验项"),
    (r"quality_estimate", "估计质量"),
    (r"encode_generations", "编码世代"),
    (r"out_of_support", "超出支持范围"),
    (r"JSON", "结构化结果"),
    (r"(?<=严重度\s)medium", "中等"),
    (r"(?<=严重度\s)high", "较高"),
    (r"(?<=严重度\s)low", "较低"),
    (r"(?<![A-Za-z])medium(?![A-Za-z])", "中等"),
    (r"(?<![A-Za-z])high(?![A-Za-z])", "较高"),
    (r"(?<![A-Za-z])low(?![A-Za-z])", "较低"),
]


def _num(value: Any) -> Optional[float]:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def render_prompt_view(digest: Dict[str, Any]) -> str:
    """Chinese, jargon-free rendering of the digest for the prompt.

    Feeding raw JSON invited the model to copy internal key names into the
    report ("fake_score=0.956，expected_tpr 仅 0.111"). The prompt now carries
    only what may legally appear in the text.
    """
    lines: List[str] = []
    media = digest.get("media") or {}
    lines.append(
        f"检材：{media.get('width')}×{media.get('height')} 图像，容器 {media.get('container') or '未知'}"
    )
    lines.append(
        f"综合判定：{VERDICT_TEXT.get(digest['verdict'], digest['verdict'])}；"
        f"真实性得分 {digest['authenticity']}；结论置信度 {digest['confidence']}"
    )
    if digest.get("inconclusive_reason"):
        lines.append(f"未能判定的原因：{digest['inconclusive_reason']}")
    lines.append(
        f"证据覆盖：{digest['n_usable']}/{digest['n_planned']} 项计划检验项产出可用证据"
    )
    agreement = digest.get("agreement")
    lines.append(
        "跨检验项一致度：不适用（可用项不足 2 项）" if agreement is None
        else f"跨检验项一致度：{agreement}"
    )
    quality = digest.get("quality") or {}
    estimate = quality.get("quality_estimate")
    has_estimate = isinstance(estimate, (int, float)) and estimate > 0
    generations = quality.get("encode_generations")
    if has_estimate:
        lines.append(
            f"输入质量：估计质量 {estimate}（来源 {quality.get('quality_source') or '未知'}）"
            + (f"，编码世代 {generations}" if generations else "")
        )
    elif quality:
        # -1 is the "unknown" sentinel; printing it reads as a measurement.
        lines.append("输入质量：无法估计（容器无 JPEG 量化表，像素层面也未恢复出编码史）")
    sensitivity = digest.get("sensitivity") or {}
    if sensitivity.get("expected_tpr") is not None:
        lines.append(
            f"本类输入的参考检出率：{sensitivity.get('expected_tpr')}"
            f"（{sensitivity.get('band_label') or ''}）"
        )
    rates = digest.get("category_rates") or {}
    for key, label in (("splice", "拼接"), ("copy_move", "复制粘贴")):
        entry = rates.get(key) or {}
        if entry:
            lines.append(
                f"{label}类检出率：原件 {entry.get('clean')}，重编码 {entry.get('reencoded')}"
            )
    if digest.get("operators"):
        lines.append("各检验项结论：")
        for op in digest["operators"]:
            scope = "（辅助参考）" if op.get("feature_only") else ""
            lines.append(
                f"- {op['label']}：伪造嫌疑 {op['fake_score']}，可信度 {op['reliability']}{scope}"
            )
    if digest.get("gated"):
        names = "、".join(item["label"] for item in digest["gated"])
        lines.append(f"辅助参考项（不参与加权）：{names}")
    media = digest.get("media") or {}
    low_res = min(int(media.get("width") or 0), int(media.get("height") or 0)) < 128
    if low_res:
        lines.append(
            f"分辨率提示：{media.get('width')}×{media.get('height')} 低于定位类检验的"
            "标定分辨率，区域位置与面积仅供参考"
        )
    for entry in [] if low_res else (digest.get("localization") or []):
        edge = "（贴边，需考虑边界效应）" if entry.get("touches_edge") else ""
        lines.append(
            f"可疑区域（{entry['label']}）：位于画面{entry['position']}，"
            f"面积约 {entry['area_pct']}%{edge}"
        )
    for conflict in digest.get("conflicts") or []:
        labels = "、".join(conflict.get("labels") or [])
        diff = conflict.get("diff")
        suffix = f"，差值 {diff}" if diff is not None else ""
        lines.append(f"证据分歧：{labels}{suffix}（严重度 {conflict.get('severity')}）")
    return "\n".join(lines)


VERDICT_TEXT = {
    "genuine": "未发现篡改证据",
    "manipulated": "检出篡改证据",
    "inconclusive": "证据不足，无法判定",
}


def _rewrite_terms(text: str) -> str:
    cleaned = text
    for pattern, replacement in TERM_REWRITES:
        cleaned = re.sub(pattern, replacement, cleaned, flags=re.IGNORECASE)
    return cleaned
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _resolve_artifact(uri: Any) -> Optional[Path]:
    """Map an artifact URI (``/artifacts/<job>/<file>``) back to a disk path."""
    if not uri:
        return None
    raw = str(uri).replace("artifact://", "")
    candidate = Path(raw)
    if candidate.is_absolute() and candidate.exists():
        return candidate
    try:
        from services.core.config import get_settings

        artifact_dir = Path(getattr(get_settings(), "artifact_dir", "data/artifacts"))
    except Exception:  # pragma: no cover
        artifact_dir = Path("data/artifacts")
    parts = [part for part in Path(raw).parts if part not in ("/", "\\")]
    if "artifacts" in parts:
        parts = parts[parts.index("artifacts") + 1:]
    return artifact_dir.joinpath(*parts) if parts else None


def _localization_digest(result: ForensicResult) -> List[Dict[str, Any]]:
    """Where the flagged region is, in words a reader can check.

    The heat-map is the least self-explanatory artefact in the report: a bright
    blob says nothing about *where* it is or whether it sits on the frame edge.
    Reading the mask is cheap, so the narrative gets position, area and border
    share instead of a bare thumbnail.
    """
    entries: List[Dict[str, Any]] = []
    for row in result.tool_results or []:
        mask_uri = getattr(row, "mask_uri", None)
        if not mask_uri:
            continue
        path = _resolve_artifact(mask_uri)
        if path is None or not path.exists():
            continue
        try:
            import cv2
            import numpy as np

            mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            if mask is None or mask.size == 0:
                continue
            arr = mask.astype(np.float32) / 255.0
            h, w = arr.shape[:2]
            binary = arr >= 0.5
            area = float(binary.mean())
            if area <= 0:
                continue
            ys, xs = np.nonzero(binary)
            cx, cy = float(xs.mean()) / w, float(ys.mean()) / h
            horizontal = "左" if cx < 0.4 else ("右" if cx > 0.6 else "")
            vertical = "上" if cy < 0.4 else ("下" if cy > 0.6 else "")
            position = (vertical + horizontal) or "中央"
            entries.append(
                {
                    "tool": row.tool,
                    "label": TOOL_LABEL_CN.get(str(row.tool), str(row.tool)),
                    "area_pct": round(area * 100.0, 2),
                    "position": position,
                    "centroid": [round(cx, 3), round(cy, 3)],
                    "touches_edge": bool(
                        binary[: max(1, h // 40)].any()
                        or binary[-max(1, h // 40):].any()
                        or binary[:, : max(1, w // 40)].any()
                        or binary[:, -max(1, w // 40):].any()
                    ),
                }
            )
        except Exception:  # pragma: no cover - artefact may be missing
            continue
    return entries


def build_digest(result: ForensicResult) -> Dict[str, Any]:
    """Compact, model-facing view of the result. No artefacts, no raw metrics."""
    fusion = result.fusion
    media = result.media
    digest: Dict[str, Any] = {
        "verdict": fusion.verdict,
        "authenticity": round(float(fusion.authenticity_score), 3),
        "confidence": round(float(fusion.authenticity_score_confidence), 3),
        "coverage": round(float(fusion.coverage), 3),
        "n_usable": fusion.n_usable,
        "n_planned": fusion.n_planned,
        "agreement": None if fusion.agreement is None else round(float(fusion.agreement), 3),
        "inconclusive_reason": fusion.inconclusive_reason or "",
        "media": {
            "width": getattr(media, "width", 0),
            "height": getattr(media, "height", 0),
            "container": getattr(media, "container_format", ""),
            "suffix_mismatch": bool(getattr(media, "suffix_mismatch", False)),
        },
        "quality": {},
        "sensitivity": {},
        "operators": [],
        "gated": [],
        "missing": [],
        "conflicts": [],
        "category_rates": {},
        "localization": [],
    }

    quality = fusion.quality_profile or {}
    if quality:
        digest["quality"] = {
            "quality_estimate": _num(quality.get("quality_estimate")),
            "quality_source": quality.get("quality_source") or "",
            "encode_generations": quality.get("encode_generations"),
            "container": quality.get("container_format") or "",
        }
    sensitivity = fusion.sensitivity or {}
    if sensitivity:
        digest["sensitivity"] = {
            "expected_tpr": _num(sensitivity.get("expected_tpr")),
            "band_label": sensitivity.get("band_label") or "",
            "out_of_support": bool(sensitivity.get("out_of_support", False)),
        }
        by_cat = sensitivity.get("by_category") or {}
        if by_cat:
            digest["category_rates"] = {
                key: {k: _num(v) for k, v in (value or {}).items() if _num(v) is not None}
                for key, value in by_cat.items()
            }

    for row in fusion.weighted_contributions or []:
        digest["operators"].append(
            {
                "tool": row.get("tool"),
                "label": TOOL_LABEL_CN.get(str(row.get("tool")), str(row.get("tool"))),
                "role": row.get("role") or "evidence",
                "backend": row.get("backend") or "",
                "fake_score": round(float(row.get("fake_score") or 0.0), 3),
                "reliability": round(float(row.get("reliability") or 0.0), 3),
                # ``weight`` is deliberately omitted: the model cannot do
                # weighted arithmetic reliably and every invented intermediate
                # ("权重 1.2398") costs the whole sentence at the guard.
                "feature_only": bool(row.get("feature_only", False)),
            }
        )
    for row in fusion.gated_tools or []:
        digest["gated"].append(
            {
                "tool": row.get("tool"),
                "label": TOOL_LABEL_CN.get(str(row.get("tool")), str(row.get("tool"))),
                "reason": (row.get("reason") or "")[:80],
            }
        )
    for row in fusion.missing_tools or []:
        digest["missing"].append(
            {"tool": row.get("tool"), "status": row.get("status"), "reason": (row.get("reason") or "")[:80]}
        )
    calibrated = {
        str(op["tool"]): float(op["fake_score"]) for op in digest["operators"]
    }
    digest["localization"] = _localization_digest(result)
    for conflict in result.conflicts or []:
        tools = list(getattr(conflict, "tools", []) or [])
        values = [calibrated[t] for t in tools if t in calibrated]
        # The stored description quotes *raw* operator scores while the narrative
        # quotes calibrated ones — two different numbers for one operator reads as
        # a contradiction. Emit the delta computed on the same scale instead.
        diff = round(max(values) - min(values), 3) if len(values) >= 2 else None
        digest["conflicts"].append(
            {
                "tools": tools,
                "labels": [TOOL_LABEL_CN.get(t, t) for t in tools],
                "diff": diff,
                "severity": getattr(conflict, "severity", ""),
            }
        )
    return digest


def _allowed_numbers(digest: Dict[str, Any]) -> List[float]:
    """Every figure the model is allowed to quote, including percent forms."""
    found: List[float] = []

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            for value in node.values():
                walk(value)
        elif isinstance(node, (list, tuple)):
            for value in node:
                walk(value)
        elif isinstance(node, bool):
            return
        elif isinstance(node, (int, float)):
            found.append(float(node))
            if 0.0 <= float(node) <= 1.0:
                found.append(float(node) * 100.0)
        elif isinstance(node, str):
            for match in re.findall(r"-?\d+(?:\.\d+)?", node):
                try:
                    found.append(float(match))
                except ValueError:
                    pass

    walk(digest)
    return found


def _scrub(text: str) -> str:
    cleaned = text
    for pattern in FORBIDDEN_PATTERNS:
        cleaned = re.sub(pattern, "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"[（(]\s*[)）]", "", cleaned)
    return re.sub(r"\s{2,}", " ", cleaned).strip(" ，,、;；。")


def _sentence_numbers(text: str) -> Iterable[float]:
    for match in re.findall(r"\d+(?:\.\d+)?", text):
        try:
            yield float(match)
        except ValueError:
            continue


def _number_matches(value: float, candidate: float, tolerance: float = 0.051) -> bool:
    """Is ``value`` a faithful quote of ``candidate``?

    Faithful means: identical, equal after 2-decimal rounding, or the same figure
    expressed as a percentage (0.383 ↔ 38.3). A loose absolute window was not
    enough — 0.98 vs 1.0 sits inside ±0.05 and would have let an invented
    agreement score through.
    """
    if abs(value - candidate) <= 1e-9:
        return True
    if round(value, 2) == round(candidate, 2):
        return True
    for scaled in (candidate * 100.0, candidate / 100.0):
        if abs(value - scaled) <= max(0.005, 1e-4 * abs(scaled)):
            return True
    return abs(value - candidate) <= tolerance and round(value, 2) == round(candidate, 2)


def _numbers_are_grounded(text: str, allowed: List[float], tolerance: float = 0.051) -> bool:
    for value in _sentence_numbers(text):
        if not any(_number_matches(value, candidate, tolerance) for candidate in allowed):
            return False
    return True


def _filter_lines(
    lines: Any, allowed: List[float], limit: int = 4
) -> Tuple[List[str], int]:
    if isinstance(lines, str):
        lines = [part for part in re.split(r"[。\n]", lines) if part.strip()]
    if not isinstance(lines, list):
        return [], 0
    kept: List[str] = []
    dropped = 0
    for raw in lines:
        text = _scrub(_rewrite_terms(str(raw)))
        if not text or len(text) < 4:
            dropped += 1
            continue
        if INTERNAL_TOKEN_PATTERN.search(text):
            dropped += 1
            continue
        if not _numbers_are_grounded(text, allowed):
            dropped += 1
            continue
        kept.append(text if text.endswith(("。", "；", ":")) else text + "。")
        if len(kept) >= limit:
            break
    return kept, dropped


def _parse_json(content: str) -> Optional[Dict[str, Any]]:
    text = content.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\n?", "", text)
        text = re.sub(r"\n?```$", "", text).strip()
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        payload = json.loads(text[start : end + 1])
        if isinstance(payload, dict):
            return payload
    except json.JSONDecodeError:
        pass

    # A truncated answer (token budget) still contains complete sections; salvage
    # them instead of throwing the whole narrative away.
    salvaged: Dict[str, Any] = {}
    for key in ("conclusion", "consistency", "localization_note", "limitations", "review_points"):
        match = re.search(rf'"{key}"\s*:\s*\[(.*?)\]', text, re.S)
        if not match:
            continue
        items = re.findall(r'"((?:[^"\\]|\\.)*)"', match.group(1))
        if items:
            salvaged[key] = [item.encode().decode("unicode_escape") if "\\u" in item else item
                             for item in items]
    if salvaged:
        logger.info("reasoning: salvaged %d section(s) from truncated JSON", len(salvaged))
        return salvaged
    return None


def narrate(result: ForensicResult) -> Dict[str, Any]:
    """Return ``{"conclusion": [...], "consistency": [...], ...}`` or ``{}``."""
    if not llm_client.is_enabled():
        return {}
    digest = build_digest(result)
    allowed = _allowed_numbers(digest)
    user_prompt = (
        "以下是一份检验记录，请据此撰写分析意见。\n"
        "输出必须是单个 json 对象，字段为 conclusion、consistency、limitations、"
        "review_points，每个字段是字符串数组。\n"
        "写作要求：全中文；只引用下面出现的数值且原样照抄；不要出现英文字段名、英文键名、"
        "内部编号或任何工具名称；不要自行换算或加减乘除。\n\n"
        + render_prompt_view(digest)
    )
    content = llm_client.complete(
        [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]
    )
    if not content:
        return {}
    payload = _parse_json(content)
    if payload is None:
        logger.warning("reasoning: model output was not valid JSON; using template narrative")
        return {}

    out: Dict[str, Any] = {}
    dropped_total = 0
    for key in ("conclusion", "consistency", "localization_note", "limitations", "review_points"):
        lines, dropped = _filter_lines(payload.get(key), allowed, limit=4)
        dropped_total += dropped
        if lines:
            out[key] = lines
    if dropped_total:
        logger.info("reasoning: dropped %d ungrounded line(s)", dropped_total)
    if not out.get("conclusion"):
        return {}
    out["_digest"] = {
        "n_operators": len(digest["operators"]),
        "dropped_lines": dropped_total,
    }
    return out