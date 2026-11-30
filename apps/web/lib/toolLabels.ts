/** User-facing names for forensic detectors (avoid raw model ids). */
import type { ForensicResult } from "./types";

export const TOOL_LABELS: Record<string, string> = {
  trufor: "图像篡改定位",
  fasnet: "频域伪影分割",
  mvssnet: "多视角篡改检测",
  psccnet: "像素级拼接检测",
  fft: "频谱异常分析",
  wavelet: "纹理异常分析",
  noise: "噪声一致性检查",
  compression: "编码史与内容溯源",
  effort: "AIGC 整图生成检测",
  spec_clip: "频空联合生成检测",
  univfd: "通用生成表征检测",
  npr: "生成伪影残差检测",
  deepfakebench: "人脸深度伪造检测",
  video_temporal: "视频人脸时序抖动检测",
  optical_flow: "画面运动异常分析",
  temporal_consistency: "视频时序一致性检查",
  rppg: "面部脉搏信号检测",
  rppg_toolbox: "面部脉搏信号检测",
  pyvhr: "心率信号检测",
  aasist: "语音伪造检测",
  lfcc_audio: "线性频谱相位鉴伪",
  spectrogram: "音频频谱分析",
};

export function toolLabel(name: string): string {
  return TOOL_LABELS[name] || name;
}

export function suspicionText(score: number): string {
  const pct = Math.round(Math.max(0, Math.min(1, score)) * 100);
  if (score >= 0.75) return `很高（约 ${pct}%）`;
  if (score >= 0.55) return `较高（约 ${pct}%）`;
  if (score >= 0.35) return `中等（约 ${pct}%）`;
  if (score >= 0.15) return `较低（约 ${pct}%）`;
  return `很低（约 ${pct}%）`;
}

export const STATUS_LABELS: Record<string, string> = {
  ok: "正常",
  failed: "失败",
  skipped: "已跳过",
  unavailable: "不可用",
  rejected_memory: "内存不足，未运行",
  timeout: "超时",
  inconclusive: "无法判定",
};

export function statusLabel(status: string): string {
  return STATUS_LABELS[status] || status;
}

export const VERDICT_LABELS: Record<string, string> = {
  genuine: "未发现篡改证据",
  manipulated: "检出篡改证据",
  inconclusive: "证据不足 · 无法判定",
};

export const RISK_LABELS: Record<string, string> = {
  minimal: "未发现异常",
  low: "低风险",
  medium: "中风险",
  high: "高风险",
  critical: "极高风险",
  inconclusive: "无法判定",
};

export const MODALITY_LABELS: Record<string, string> = {
  image: "图像篡改",
  video: "视频伪造",
  audio: "音频伪造",
  physiological: "生理信号",
  aigc: "AIGC 生成",
};

/** Tone used for the verdict rail, stamp and gauge. */
export function verdictTone(
  verdict: string,
): "clean" | "mid" | "signal" | "neutral" {
  if (verdict === "genuine") return "clean";
  if (verdict === "manipulated") return "signal";
  if (verdict === "inconclusive") return "neutral";
  return "mid";
}

export function toneColor(tone: string): string {
  switch (tone) {
    case "clean":
      return "#35d07f";
    case "signal":
      return "#ff5c47";
    case "mid":
      return "#f5a524";
    default:
      return "#a78bfa";
  }
}
/** Translate legacy event/report text without changing underlying evidence. */
export function plainLanguage(value: string): string {
  let text = value || "";
  for (const [name, label] of Object.entries(TOOL_LABELS)) {
    text = text.replace(new RegExp(`\\b${name}\\b`, "gi"), label);
  }
  return text
    .replace(/算子/g, "检测方法")
    .replace(/启发式降级/g, "辅助规则检查")
    .replace(/原生权重不可用/g, "检测模型未能运行")
    .replace(/融合/g, "综合分析")
    .replace(/决断/g, "判断")
    .replace(/AIGC/g, "AI 生成")
    .replace(/置信度/g, "可信程度");
}

export function reviewGuidance(result: ForensicResult) {
  const { fusion, media, tool_results: tools } = result;
  if (fusion.verdict !== "inconclusive") return null;

  const reason = fusion.inconclusive_reason || "";
  const missing = new Set(fusion.missing_tools.map((item) => item.tool));
  const memoryLimited = tools.filter(
    (tool) => missing.has(tool.tool) && (
      tool.status === "rejected_memory" ||
      tool.warnings.some((warning) => warning.includes("可用内存仅"))
    ),
  ).length;
  const evidence = `本次有 ${fusion.n_usable}/${fusion.n_planned} 项计划内检查提供了可用证据。`;
  const retry = "关闭暂时不用的应用，腾出系统内存后，用同一个文件重试。";
  const original = "有原始文件时，请上传原件再检查。";

  if (memoryLimited) {
    const needsMoreModels = fusion.n_usable === 0 ||
      fusion.n_usable < (fusion.min_usable_required ?? 0) ||
      reason.includes("证据覆盖度");
    return {
      title: needsMoreModels ? "检查未完成：内存不足" : "需复核：部分模型因内存不足未运行",
      explanation: `${evidence} 有 ${memoryLimited} 项检查未能运行主模型。${
        reason.includes("相互印证") ? "已完成的检查中，生成迹象缺少其他方法印证。" : ""
      }`,
      next: retry,
      action: "释放内存后重试",
    };
  }
  if (fusion.n_usable === 0) {
    return {
      title: "检查未取得可用结果",
      explanation: evidence,
      next: "先查看检查明细里的未完成原因，再按提示重试。",
      action: "查看检查明细",
    };
  }
  if (reason.includes("相互印证")) {
    return {
      title: "需复核：生成迹象尚未获印证",
      explanation: `${evidence} 支持 AI 生成的检查结果不足以得出明确结论。`,
      next: `${original} 同时核对文件来源。`,
      action: "核对原件和来源",
    };
  }
  const jpegQuality = fusion.quality_profile?.quality_estimate;
  const compressedImage = media?.modality === "image" &&
    typeof jpegQuality === "number" && jpegQuality > 0 && jpegQuality <= 80;
  if (reason.includes("阴性不构成排除") || (compressedImage && reason.includes("不确定区间"))) {
    return {
      title: "需复核：输入质量限制判断",
      explanation: `${evidence} ${compressedImage ? `估计 JPEG 编码质量为 Q${Math.round(jpegQuality)}，` : "当前文件的编码条件下，"}检查线索较弱。`,
      next: "请尽量上传原始文件，避免截图、转发或再次压缩。",
      action: "换原件再检查",
    };
  }
  return {
    title: "需复核：可用证据不足以定性",
    explanation: `${evidence} ${plainLanguage(reason)}`.trim(),
    next: `${original} 查看检查明细，结合来源核实。`,
    action: "核对检查明细和来源",
  };
}
