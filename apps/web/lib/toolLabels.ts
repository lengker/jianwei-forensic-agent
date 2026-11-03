/** User-facing names for forensic detectors (avoid raw model ids). */

export const TOOL_LABELS: Record<string, string> = {
  trufor: '图像篡改定位',
  mvssnet: '多视角篡改检测',
  psccnet: '像素级拼接检测',
  fft: '频谱异常分析',
  wavelet: '纹理异常分析',
  noise: '噪声一致性检查',
  effort: 'AIGC 整图生成检测',
  npr: '生成伪影残差检测',
  deepfakebench: '人脸深度伪造检测',
  optical_flow: '画面运动异常分析',
  temporal_consistency: '视频时序一致性检查',
  rppg: '面部脉搏信号检测',
  rppg_toolbox: '面部脉搏信号检测',
  pyvhr: '心率信号检测',
  aasist: '语音伪造检测',
  spectrogram: '音频频谱分析',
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
  ok: '正常',
  failed: '失败',
  skipped: '已跳过',
  unavailable: '不可用',
  timeout: '超时',
  inconclusive: '无法判定',
};

export function statusLabel(status: string): string {
  return STATUS_LABELS[status] || status;
}

export const VERDICT_LABELS: Record<string, string> = {
  genuine: '未发现篡改证据',
  manipulated: '检出篡改证据',
  inconclusive: '证据不足 · 无法判定',
};

export const RISK_LABELS: Record<string, string> = {
  minimal: '未发现异常',
  low: '低风险',
  medium: '中风险',
  high: '高风险',
  critical: '极高风险',
  inconclusive: '无法判定',
};

export const MODALITY_LABELS: Record<string, string> = {
  image: '图像篡改',
  video: '视频伪造',
  audio: '音频伪造',
  physiological: '生理信号',
  aigc: 'AIGC 生成',
};

/** Tone used for the verdict rail, stamp and gauge. */
export function verdictTone(verdict: string): 'clean' | 'mid' | 'signal' | 'neutral' {
  if (verdict === 'genuine') return 'clean';
  if (verdict === 'manipulated') return 'signal';
  if (verdict === 'inconclusive') return 'neutral';
  return 'mid';
}

export function toneColor(tone: string): string {
  switch (tone) {
    case 'clean':
      return '#35d07f';
    case 'signal':
      return '#ff5c47';
    case 'mid':
      return '#f5a524';
    default:
      return '#a78bfa';
  }
}