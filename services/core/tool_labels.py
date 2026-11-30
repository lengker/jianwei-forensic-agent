"""Human-readable labels for forensic tools (avoid jargon in user-facing text)."""

from __future__ import annotations

from typing import Dict

TOOL_LABELS: Dict[str, str] = {
    "trufor": "图像篡改定位",
    "fasnet": "频域伪影分割",
    "mvssnet": "多视角篡改检测",
    "psccnet": "像素级拼接检测",
    "fft": "频谱异常分析",
    "wavelet": "纹理异常分析",
    "noise": "噪声一致性检查",
    "compression": "编码史与内容溯源",
    "effort": "AIGC整图生成检测",
    "spec_clip": "频空联合生成检测",
    "univfd": "通用生成表征检测",
    "npr": "生成伪影残差检测",
    "deepfakebench": "人脸深度伪造检测",
    "video_temporal": "视频人脸时序抖动检测",
    "optical_flow": "画面运动异常分析",
    "temporal_consistency": "视频时序一致性检查",
    "rppg": "面部脉搏信号检测",
    "rppg_toolbox": "面部脉搏信号检测",
    "pyvhr": "心率信号检测",
    "aasist": "语音伪造检测",
    "lfcc_audio": "线性频谱相位鉴伪",
    "spectrogram": "音频频谱分析",
    "face_tracking": "人脸跟踪",
}

TOOL_HINTS: Dict[str, str] = {
    "trufor": "查找图像里被局部改过的区域",
    "fasnet": "融合FFT/小波/DCT谱域与空域残差定位伪影区域",
    "mvssnet": "从多个角度核对是否存在拼接痕迹",
    "psccnet": "检查像素级拼贴/合成痕迹",
    "fft": "看频率分布是否异常",
    "wavelet": "看纹理细节是否不自然",
    "noise": "检查噪声图案是否前后一致",
    "compression": "解析容器量化表、重编码世代与溯源链",
    "effort": "判断整张图是否由 AI 生成",
    "spec_clip": "结合多尺度频谱与视觉深层特征识别生成图像",
    "univfd": "基于跨生成器语义不变表征识别合成图像",
    "npr": "通过像素上采样残差识别 AI 生成痕迹",
    "deepfakebench": "判断人脸是否被深度伪造",
    "video_temporal": "捕捉换脸视频帧间五官边缘与肤色时序抖动",
    "optical_flow": "检查视频运动是否连贯",
    "temporal_consistency": "检查前后帧是否一致",
    "rppg": "从面部恢复微弱脉搏信号",
    "pyvhr": "从面部恢复心率相关信号",
    "aasist": "判断语音是否由合成/转换生成",
    "lfcc_audio": "分析高频声码器频谱与群延迟相位异常",
    "spectrogram": "查看音频频谱是否异常",
}


def tool_label(name: str) -> str:
    return TOOL_LABELS.get(name, name)


def tool_hint(name: str) -> str:
    return TOOL_HINTS.get(name, "")


def suspicion_phrase(fake_score: float) -> str:
    """Plain-language suspicion band for a 0..1 fake score."""
    pct = int(round(max(0.0, min(1.0, float(fake_score))) * 100))
    if fake_score >= 0.75:
        band = "很高"
    elif fake_score >= 0.55:
        band = "较高"
    elif fake_score >= 0.35:
        band = "中等"
    elif fake_score >= 0.15:
        band = "较低"
    else:
        band = "很低"
    return f"{band}（约 {pct}%）"


def risk_phrase(risk: str) -> str:
    return {
        "minimal": "未发现明显异常",
        "low": "低风险",
        "medium": "中等风险，建议人工再看一眼",
        "high": "高风险，伪造嫌疑较大",
        "critical": "极高风险，强烈疑似伪造/生成",
    }.get(risk, risk)
