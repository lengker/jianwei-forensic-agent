"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import type { AnalysisMode, DecisionPolicy } from "@/lib/types";
import { Icon } from "./Icon";

type Tab = "image" | "video" | "audio";

interface Props {
  onAnalyze: (file: File, mode: AnalysisMode, policy?: DecisionPolicy) => Promise<void>;
  onAnalyzeBatch?: (files: File[], mode: AnalysisMode, policy?: DecisionPolicy) => Promise<void>;
  busy?: boolean;
  progress?: number;
  statusText?: string | null;
  onJumpToAnalysis?: () => void;
  error?: string | null;
}

const ACCEPT: Record<Tab, string> = {
  image: "image/jpeg,image/png,image/bmp,image/tiff,image/webp",
  video:
    "video/mp4,video/quicktime,video/x-msvideo,video/x-matroska,video/webm",
  audio: "audio/wav,audio/mpeg,audio/flac,audio/mp4,audio/aac,audio/ogg",
};

const TABS: Array<{
  key: Tab;
  label: string;
  icon: "image" | "video" | "audio";
}> = [
  { key: "image", label: "图像检材", icon: "image" },
  { key: "video", label: "视频检材", icon: "video" },
  { key: "audio", label: "音频检材", icon: "audio" },
];

const FORMATS: Record<Tab, string> = {
  image: "支持 JPG · PNG · BMP · TIFF · WEBP",
  video: "支持 MP4 · MOV · AVI · MKV · WEBM",
  audio: "支持 WAV · MP3 · FLAC · M4A · AAC · OGG",
};

const SAMPLES_FORENSICS: Array<{
  label: string;
  file: string;
  icon: "image" | "video" | "audio" | "target";
  type: string;
}> = [
  {
    label: "自然图像",
    file: "sample_photo.jpg",
    icon: "image",
    type: "真实照片",
  },
  {
    label: "拼接篡改",
    file: "sample_tampered.jpg",
    icon: "target",
    type: "局部拼接",
  },
  {
    label: "伪造视频",
    file: "sample_video.mp4",
    icon: "video",
    type: "Deepfake",
  },
  {
    label: "音频片段",
    file: "sample_audio.wav",
    icon: "audio",
    type: "语音取证",
  },
];

const SAMPLES_AIGC: Array<{
  label: string;
  file: string;
  icon: "image" | "video" | "audio" | "target";
  type: string;
}> = [
  {
    label: "真实照片",
    file: "sample_photo.jpg",
    icon: "image",
    type: "真机拍摄",
  },
  {
    label: "AI 生成示例",
    file: "sample_aigc.png",
    icon: "target",
    type: "AI 生成",
  },
  {
    label: "合成视频",
    file: "sample_video.mp4",
    icon: "video",
    type: "AI 视频",
  },
];

function formatSize(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

/**
 * Sample intake for the inspection bench.
 */
const MISSIONS: Array<{
  key: AnalysisMode;
  label: string;
  hint: string;
  icon: "shield" | "sparkles" | "scan";
  badge: string;
}> = [
  {
    key: "auto",
    label: "全能智能联检",
    hint: "级联自动路由：局部篡改 + AI 生成双通道按需协同，省显存高准确",
    icon: "scan",
    badge: "企业推荐",
  },
  {
    key: "forensics",
    label: "修改痕迹检查",
    hint: "专注局部拼接、复制粘贴、Deepfake 与语音克隆定位",
    icon: "shield",
    badge: "多模型协同",
  },
  {
    key: "aigc",
    label: "AI 生成检查",
    hint: "分析整幅图像或视频的扩散/GAN 生成频空伪影特征",
    icon: "sparkles",
    badge: "AI 伪影检测",
  },
];

const POLICIES: Array<{ key: DecisionPolicy; label: string; tip: string }> = [
  { key: "enterprise_balanced", label: "企业风控均衡（推荐）", tip: "强一致正常件自动放行，显著压低人工复核率" },
  { key: "forensic_strict", label: "司法严苛取证", tip: "重压缩一律不给肯定真图结论，零武断漏判" },
  { key: "enterprise_auto", label: "高吞吐全自动", tip: "极窄缓冲带，95%+ 流量自动裁决" },
];

export function UploadPanel({
  onAnalyze,
  onAnalyzeBatch,
  busy,
  progress = 0,
  statusText,
  onJumpToAnalysis,
  error,
}: Props) {
  const [mode, setMode] = useState<AnalysisMode>("auto");
  const [policy, setPolicy] = useState<DecisionPolicy>("enterprise_balanced");
  const [tab, setTab] = useState<Tab>("image");
  const [file, setFile] = useState<File | null>(null);
  const [batchFiles, setBatchFiles] = useState<File[]>([]);
  const batchInputRef = useRef<HTMLInputElement | null>(null);
  const [dragging, setDragging] = useState(false);
  const [loadingSample, setLoadingSample] = useState(false);
  const [sampleError, setSampleError] = useState<string | null>(null);
  const [preview, setPreview] = useState<string | null>(null);
  const [elapsedSec, setElapsedSec] = useState(0);
  useEffect(() => {
    if (!busy) {
      setElapsedSec(0);
      return;
    }
    const startedAt = Date.now();
    setElapsedSec(0);
    const timer = window.setInterval(() => {
      setElapsedSec(Math.max(1, Math.floor((Date.now() - startedAt) / 1000)));
    }, 1000);
    return () => window.clearInterval(timer);
  }, [busy]);
  useEffect(() => {
    if (!file || !file.type.startsWith("image/")) {
      setPreview(null);
      return;
    }
    const url = URL.createObjectURL(file);
    setPreview(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);
  const inputRef = useRef<HTMLInputElement | null>(null);
  const stageRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (mode === "aigc" && tab === "audio") setTab("image");
  }, [mode, tab]);

  // Pointer-driven tilt on the tray.
  const handlePointerMove = useCallback(
    (event: React.PointerEvent<HTMLDivElement>) => {
      const stage = stageRef.current;
      if (!stage || matchMedia("(prefers-reduced-motion: reduce)").matches)
        return;
      const rect = stage.getBoundingClientRect();
      const px = (event.clientX - rect.left) / rect.width - 0.5;
      const py = (event.clientY - rect.top) / rect.height - 0.5;
      stage.style.setProperty("--tilt-x", `${(-py * 6).toFixed(2)}deg`);
      stage.style.setProperty("--tilt-y", `${(px * 8).toFixed(2)}deg`);
    },
    [],
  );

  const resetTilt = useCallback(() => {
    const stage = stageRef.current;
    if (!stage) return;
    stage.style.setProperty("--tilt-x", "0deg");
    stage.style.setProperty("--tilt-y", "0deg");
  }, []);

  useEffect(() => {
    if (busy) return;
    const stage = stageRef.current;
    if (!stage) return;
    stage.classList.remove("tilting");
  }, [busy]);

  const pick = (next: File) => {
    if (!busy) {
      setFile(next);
      setSampleError(null);
    }
  };

  const loadSample = async (name: string) => {
    setLoadingSample(true);
    setSampleError(null);
    try {
      const response = await fetch(`/samples/${name}`);
      if (!response.ok) throw new Error("sample unavailable");
      const blob = await response.blob();
      pick(new File([blob], name, { type: blob.type }));
    } catch {
      setSampleError("示例加载失败，请重试或上传本地文件。");
    } finally {
      setLoadingSample(false);
    }
  };

  const canAnalyze = !!file && !busy && !loadingSample;
  const progressPct = Math.max(2, Math.min(100, Math.round(progress * 100)));
  const stageCaption =
    statusText ||
    (elapsedSec >= 6
      ? "正在加载检测模型权重（首次加载约需 15–40s）…"
      : "正在初始化取证调度器…");
  const coldLoadHint =
    elapsedSec >= 6 && progressPct < 40
      ? "首次加载大模型权重时后台正在安全初始化，并非卡顿"
      : "实时进度与证据流同步更新中";

  return (
    <div className="sheet wb-upload">
      <div className="section">
        <div className="section-head">
          <span className="section-mark" />
          <h3 className="section-title">新建取证分析</h3>
          <span className="section-aside">
            {busy ? "正在处理" : "选择模式并上传文件"}
          </span>
        </div>

        {/* 任务模式切换 */}
        <div className="mission-switch" role="radiogroup" aria-label="分析任务">
          {MISSIONS.map((item) => (
            <button
              key={item.key}
              type="button"
              role="radio"
              aria-checked={mode === item.key}
              className={`mission-card ${mode === item.key ? "active" : ""}`}
              disabled={busy}
              onClick={() => {
                setMode(item.key);
                setFile(null);
              }}
            >
              <div
                style={{
                  display: "flex",
                  alignItems: "center",
                  justifyContent: "space-between",
                  marginBottom: 4,
                }}
              >
                <div style={{ display: "flex", alignItems: "center", gap: 7 }}>
                  <span
                    style={{
                      display: "grid",
                      placeItems: "center",
                      color:
                        mode === item.key ? "var(--teal)" : "var(--ink-dim)",
                    }}
                  >
                    <Icon name={item.icon} size={15} />
                  </span>
                  <span className="mission-label">{item.label}</span>
                </div>
                <span className="tag" style={{ fontSize: 9.5 }}>
                  {item.badge}
                </span>
              </div>
              <span className="mission-hint">{item.hint}</span>
            </button>
          ))}
        </div>

        {(error || sampleError) && (
          <div
            className="error-banner"
            style={{ marginTop: 8, marginBottom: 12 }}
          >
            <span className="ico">
              <Icon name="alert" size={15} />
            </span>
            {error || sampleError}
          </div>
        )}

        <div className="upload-grid" style={{ marginTop: 10 }}>
          <div className="tray">
            <div
              className="tray-stage"
              ref={stageRef}
              onPointerMove={handlePointerMove}
              onPointerLeave={resetTilt}
            >
              <span className="tray-grid" aria-hidden="true" />

              {/* 格式标签页 */}
              <div className="upload-tabs" role="tablist" aria-label="检材类型">
                {TABS.filter(
                  (item) => mode !== "aigc" || item.key !== "audio",
                ).map((item) => (
                  <button
                    key={item.key}
                    className={`tab ${tab === item.key ? "active" : ""}`}
                    onClick={() => {
                      setTab(item.key);
                      setFile(null);
                    }}
                    disabled={busy}
                    type="button"
                    role="tab"
                    aria-selected={tab === item.key}
                  >
                    <span className="ico">
                      <Icon name={item.icon} size={14} />
                    </span>
                    {item.label}
                  </button>
                ))}
              </div>

              {/* 上传拖拽区域 */}
              <div
                className={`upload-drop ${dragging ? "dragging" : ""} ${file ? "has-file" : ""} ${busy ? "is-scanning" : ""}`}
                role="button"
                tabIndex={busy ? -1 : 0}
                aria-disabled={busy}
                aria-label="选择检材文件"
                onKeyDown={(event) => {
                  if (!busy && (event.key === "Enter" || event.key === " ")) {
                    event.preventDefault();
                    inputRef.current?.click();
                  }
                }}
                onClick={() => {
                  if (!busy) inputRef.current?.click();
                }}
                onDragOver={(e) => {
                  e.preventDefault();
                  setDragging(true);
                }}
                onDragLeave={() => setDragging(false)}
                onDrop={(e) => {
                  e.preventDefault();
                  setDragging(false);
                  const dropped = e.dataTransfer.files;
                  if (dropped && dropped.length) pick(dropped[0]);
                }}
              >
                {/* 分析进行中：受控于拖拽区边界的精密扫描光束 */}
                <div
                  className={`scanbeam ${busy ? "active" : ""}`}
                  aria-hidden="true"
                />
                {busy && (
                  <div className="wb-drop-live-pill" aria-hidden="true">
                    <span className="wb-pulse-dot" />
                    <span>分析中 · {progressPct}%</span>
                  </div>
                )}
                {preview ? (
                  <img
                    className="wb-file-preview"
                    src={preview}
                    alt="待分析检材预览"
                  />
                ) : (
                  <div className="upload-icon">
                    <Icon
                      name={file ? "check" : "upload"}
                      size={30}
                      strokeWidth={1.5}
                    />
                  </div>
                )}
                <h3>
                  {busy
                    ? `正在深度检视 · ${progressPct}%`
                    : file
                      ? "检材已就绪"
                      : "将检材拖放至此处"}
                </h3>
                <p className="wb-upload-prompt">
                  {busy ? (
                    stageCaption
                  ) : file ? (
                    file.name
                  ) : (
                    <>
                      或 <span>选择本地文件</span> 开始分析
                    </>
                  )}
                </p>
                <div className="upload-formats">
                  {busy ? `已用时 ${elapsedSec}s · ${coldLoadHint}` : FORMATS[tab]}
                </div>
                {busy && (
                  <div className="wb-drop-progress" aria-hidden="true">
                    <div
                      className="wb-drop-progress-fill"
                      style={{ width: `${progressPct}%` }}
                    />
                  </div>
                )}
                <input
                  ref={inputRef}
                  type="file"
                  disabled={busy}
                  accept={ACCEPT[tab]}
                  style={{ display: "none" }}
                  onChange={(e) => {
                    const picked = e.target.files;
                    if (picked && picked.length) pick(picked[0]);
                    e.target.value = "";
                  }}
                />
              </div>

              {/* 已选文件卡片 */}
              {file && (
                <div className="file-slip" style={{ marginTop: 12 }}>
                  <span className="ico">
                    <Icon name="file" size={16} />
                  </span>
                  <div style={{ minWidth: 0, flex: 1 }}>
                    <div className="file-slip-name">{file.name}</div>
                    <div className="file-slip-meta">
                      {formatSize(file.size)} · {file.type || "二进制检材"}
                    </div>
                  </div>
                  <button
                    type="button"
                    className="file-slip-clear"
                    onClick={(e) => {
                      e.stopPropagation();
                      setFile(null);
                    }}
                    aria-label="移除检材"
                    disabled={busy}
                    title="移除此检材"
                  >
                    <Icon name="x" size={13} />
                  </button>
                </div>
              )}
            </div>

            {/* 裁决策略切换条 */}
            <div style={{ display: "flex", flexWrap: "wrap", gap: 6, marginTop: 12, alignItems: "center" }}>
              <span style={{ fontSize: 11.5, color: "var(--ink-dim)", marginRight: 4 }}>裁决策略：</span>
              {POLICIES.map((p) => (
                <button
                  key={p.key}
                  type="button"
                  disabled={busy}
                  title={p.tip}
                  onClick={() => setPolicy(p.key)}
                  className={`tab ${policy === p.key ? "active" : ""}`}
                  style={{ padding: "4px 10px", fontSize: 11.5 }}
                >
                  {p.label}
                </button>
              ))}
            </div>

            {/* 开始分析按钮 & 批量送检 */}
            <div style={{ display: "flex", gap: 8, marginTop: 14 }}>
              <button
                type="button"
                className={`btn btn-primary btn-lg ${busy ? "is-busy" : ""}`}
                style={{ flex: 1 }}
                disabled={!canAnalyze && batchFiles.length === 0}
                onClick={() => {
                  if (batchFiles.length > 0 && onAnalyzeBatch) {
                    void onAnalyzeBatch(batchFiles, mode, policy);
                  } else if (file) {
                    void onAnalyze(file, mode, policy);
                  }
                }}
              >
                <Icon
                  name={busy ? "refresh" : "scan"}
                  size={16}
                  strokeWidth={2}
                  className={busy ? "wb-spin" : undefined}
                />
                {busy
                  ? `正在鉴定分析 · ${progressPct}%（已耗时 ${elapsedSec}s）`
                  : batchFiles.length > 0
                    ? `批量送检 ${batchFiles.length} 个文件`
                    : mode === "auto"
                      ? "开始全能智能联检"
                      : mode === "aigc"
                        ? "开始 AI 生成检查"
                        : "开始检查修改痕迹"}
              </button>
              {onAnalyzeBatch && (
                <>
                  <button
                    type="button"
                    className="btn btn-ghost"
                    disabled={busy}
                    onClick={() => batchInputRef.current?.click()}
                    title="一次选择多个检材进行企业批量分流"
                  >
                    <Icon name="layers" size={15} />
                    批量选档
                  </button>
                  <input
                    ref={batchInputRef}
                    type="file"
                    multiple
                    disabled={busy}
                    accept={`${ACCEPT.image},${ACCEPT.video},${ACCEPT.audio}`}
                    style={{ display: "none" }}
                    onChange={(e) => {
                      const list = e.target.files ? Array.from(e.target.files) : [];
                      setBatchFiles(list);
                      if (list.length > 0) setFile(null);
                      e.target.value = "";
                    }}
                  />
                </>
              )}
            </div>
            {busy && (
              <div className="wb-inline-progress" role="status" aria-live="polite">
                <div className="wb-inline-progress-head">
                  <span className="wb-inline-progress-stage">
                    <span className="wb-pulse-dot" />
                    <span title={stageCaption}>{stageCaption}</span>
                  </span>
                  <span className="wb-inline-progress-meta">
                    {progressPct}% · {elapsedSec}s
                  </span>
                </div>
                <div className="progress-track">
                  <div
                    className="progress-fill"
                    style={{ width: `${progressPct}%` }}
                  />
                </div>
                <div className="wb-inline-progress-foot">
                  <span>{coldLoadHint}</span>
                  {onJumpToAnalysis && (
                    <button
                      type="button"
                      className="wb-inline-jump"
                      onClick={onJumpToAnalysis}
                    >
                      查看下方实时流水 ↓
                    </button>
                  )}
                </div>
              </div>
            )}
            {batchFiles.length > 0 && (
              <div style={{ marginTop: 8, fontSize: 12, color: "var(--teal)", display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                <span>已选 {batchFiles.length} 个待批处理文件：{batchFiles.slice(0, 3).map((f) => f.name).join("、")}{batchFiles.length > 3 ? " 等" : ""}</span>
                <button type="button" className="btn btn-ghost" style={{ padding: "2px 8px", fontSize: 11 }} onClick={() => setBatchFiles([])}>清空</button>
              </div>
            )}
          </div>

          {/* 内置样例检材 */}
          <div className="wb-samples">
            <div className="section-head" style={{ marginBottom: 10 }}>
              <span className="section-mark amber" />
              <h3 className="section-title" style={{ fontSize: 11.5 }}>
                没有检材？试试示例
              </h3>
            </div>
            <div className="sample-list">
              {(mode === "aigc" ? SAMPLES_AIGC : SAMPLES_FORENSICS).map(
                (sample) => (
                  <button
                    key={`${mode}-${sample.file}`}
                    type="button"
                    className={`sample-btn ${file?.name === sample.file ? "selected" : ""}`}
                    disabled={busy || loadingSample}
                    onClick={() => void loadSample(sample.file)}
                    title={`加载预置样本：${sample.label}`}
                  >
                    <span className="wb-sample-thumb">
                      {sample.icon === "image" || sample.icon === "target" ? (
                        <img src={`/samples/${sample.file}`} alt="" />
                      ) : (
                        <Icon name={sample.icon} size={24} />
                      )}
                    </span>
                    <span>{sample.label}</span>
                    <span
                      style={{
                        fontSize: 9,
                        opacity: 0.65,
                        marginLeft: 2,
                        fontFamily: "var(--mono)",
                      }}
                    >
                      [{sample.type}]
                    </span>
                  </button>
                ),
              )}
            </div>
            <div
              className="wb-intake-note"
              style={{
                padding: "10px 14px",
                fontSize: 11.5,
                color: "var(--ink-dim)",
                lineHeight: 1.6,
                background: "var(--panel-2)",
                borderRadius: "var(--r-md)",
                margin: "0 14px 14px",
                border: "1px solid var(--rule-soft)",
              }}
            >
              <div
                style={{
                  display: "flex",
                  alignItems: "center",
                  gap: 6,
                  color: "var(--teal)",
                  fontWeight: 600,
                  marginBottom: 4,
                }}
              >
                <Icon name="info" size={13} /> 取证说明
              </div>
              建议使用原始、高质量检材。压缩或重编码可能削弱检测能力，未发现异常不代表绝对真实。
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
