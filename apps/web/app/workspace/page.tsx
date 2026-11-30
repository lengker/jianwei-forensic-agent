"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import Link from "next/link";
import "./workspace.css";
import { AgentEventStream } from "@/components/AgentEventStream";
import { ApiKeyControl } from "@/components/ApiKeyControl";
import { ConfidenceGauge } from "@/components/ConfidenceGauge";
import { ConfidenceRadar } from "@/components/ConfidenceRadar";
import { EvidenceTimeline } from "@/components/EvidenceTimeline";
import { FrequencySpectrum } from "@/components/FrequencySpectrum";
import { Icon } from "@/components/Icon";
import { MaskOverlay } from "@/components/MaskOverlay";
import { ModelRegistry } from "@/components/ModelRegistry";
import { RPPGChart } from "@/components/RPPGChart";
import { UploadPanel } from "@/components/UploadPanel";
import { VideoPlayer } from "@/components/VideoPlayer";
import {
  artifactUrl,
  fetchAnalysis,
  getHealth,
  getSystemResources,
  reportUrl,
  setResourceProfile,
  unloadIdleModels,
  uploadBatch,
  uploadFile,
} from "@/lib/api";
import {
  plainLanguage,
  MODALITY_LABELS,
  VERDICT_LABELS,
  reviewGuidance,
  statusLabel,
  suspicionText,
  toolLabel,
  verdictTone,
} from "@/lib/toolLabels";
import { openEventStream } from "@/lib/websocket";
import type {
  AgentEvent,
  AnalysisMode,
  DecisionPolicy,
  ForensicResult,
  HealthResponse,
  ResourceProfile,
  SystemResourcesSnapshot,
} from "@/lib/types";

const IMAGE_TOOLS = [
  "trufor",
  "fasnet",
  "mvssnet",
  "psccnet",
  "spec_clip",
  "npr",
  "effort",
  "univfd",
  "fft",
  "wavelet",
  "noise",
  "compression",
];

type WorkspaceTab = "overview" | "operators" | "evidence";

function bytes(value: number): string {
  if (!value) return "—";
  if (value < 1024) return `${value} B`;
  if (value < 1024 * 1024) return `${(value / 1024).toFixed(1)} KB`;
  return `${(value / (1024 * 1024)).toFixed(2)} MB`;
}

function pct(value: number, digits = 0): string {
  return `${(value * 100).toFixed(digits)}%`;
}

export default function HomePage() {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [result, setResult] = useState<ForensicResult | null>(null);
  const [events, setEvents] = useState<AgentEvent[]>([]);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [progress, setProgress] = useState(0);
  const [live, setLive] = useState(false);
  const [objectUrl, setObjectUrl] = useState<string | null>(null);
  const [tab, setTab] = useState<WorkspaceTab>("overview");
  const closeStreamRef = useRef<(() => void) | null>(null);
  const [needsKey, setNeedsKey] = useState(false);
  const [section, setSection] = useState("intake");
  const [sysRes, setSysRes] = useState<SystemResourcesSnapshot | null>(null);
  const [batchId, setBatchId] = useState<string | null>(null);
  const [batchJobs, setBatchJobs] = useState<Array<{ job_id: string; filename: string; done: boolean; verdict?: string; auth?: number; threat?: string; error?: string }>>([]);

  const loadHealth = useCallback(() => {
    getHealth()
      .then((data) => {
        setHealth(data);
        setNeedsKey(false);
      })
      .catch((err: any) => {
        setHealth(null);
        if (String(err?.message || "").startsWith("401")) setNeedsKey(true);
      });
    getSystemResources()
      .then((res) => setSysRes(res))
      .catch(() => {});
  }, []);

  useEffect(() => {
    loadHealth();
    return () => {
      closeStreamRef.current?.();
    };
  }, [loadHealth]);

  const connectStream = useCallback((id: string) => {
    closeStreamRef.current?.();
    closeStreamRef.current = openEventStream({
      jobId: id,
      onEvent: (event: AgentEvent) => {
        setEvents((prev) => {
          if (prev.some((e) => e.seq === event.seq && e.type === event.type))
            return prev;
          return [...prev, event];
        });
        if (typeof event.progress === "number") {
          setProgress((current) => Math.max(current, event.progress));
        }
      },
      onOpen: () => setLive(true),
      onClose: () => setLive(false),
    });
  }, []);

  const pollResult = useCallback(async (id: string, attempt = 0) => {
    try {
      const outcome = await fetchAnalysis(id);
      if (outcome.done) {
        setResult(outcome.result);
        setProgress(1);
        setBusy(false);
        window.setTimeout(() => {
          const node = document.getElementById("analysis");
          if (!node) return;
          const rect = node.getBoundingClientRect();
          if (rect.top > window.innerHeight * 0.75 || rect.bottom < 0) {
            node.scrollIntoView({ behavior: "smooth", block: "start" });
          }
        }, 120);
        return;
      }
      setProgress((current) => Math.max(current, outcome.progress));
      // AIGC 首次运行需要加载 CLIP ≈ 1–2 分钟，留足轮询窗口。
      if (attempt < 1500) {
        setTimeout(() => void pollResult(id, attempt + 1), 600);
        return;
      }
      setBusy(false);
      setError("分析超时：后台任务可能未启动，请刷新后重试一次");
    } catch (err: any) {
      const message = err?.message || "";
      if (message.startsWith("401")) {
        setNeedsKey(true);
        setBusy(false);
        setError("需要访问密钥");
        return;
      }
      if (attempt < 1500 && !message.includes("404")) {
        setTimeout(() => void pollResult(id, attempt + 1), 900);
        return;
      }
      setBusy(false);
      setError(message || "分析失败");
    }
  }, []);

  const handleAnalyze = useCallback(
    async (file: File, mode: AnalysisMode = "auto", policy: DecisionPolicy = "enterprise_balanced") => {
      setError(null);
      setBusy(true);
      setProgress(0.02);
      setResult(null);
      setEvents([]);
      setTab("overview");

      setObjectUrl((previous) => {
        if (previous) URL.revokeObjectURL(previous);
        return URL.createObjectURL(file);
      });

      try {
        const upload = await uploadFile(file, mode, policy);
        connectStream(upload.job_id);
        await pollResult(upload.job_id);
        getSystemResources().then(setSysRes).catch(() => {});
      } catch (err: any) {
        setBusy(false);
        const message = err?.message || "上传失败";
        if (message.startsWith("401")) {
          setNeedsKey(true);
          setError("需要访问密钥");
          return;
        }
        setError(message);
      }
    },
    [connectStream, pollResult],
  );

  const handleAnalyzeBatch = useCallback(
    async (files: File[], mode: AnalysisMode = "auto", policy: DecisionPolicy = "enterprise_balanced") => {
      setError(null);
      setBusy(true);
      try {
        const res = await uploadBatch(files, mode, policy);
        setBatchId(res.batch_id || null);
        const items = res.accepted.map((a) => ({ job_id: a.job_id, filename: a.filename, done: false }));
        setBatchJobs(items);
        for (const item of items) {
          let attempts = 0;
          while (attempts < 400) {
            attempts += 1;
            const out = await fetchAnalysis(item.job_id);
            if (out.done) {
              const triage = out.result.fusion?.quality_profile?.enterprise_triage;
              setBatchJobs((prev) =>
                prev.map((x) =>
                  x.job_id === item.job_id
                    ? {
                        ...x,
                        done: true,
                        verdict: out.result.fusion?.verdict,
                        auth: out.result.fusion?.authenticity_score,
                        threat: triage?.threat_label || undefined,
                      }
                    : x,
                ),
              );
              if (items[0]?.job_id === item.job_id) {
                setResult(out.result);
              }
              break;
            }
            await new Promise((r) => setTimeout(r, 700));
          }
        }
        setBusy(false);
        getSystemResources().then(setSysRes).catch(() => {});
      } catch (err: any) {
        setBusy(false);
        setError(err?.message || "批量送检失败");
      }
    },
    [],
  );

  const toolByName = useMemo(() => {
    const map: Record<string, any> = {};
    (result?.tool_results || []).forEach((tool) => {
      map[tool.tool] = tool;
    });
    return map;
  }, [result]);

  const rppgTool =
    toolByName.rppg || toolByName.pyvhr || toolByName.rppg_toolbox;
  const aasistTool = toolByName.aasist;
  const lfccAudioTool = toolByName.lfcc_audio;
  const audioTool = aasistTool || lfccAudioTool;
  const spectrumTool = toolByName.spectrogram;
  const deepfakeTool = toolByName.deepfakebench;
  const videoTemporalTool = toolByName.video_temporal;

  const videoOverlayUri = deepfakeTool?.overlay_uri || null;
  const videoHeatmapUri = deepfakeTool?.heatmap_uri || null;
  const audioHeatmapUri =
    lfccAudioTool?.heatmap_uri ||
    aasistTool?.heatmap_uri ||
    (spectrumTool?.artifacts || []).find((u: string) => u.endsWith(".png")) ||
    null;
  const audioOverlayUri = lfccAudioTool?.overlay_uri || null;

  const maskTool = useMemo(() => {
    for (const name of IMAGE_TOOLS) {
      if (toolByName[name]?.mask_uri) return toolByName[name];
    }
    return null;
  }, [toolByName]);

  const overlayTool = useMemo(() => {
    const tools = (result?.tool_results || []).filter((t) => t.overlay_uri);
    if (!tools.length) return null;
    return tools[0];
  }, [result]);

  const heatmapTool = useMemo(() => {
    for (const name of IMAGE_TOOLS) {
      if (toolByName[name]?.heatmap_uri) return toolByName[name];
    }
    return null;
  }, [toolByName]);

  const fftSpectrumUri = useMemo(() => {
    for (const tool of result?.tool_results || []) {
      const hit = (tool.artifacts || []).find((u) => u.includes("_fft2d.png"));
      if (hit) return hit;
    }
    return null;
  }, [result]);

  const compressionTool = toolByName.compression;

  const isVideo =
    result?.media?.modality === "video" || result?.media?.modality === "av";
  const isImage = result?.media?.modality === "image";
  const isAudio = result?.media?.modality === "audio";
  const hasAudioChannel =
    isAudio ||
    result?.media?.modality === "av" ||
    !!aasistTool ||
    !!lfccAudioTool;

  const nativeCount = useMemo(() => {
    const models = health?.models || {};
    return Object.values(models).filter((m: any) => m?.backend === "native")
      .length;
  }, [health]);

  const modelCount = Object.keys(health?.models || {}).length;

  const verdict = result?.fusion.verdict ?? "inconclusive";
  const tone = verdictTone(verdict);
  const color = {
    clean: "#168160",
    signal: "#c74146",
    mid: "#9a6613",
    neutral: "#7460b6",
  }[tone];
  const authenticity = result?.fusion.authenticity_score ?? 0;
  const coverage = result?.fusion.coverage ?? 0;
  const confidencePct = Math.round(
    (result?.fusion.authenticity_score_confidence ?? 0) * 100,
  );
  const isGeneration =
    result?.media?.extra?.analysis_mode === "aigc" ||
    !!result?.tool_results.some((t) => t.tool === "effort");
  const review = result ? reviewGuidance(result) : null;
  const verdictLabel =
    review?.title ??
    (isAudio
      ? verdict === "manipulated"
        ? "发现语音合成 / 伪造迹象"
        : "未发现明确的语音伪造迹象"
      : isVideo
        ? verdict === "manipulated"
          ? isGeneration
            ? "发现 AI 生成视频迹象"
            : "发现视频深度伪造迹象"
          : isGeneration
            ? "未发现明确的 AI 生成视频迹象"
            : "未发现明确的视频伪造迹象"
        : isGeneration
          ? verdict === "manipulated"
            ? "发现 AI 生成迹象"
            : "未发现明确的 AI 生成迹象"
          : verdict === "manipulated"
            ? "发现修改痕迹"
            : "未发现明确的修改痕迹");
  const failedTools = (result?.tool_results || []).filter(
    (t) => t.status !== "ok",
  ).length;
  const latestStatusText = useMemo(() => {
    const last = events.length > 0 ? events[events.length - 1] : null;
    return last ? plainLanguage(last.message) : null;
  }, [events]);
  const jumpToAnalysis = useCallback(() => {
    document
      .getElementById("analysis")
      ?.scrollIntoView({ behavior: "smooth", block: "start" });
  }, []);

  return (
    <div className="app-shell workbench">
      <aside className="wb-sidebar">
        <Link href="/" className="wb-brand">
          <span>
            <Icon name="scan" size={25} />
          </span>
          <div>
            鉴微 <small>Jianwei</small>
            <p>数字取证智能体</p>
          </div>
        </Link>
        <div className="wb-nav-label">工作空间</div>
        <nav aria-label="工作台导航">
          <a
            href="#intake"
            className={section === "intake" ? "selected" : ""}
            onClick={() => setSection("intake")}
          >
            <Icon name="upload" size={19} />
            检材分析<span>↗</span>
          </a>
          <a
            href="#analysis"
            className={section === "analysis" ? "selected" : ""}
            onClick={() => setSection("analysis")}
          >
            <Icon name="chart" size={19} />
            分析结果{result && <i />}
          </a>
          <button
            type="button"
            disabled={!result}
            onClick={() => {
              setTab("evidence");
              setSection("evidence");
              document.getElementById("analysis-content")?.scrollIntoView({
                behavior: matchMedia("(prefers-reduced-motion: reduce)").matches
                  ? "auto"
                  : "smooth",
              });
            }}
            className={section === "evidence" ? "selected" : ""}
          >
            <Icon name="layers" size={19} />
            证据链<small>{result?.evidence.length || 0}</small>
          </button>
          <a
            href="#models"
            className={section === "models" ? "selected" : ""}
            onClick={() => setSection("models")}
          >
            <Icon name="cpu" size={19} />
            检测能力
          </a>
        </nav>
        <div className="wb-sidebar-bottom">
          <div className="wb-engine">
            <span>
              <i className={health ? "online" : ""} />
              {health ? "取证引擎已连接" : "取证引擎未连接"}
            </span>
            <p>
              {health
                ? `${nativeCount} 个检测模型 / ${modelCount} 项检测方法`
                : "请检查服务或配置访问密钥"}
            </p>
            <button type="button" onClick={loadHealth}>
              <Icon name="refresh" size={13} />
              刷新状态
            </button>
          </div>
          <Link href="/">
            <Icon name="shield" size={16} />
            返回鉴微官网 <span>↗</span>
          </Link>
        </div>
      </aside>
      <header className="app-header">
        <div className="container app-header-inner">
          <div className="wb-breadcrumb">
            <span>工作空间</span>
            <b>/</b>数字取证
          </div>
          <div className="header-meta">
            {sysRes && (
              <div style={{ display: "flex", alignItems: "center", gap: 6, fontSize: 11.5, color: "var(--ink-2)", background: "var(--panel-2)", border: "1px solid var(--rule-soft)", borderRadius: 999, padding: "4px 10px" }}>
                <span style={{ fontFamily: "var(--mono)" }}>
                  RAM 余 {(sysRes.host_memory.available_mb / 1024).toFixed(1)}G
                  {sysRes.gpu_memory.available ? ` · VRAM 余 ${(sysRes.gpu_memory.free_mb / 1024).toFixed(1)}G` : ""}
                </span>
                <select
                  aria-label="资源档位"
                  value={sysRes.configured_profile}
                  onChange={(e) => {
                    const prof = e.target.value as ResourceProfile;
                    void setResourceProfile(prof).then((r) => setSysRes(r.snapshot)).catch(() => {});
                  }}
                  style={{ background: "transparent", border: "none", color: "var(--teal)", fontWeight: 600, fontSize: 11, cursor: "pointer" }}
                >
                  <option value="auto">智能自适应({sysRes.effective_profile})</option>
                  <option value="low_memory">低内存流式(≤16G)</option>
                  <option value="balanced">均衡模式</option>
                  <option value="enterprise">企业高并发</option>
                </select>
                {sysRes.resident_models.length > 0 && (
                  <button
                    type="button"
                    onClick={() => void unloadIdleModels().then((r) => setSysRes(r.snapshot)).catch(() => {})}
                    title={`当前常驻 ${sysRes.resident_models.join(", ")}，点击立即释放`}
                    style={{ border: "none", background: "var(--teal-soft)", color: "var(--teal)", borderRadius: 999, padding: "2px 7px", fontSize: 10.5, cursor: "pointer" }}
                  >
                    释放({sysRes.resident_models.length})
                  </button>
                )}
              </div>
            )}
            <a href="#guide" className="wb-help">
              <Icon name="info" size={16} />
              使用指引
            </a>
            <span className={`chip ${health ? "ok" : "err"}`}>
              <span className="dot" />
              {health ? "服务在线" : "服务未连接"}
            </span>
            <ApiKeyControl onApplied={loadHealth} />
          </div>
        </div>
      </header>

      <main className="main">
        <div className="container">
          <div className="workspace-welcome">
            <div>
              <span>鉴微取证工作台</span>
              <h1>从一份检材，开始探寻真实。</h1>
              <p>上传、分析、复核，让每一个结论都有迹可循。</p>
            </div>
            <div className="wb-session">
              <Icon name="shield" size={19} />
              <div>
                可追溯的分析过程<small>证据留痕 · 结果可复核</small>
              </div>
            </div>
          </div>
          <div className="wb-stepper" aria-label="当前分析进度">
            {["提交检材", "智能分析", "证据复核", "导出报告"].map(
              (label, index) => (
                <div
                  key={label}
                  className={
                    (result ? index <= 2 : busy ? index <= 1 : index === 0)
                      ? "current"
                      : ""
                  }
                >
                  <span>
                    {result && index < 2 ? (
                      <Icon name="check" size={13} />
                    ) : (
                      index + 1
                    )}
                  </span>
                  <b>{label}</b>
                  {index < 3 && <i />}
                </div>
              ),
            )}
          </div>
          {needsKey && (
            <div className="error-banner" style={{ marginBottom: 14 }}>
              <span className="ico">
                <Icon name="shield" size={16} />
              </span>
              该鉴定台已启用严格访问控制。点击右上角填写 X-API-Key
              后方可提交检材进行深度检验。
            </div>
          )}

          {/* ------------------------------ 重编码与灵敏度分析提示卡片 */}
          {result &&
            (() => {
              const qe = Number(
                result.fusion.quality_profile?.quality_estimate,
              );
              const gens = Number(
                result.fusion.sensitivity?.encode_generations ||
                  result.fusion.quality_profile?.encode_generations ||
                  0,
              );
              const tpr = Number(result.fusion.sensitivity?.expected_tpr);
              const reencode =
                Boolean(result.fusion.sensitivity?.out_of_support) ||
                gens >= 2 ||
                (qe > 0 && qe < 80);
              const tprTxt = tpr > 0 ? `${Math.round(tpr * 100)}%` : "约 11%";
              const byCat = (result.fusion.sensitivity?.by_category ||
                {}) as Record<string, { clean?: number; reencoded?: number }>;
              const catRows = [
                { key: "splice", label: "拼接篡改 (Splice)" },
                { key: "copy_move", label: "复制粘贴 (Copy-Move)" },
              ].filter((r) => byCat[r.key]);

              return (
                <>
                  {reencode && (
                    <div
                      className="sheet"
                      style={{
                        marginBottom: 14,
                        borderColor: "var(--amber-line)",
                        background:
                          "linear-gradient(90deg, var(--amber-soft) 0%, rgba(245,165,36,0.02) 100%)",
                        borderLeft: "4px solid var(--amber)",
                        padding: "12px 16px",
                      }}
                    >
                      <div
                        style={{
                          display: "flex",
                          alignItems: "center",
                          gap: 8,
                          color: "var(--amber)",
                          fontWeight: 600,
                        }}
                      >
                        <Icon name="alert" size={15} />
                        检材存在二次压缩 / 重编码痕迹
                        {gens >= 2
                          ? `（估计代数 ≥${gens} 代）`
                          : qe > 0
                            ? `（估计 JPEG 质量因子 q${Math.round(qe)}）`
                            : ""}
                      </div>
                      <div
                        style={{
                          fontSize: 12.5,
                          color: "var(--ink-2)",
                          marginTop: 4,
                          lineHeight: 1.6,
                        }}
                      >
                        按最差类别估计检出率（TPR）约为{" "}
                        <strong>{tprTxt}</strong>
                        ；若为复制粘贴篡改，重编码后敏感度仅约
                        11%，此时阴性结果不可作为绝对排除证据。
                      </div>
                    </div>
                  )}

                  {catRows.length > 0 && (
                    <div
                      className="sheet"
                      style={{ marginBottom: 14, padding: "14px 18px" }}
                    >
                      <div
                        style={{
                          display: "flex",
                          alignItems: "center",
                          justifyContent: "space-between",
                          marginBottom: 8,
                        }}
                      >
                        <div
                          style={{
                            fontWeight: 600,
                            fontSize: 13,
                            display: "flex",
                            alignItems: "center",
                            gap: 6,
                          }}
                        >
                          <Icon
                            name="chart"
                            size={14}
                            style={{ color: "var(--teal)" }}
                          />
                          基准数据集标定检出率（CASIA2 Calibration）
                        </div>
                        <span className="tag">类别未知时按最劣保障</span>
                      </div>
                      <table
                        style={{
                          width: "100%",
                          borderCollapse: "collapse",
                          fontSize: 12.5,
                        }}
                      >
                        <thead>
                          <tr
                            style={{
                              textAlign: "left",
                              color: "var(--ink-dim)",
                              borderBottom: "1px solid var(--rule-soft)",
                            }}
                          >
                            <th style={{ padding: "6px 0", fontWeight: 500 }}>
                              篡改类型
                            </th>
                            <th style={{ padding: "6px 0", fontWeight: 500 }}>
                              原始未压缩 (Clean)
                            </th>
                            <th style={{ padding: "6px 0", fontWeight: 500 }}>
                              重编码后 (Re-encoded)
                            </th>
                          </tr>
                        </thead>
                        <tbody>
                          {catRows.map((row) => {
                            const entry = byCat[row.key] || {};
                            const clean =
                              typeof entry.clean === "number"
                                ? `${Math.round(entry.clean * 100)}%`
                                : "—";
                            const reenc =
                              typeof entry.reencoded === "number"
                                ? `${Math.round(entry.reencoded * 100)}%`
                                : "—";
                            return (
                              <tr
                                key={row.key}
                                style={{
                                  borderBottom: "1px solid var(--rule-soft)",
                                }}
                              >
                                <td
                                  style={{
                                    padding: "8px 0",
                                    color: "var(--ink)",
                                  }}
                                >
                                  {row.label}
                                </td>
                                <td
                                  style={{
                                    padding: "8px 0",
                                    color: "var(--moss)",
                                    fontFamily: "var(--mono)",
                                  }}
                                >
                                  {clean}
                                </td>
                                <td
                                  style={{
                                    padding: "8px 0",
                                    fontFamily: "var(--mono)",
                                    color:
                                      row.key === "copy_move"
                                        ? "var(--amber)"
                                        : "var(--ink-2)",
                                    fontWeight:
                                      row.key === "copy_move" ? 600 : 400,
                                  }}
                                >
                                  {reenc}
                                </td>
                              </tr>
                            );
                          })}
                        </tbody>
                      </table>
                    </div>
                  )}

                  {(() => {
                    const n = result.narrative || {};
                    const conclusion = n.conclusion || [];
                    const groups: Array<{
                      title: string;
                      lines: string[];
                      icon: any;
                    }> = [
                      {
                        title: "可疑区域定性解读",
                        lines: n.localization_note || [],
                        icon: "target",
                      },
                      {
                        title: "多通道证据一致性分析",
                        lines: n.consistency || [],
                        icon: "layers",
                      },
                      {
                        title: "检验局限与不确定性",
                        lines: n.limitations || [],
                        icon: "alert",
                      },
                      {
                        title: "建议人工复核要点",
                        lines: n.review_points || [],
                        icon: "check",
                      },
                    ].filter((g) => g.lines.length > 0);

                    if (conclusion.length === 0 && groups.length === 0)
                      return null;

                    return (
                      <div
                        className="sheet"
                        style={{ marginBottom: 14, padding: "16px 20px" }}
                      >
                        <div
                          style={{
                            display: "flex",
                            alignItems: "center",
                            gap: 8,
                            fontWeight: 600,
                            fontSize: 13.5,
                            marginBottom: 10,
                            color: "var(--ink)",
                            borderBottom: "1px solid var(--rule-soft)",
                            paddingBottom: 8,
                          }}
                        >
                          <Icon
                            name="file"
                            size={15}
                            style={{ color: "var(--teal)" }}
                          />
                          智能检验报告摘要与分析意见
                        </div>
                        {conclusion.length > 0 && (
                          <ul
                            style={{
                              margin: 0,
                              paddingLeft: 18,
                              lineHeight: 1.8,
                              fontSize: 13,
                            }}
                          >
                            {conclusion.map((line, index) => (
                              <li
                                key={`c-${index}`}
                                style={{ color: "var(--ink)" }}
                              >
                                {line}
                              </li>
                            ))}
                          </ul>
                        )}
                        {groups.map((group) => (
                          <div key={group.title} style={{ marginTop: 14 }}>
                            <div
                              style={{
                                color: "var(--teal)",
                                fontWeight: 600,
                                fontSize: 12.5,
                                marginBottom: 6,
                                display: "flex",
                                alignItems: "center",
                                gap: 6,
                              }}
                            >
                              <Icon name={group.icon} size={13} />
                              {group.title}
                            </div>
                            <ul
                              style={{
                                margin: 0,
                                paddingLeft: 18,
                                lineHeight: 1.75,
                                fontSize: 12.5,
                                color: "var(--ink-2)",
                              }}
                            >
                              {group.lines.map((line, index) => (
                                <li key={`${group.title}-${index}`}>{line}</li>
                              ))}
                            </ul>
                          </div>
                        ))}
                      </div>
                    );
                  })()}
                </>
              );
            })()}

          {result &&
            (result.fusion.low_independence ||
              (result.fusion.n_usable || 0) <
                (result.fusion.min_usable_required || 0) ||
              (result.fusion.unvalidated_modalities &&
                result.fusion.unvalidated_modalities.length > 0)) && (
              <div
                className="sheet"
                style={{
                  marginBottom: 14,
                  borderColor: "var(--amber-line)",
                  borderLeft: "4px solid var(--amber)",
                  background: "var(--amber-soft)",
                  color: "var(--amber)",
                  fontSize: 12.5,
                  padding: "12px 16px",
                }}
              >
                {(result.fusion.n_usable || 0) <
                (result.fusion.min_usable_required || 2)
                  ? `完成的有效检查仅 ${result.fusion.n_usable} 项，未达到判断所需数量 ${result.fusion.min_usable_required}——遵循证据严谨性原则，单一方法的结果不足以直接下结论。`
                  : result.fusion.unvalidated_modalities &&
                      result.fusion.unvalidated_modalities.length > 0
                    ? `检材包含未在全量真实库上通过基准验收的模态通道（${result.fusion.unvalidated_modalities.join("、")}），系统已自动上调决断置信门槛。`
                    : null}
              </div>
            )}

          {batchJobs.length > 0 && (() => {
            const doneList = batchJobs.filter((b) => b.done);
            const passCnt = doneList.filter((b) => b.verdict === "genuine").length;
            const rejectCnt = doneList.filter((b) => b.verdict === "manipulated").length;
            const reviewCnt = doneList.filter((b) => b.verdict !== "genuine" && b.verdict !== "manipulated").length;
            const autoRate = doneList.length > 0 ? Math.round(((passCnt + rejectCnt) / doneList.length) * 100) : 0;
            return (
              <div className="sheet" style={{ marginTop: 14, marginBottom: 14, padding: "14px 18px" }}>
                <div style={{ display: "flex", flexWrap: "wrap", justifyContent: "space-between", alignItems: "center", gap: 8, marginBottom: 10 }}>
                  <div style={{ display: "flex", alignItems: "center", gap: 10, flexWrap: "wrap" }}>
                    <strong style={{ fontSize: 13 }}>企业批量智能分流看板（{doneList.length}/{batchJobs.length}）</strong>
                    <span className="tag" style={{ color: "var(--moss)" }}>自动放行 {passCnt}</span>
                    <span className="tag" style={{ color: "var(--coral)" }}>自动拦截 {rejectCnt}</span>
                    <span className="tag" style={{ color: "var(--amber)" }}>人工复核 {reviewCnt}</span>
                    {doneList.length > 0 && (
                      <span className="tag" style={{ color: "var(--teal)" }}>全自动处置率 {autoRate}%</span>
                    )}
                  </div>
                  <div style={{ display: "flex", gap: 6 }}>
                    {batchId && doneList.length > 0 && (
                      <a
                        href={`/api/enterprise/batch/${batchId}/export.csv`}
                        className="btn btn-ghost"
                        style={{ padding: "3px 10px", fontSize: 11.5, textDecoration: "none" }}
                      >
                        导出 CSV 审计表
                      </a>
                    )}
                    <button type="button" className="btn btn-ghost" style={{ padding: "3px 8px", fontSize: 11 }} onClick={() => { setBatchJobs([]); setBatchId(null); }}>收起</button>
                  </div>
                </div>
                <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fill, minmax(240px, 1fr))", gap: 8 }}>
                  {batchJobs.map((bj) => (
                    <button
                      key={bj.job_id}
                      type="button"
                      className="btn btn-ghost"
                      title={bj.threat || bj.filename}
                      style={{ justifyContent: "space-between", textAlign: "left", padding: "8px 10px", fontSize: 12 }}
                      onClick={() => {
                        if (bj.done) void fetchAnalysis(bj.job_id).then((o) => { if (o.done) setResult(o.result); });
                      }}
                    >
                      <span style={{ overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap", maxWidth: 145 }}>{bj.filename}</span>
                      <span style={{ fontFamily: "var(--mono)", fontSize: 11, fontWeight: 600, color: bj.verdict === "manipulated" ? "var(--coral)" : bj.verdict === "genuine" ? "var(--moss)" : "var(--amber)" }}>
                        {bj.done ? (bj.verdict === "genuine" ? "自动放行" : bj.verdict === "manipulated" ? "自动拦截" : "转复核") : "排队检测中…"}
                      </span>
                    </button>
                  ))}
                </div>
              </div>
            );
          })()}

          {/* ------------------------------ 上传受检面板 */}
          <div id="intake" className="wb-intake-layout">
            <UploadPanel
              onAnalyze={handleAnalyze}
              onAnalyzeBatch={handleAnalyzeBatch}
              busy={busy}
              progress={progress}
              statusText={latestStatusText}
              onJumpToAnalysis={jumpToAnalysis}
              error={error}
            />
            <aside className="wb-context">
              <section className="wb-brief" id="guide">
                <div className="wb-brief-heading">
                  <span>
                    <Icon name="layers" size={18} />
                    证据，由此汇聚
                  </span>
                  <span className="wb-mini-label">多模态分析</span>
                </div>
                <div className="wb-evidence-art" aria-hidden="true">
                  <div className="wb-art-ring" />
                  <div className="wb-art-file wb-art-back">
                    <Icon name="audio" size={33} />
                  </div>
                  <div className="wb-art-file wb-art-mid">
                    <Icon name="video" size={35} />
                  </div>
                  <div className="wb-art-file wb-art-front">
                    <Icon name="scan" size={42} />
                    <i />
                    <i />
                    <i />
                  </div>
                  <span className="wb-art-shield">
                    <Icon name="shield" size={22} />
                  </span>
                </div>
                <h2>看见表象之下的线索</h2>
                <p>
                  多模型交叉分析，汇集像素、频域与时序特征，为专业复核提供依据。
                </p>
                <div className="wb-brief-tags">
                  <span>篡改定位</span>
                  <span>生成检测</span>
                  <span>证据融合</span>
                </div>
              </section>
              <section className="wb-guide">
                <h3>
                  <Icon name="info" size={16} />
                  让分析更可靠
                </h3>
                <ul>
                  <li>优先上传原始文件，避免截图与重复压缩。</li>
                  <li>选择与检验目的对应的分析模式。</li>
                  <li>结合可疑区域、帧级曲线与声学频谱复核结果。</li>
                </ul>
              </section>
            </aside>
          </div>
          {!result && (
            <section
              id="analysis"
              className="wb-analysis-empty"
              aria-live="polite"
            >
              <span
                className={busy ? "wb-empty-symbol working" : "wb-empty-symbol"}
              >
                <Icon name={busy ? "scan" : "chart"} size={26} />
              </span>
              <div>
                <h2>
                  {busy
                    ? `正在分析检材 · ${Math.round(progress * 100)}%`
                    : "分析结果将在这里呈现"}
                </h2>
                <p>
                  {busy
                    ? "正在逐项检查文件。你可以在下方查看实时执行记录。"
                    : "提交检材后，可查看检测结论、可疑区域、各项检查结果和完整证据链。"}
                </p>
              </div>
              <span className="wb-empty-status">
                {busy ? "分析中" : "等待检材"}
              </span>
            </section>
          )}
          {busy && (
            <div className="sheet wb-live">
              <AgentEventStream events={events} live={live} />
            </div>
          )}

          {/* 进度条 */}
          {busy && (
            <div
              className="sheet"
              style={{ marginBottom: 14, padding: "4px 0" }}
            >
              <div className="progress-track">
                <div
                  className="progress-fill"
                  style={{ width: `${progress * 100}%` }}
                />
              </div>
            </div>
          )}

          {result && (
            <>
              {/* ---------------------------- 判定结果大看板 */}
              <div
                id="analysis"
                className={`verdict is-${tone}`}
                style={{ marginBottom: 14 }}
              >
                <div className="verdict-head">
                  <span
                    className={`stamp ${
                      tone === "clean"
                        ? "clean"
                        : tone === "mid"
                          ? "mid"
                          : tone === "neutral"
                            ? "neutral"
                            : ""
                    }`}
                  >
                    <Icon
                      name={
                        tone === "clean"
                          ? "check"
                          : tone === "neutral"
                            ? "activity"
                            : "alert"
                      }
                      size={15}
                      strokeWidth={2.2}
                    />
                    {verdictLabel}
                  </span>
                  <div className="verdict-file">
                    <strong>{result.media?.filename}</strong>
                    <span className="sep">|</span>
                    <code>ID: {result.job_id.slice(0, 16)}</code>
                    <span className="sep">|</span>
                    {isAudio
                      ? `${result.media?.audio_sample_rate || 16000} Hz`
                      : `${result.media?.width}×${result.media?.height}`}
                    {result.media?.duration_sec
                      ? ` · ${result.media.duration_sec.toFixed(2)}s`
                      : ""}
                    <span className="sep">|</span>
                    耗时 {result.duration_ms} ms
                  </div>
                </div>

                <div className="verdict-body">
                  <div className="wb-result-explanation">
                    <h2>{verdictLabel}</h2>
                    <p>
                      {isAudio
                        ? "本次通过原始波形图注意力（AASIST）与线性频谱相位网络（LFCC-Phase）联合检验音频是否存在 AI 合成或声纹克隆迹象。"
                        : isVideo
                          ? isGeneration
                            ? "本次对视频抽样关键帧执行多通道 AI 生成伪影检测，评估整段画面的合成特征。"
                            : `本次通过人脸深度伪造空间检测、时序频空序列网络与生理信号联合检验视频伪造痕迹${result.media?.modality === "av" ? "，并同步对伴随音轨执行声学鉴伪" : ""}。`
                          : isGeneration
                            ? "本次检查图像是否有 AI 生成迹象，不等于检查所有局部修图。"
                            : "本次检查内容是否被局部修改或伪造，不等于判断是否由 AI 生成。"}
                    </p>
                    <p>
                      {review?.explanation ?? "请结合原始文件与来源，核实本次自动检测的发现。"}
                    </p>
                    <strong>建议下一步</strong>
                    <p>
                      {review?.next ?? (verdict === "manipulated"
                        ? "查看下方检查明细和可疑区域，确认是否由正常编辑、压缩或内容特征造成。"
                        : "优先使用原始文件，并结合文件来源核对结果。")}
                    </p>
                  </div>
                  <details className="wb-score-details">
                    <summary>查看检测参考指标（分数不是判假概率）</summary>
                    <div
                      style={{
                        display: "flex",
                        gap: 28,
                        alignItems: "center",
                        flexWrap: "wrap",
                      }}
                    >
                      <ConfidenceGauge
                        value={authenticity}
                        color={color}
                        label="模型参考分"
                      />
                      <div style={{ flex: 1, minWidth: 280 }}>
                        <div
                          className="readout-row"
                          style={{ borderTop: "none" }}
                        >
                          <div className="readout">
                            <div className="readout-label">模型参考分</div>
                            <div
                              className={`readout-value ${
                                tone === "clean"
                                  ? "moss"
                                  : tone === "signal"
                                    ? "signal"
                                    : tone === "mid"
                                      ? "amber"
                                      : "neutral"
                              }`}
                            >
                              {Math.round(authenticity * 100)}%
                            </div>
                            <div className="readout-sub">
                              异常参考分 {Math.round((1 - authenticity) * 100)}%
                            </div>
                          </div>
                          <div className="readout">
                            <div className="readout-label">证据充分程度</div>
                            <div className="readout-value sm teal">
                              {confidencePct}%
                            </div>
                            <div className="readout-sub">
                              检查结果一致程度{" "}
                              {result.fusion.agreement === null
                                ? "不适用"
                                : pct(result.fusion.agreement)}
                            </div>
                          </div>
                          <div className="readout">
                            <div className="readout-label">有效检查</div>
                            <div className="readout-value sm">
                              {result.fusion.n_usable}/{result.fusion.n_planned}
                            </div>
                            <div className="readout-sub">
                              {failedTools
                                ? `${failedTools} 项未产生有效输出`
                                : "所有检查均已完成"}
                            </div>
                          </div>
                          <div className="readout">
                            <div className="readout-label">结论分歧</div>
                            <div className="readout-value sm">
                              {result.conflicts.length}
                            </div>
                            <div className="readout-sub">需专家人工复核</div>
                          </div>
                        </div>

                        <div className="coverage" style={{ marginTop: 14 }}>
                          <div className="coverage-track">
                            <div
                              className={`coverage-fill ${coverage < 0.5 ? "low" : ""}`}
                              style={{
                                width: `${Math.max(2, coverage * 100)}%`,
                              }}
                            />
                          </div>
                          <div className="coverage-note">
                            <span>证据完整覆盖度 {pct(coverage)}</span>
                            <span>
                              {result.fusion.n_usable}/{result.fusion.n_planned} 项计划内检查提供了可用证据
                            </span>
                          </div>
                        </div>

                        <div
                          style={{
                            marginTop: 10,
                            fontSize: 12.5,
                            lineHeight: 1.55,
                            color: "var(--ink-2)",
                          }}
                        >
                          {result.fusion.inconclusive_reason
                            ? `未能确定的原因：${plainLanguage(result.fusion.inconclusive_reason)}`
                            : result.fusion.confidence_reasons?.[0] || ""}
                        </div>
                      </div>
                    </div>

                    {/* 模态细分评分 */}
                    {Object.keys(result.fusion.per_modality).length > 0 && (
                      <div className="readout-row" style={{ marginTop: 16 }}>
                        {Object.entries(result.fusion.per_modality).map(
                          ([bucket, score]) => (
                            <div className="readout" key={bucket}>
                              <div className="readout-label">
                                {MODALITY_LABELS[bucket] || bucket}
                              </div>
                              <div className="readout-value sm">
                                {Math.round(score * 100)}%
                              </div>
                              <div className="readout-sub">
                                <div className="score-bar">
                                  <span
                                    style={{
                                      width: `${Math.min(100, score * 100)}%`,
                                      background:
                                        score > 0.5
                                          ? "var(--signal)"
                                          : "var(--moss)",
                                    }}
                                  />
                                </div>
                              </div>
                            </div>
                          ),
                        )}
                      </div>
                    )}
                  </details>
                </div>
              </div>

              {/* ---------------------------- 主体工作区 + 侧边栏 */}
              <div id="analysis-content" className="grid grid-sidebar">
                <div className="grid">
                  <div className="sheet">
                    <div className="segmented">
                      <button
                        className={tab === "overview" ? "active" : ""}
                        onClick={() => setTab("overview")}
                        type="button"
                      >
                        <Icon name="image" size={13} />
                        可视化检验
                      </button>
                      <button
                        className={tab === "operators" ? "active" : ""}
                        onClick={() => setTab("operators")}
                        type="button"
                      >
                        <Icon name="cpu" size={13} />
                        检查明细
                        <span className="badge-count">
                          {result.tool_results.length}
                        </span>
                      </button>
                      <button
                        className={tab === "evidence" ? "active" : ""}
                        onClick={() => setTab("evidence")}
                        type="button"
                      >
                        <Icon name="layers" size={13} />
                        证据链溯源
                        <span className="badge-count">
                          {result.evidence.length}
                        </span>
                      </button>
                    </div>

                    {tab === "overview" && (
                      <div className="section">
                        {isVideo && (
                          <div style={{ marginBottom: 16 }}>
                            <div
                              className={
                                videoOverlayUri || videoHeatmapUri
                                  ? "media-split"
                                  : undefined
                              }
                            >
                              {objectUrl && (
                                <div>
                                  <div className="media-caption">
                                    <span>
                                      原始视频检材画面
                                      {result.media?.modality === "av"
                                        ? " · 音视频联合取证"
                                        : ""}
                                    </span>
                                    {(videoHeatmapUri || heatmapTool?.heatmap_uri) && (
                                      <a
                                        href={artifactUrl(
                                          (videoHeatmapUri ||
                                            heatmapTool?.heatmap_uri) as string,
                                        )}
                                        target="_blank"
                                        rel="noreferrer"
                                      >
                                        查看帧级风险曲线 ↗
                                      </a>
                                    )}
                                  </div>
                                  <VideoPlayer src={objectUrl} />
                                </div>
                              )}
                              {(videoOverlayUri || videoHeatmapUri) && (
                                <div>
                                  <div className="media-caption">
                                    <span>
                                      {videoOverlayUri
                                        ? "可疑人脸关键帧定位 · 风险标注"
                                        : "视频帧级风险分布与 95% 置信区间"}
                                    </span>
                                    <a
                                      href={artifactUrl(
                                        (videoOverlayUri || videoHeatmapUri) as string,
                                      )}
                                      target="_blank"
                                      rel="noreferrer"
                                    >
                                      查看原尺寸 ↗
                                    </a>
                                  </div>
                                  <div className="media-box">
                                    <img
                                      src={artifactUrl(
                                        (videoOverlayUri || videoHeatmapUri) as string,
                                      )}
                                      alt="视频人脸伪造关键帧定位图"
                                    />
                                  </div>
                                </div>
                              )}
                            </div>

                            {((videoOverlayUri && videoHeatmapUri) ||
                              audioHeatmapUri) && (
                              <div
                                className={
                                  videoOverlayUri &&
                                  videoHeatmapUri &&
                                  audioHeatmapUri
                                    ? "media-split"
                                    : undefined
                                }
                                style={{ marginTop: 16 }}
                              >
                                {videoOverlayUri && videoHeatmapUri && (
                                  <div>
                                    <div className="media-caption">
                                      <span>
                                        帧级伪造风险曲线与 95% 置信区间
                                        {videoTemporalTool
                                          ? " · 时序协同"
                                          : ""}
                                      </span>
                                      <a
                                        href={artifactUrl(videoHeatmapUri)}
                                        target="_blank"
                                        rel="noreferrer"
                                      >
                                        查看原尺寸 ↗
                                      </a>
                                    </div>
                                    <div className="media-box">
                                      <img
                                        src={artifactUrl(videoHeatmapUri)}
                                        alt="视频帧级风险与置信区间图"
                                      />
                                    </div>
                                  </div>
                                )}
                                {audioHeatmapUri && (
                                  <div>
                                    <div className="media-caption">
                                      <span>
                                        伴随音轨波形与线性 STFT 频谱异常（0–8 kHz）
                                      </span>
                                      <a
                                        href={artifactUrl(audioHeatmapUri)}
                                        target="_blank"
                                        rel="noreferrer"
                                      >
                                        查看原尺寸 ↗
                                      </a>
                                    </div>
                                    <div className="media-box">
                                      <img
                                        src={artifactUrl(audioHeatmapUri)}
                                        alt="伴随音轨频谱鉴伪图"
                                      />
                                    </div>
                                  </div>
                                )}
                              </div>
                            )}
                          </div>
                        )}

                        {isImage && (
                          <div className="media-split">
                            <div>
                              <div className="media-caption">
                                <span>
                                  原始受检图像
                                  {maskTool
                                    ? ` · ${toolLabel(maskTool.tool)} 像素定位`
                                    : ""}
                                </span>
                                {maskTool?.mask_uri && (
                                  <a
                                    href={artifactUrl(maskTool.mask_uri)}
                                    target="_blank"
                                    rel="noreferrer"
                                  >
                                    查看二值掩码 ↗
                                  </a>
                                )}
                              </div>
                              <MaskOverlay
                                src={objectUrl || ""}
                                objectUrl={objectUrl}
                                maskSrc={
                                  maskTool?.mask_uri
                                    ? artifactUrl(maskTool.mask_uri)
                                    : null
                                }
                              />
                            </div>
                            {(overlayTool?.overlay_uri ||
                              heatmapTool?.heatmap_uri) && (
                              <div>
                                <div className="media-caption">
                                  <span>
                                    {overlayTool
                                      ? `${["spec_clip", "npr", "effort"].includes(overlayTool.tool) ? "AI 生成频空伪影叠加" : "可疑伪造区域叠加"} · ${toolLabel(overlayTool.tool)}`
                                      : `${["spec_clip", "npr", "effort"].includes(heatmapTool!.tool) ? "AI 生成响应热力图" : "篡改置信度热力图"} · ${toolLabel(heatmapTool!.tool)}`}
                                  </span>
                                  {overlayTool?.heatmap_uri && (
                                    <a
                                      href={artifactUrl(
                                        overlayTool.heatmap_uri,
                                      )}
                                      target="_blank"
                                      rel="noreferrer"
                                    >
                                      纯热力图 ↗
                                    </a>
                                  )}
                                  {!overlayTool && heatmapTool?.heatmap_uri && (
                                    <span>
                                      嫌疑分值{" "}
                                      {suspicionText(
                                        heatmapTool.localization_score ?? 0,
                                      )}
                                    </span>
                                  )}
                                </div>
                                <div className="media-box">
                                  <img
                                    src={artifactUrl(
                                      (overlayTool?.overlay_uri ||
                                        heatmapTool?.heatmap_uri) as string,
                                    )}
                                    alt="可疑伪影可视化热力图"
                                  />
                                </div>
                              </div>
                            )}
                          </div>
                        )}

                        {isImage &&
                          (fftSpectrumUri ||
                            (compressionTool?.heatmap_uri &&
                              heatmapTool?.tool !== "compression" &&
                              overlayTool?.tool !== "compression")) && (
                            <div
                              className="media-split"
                              style={{ marginTop: 16 }}
                            >
                              {fftSpectrumUri && (
                                <div>
                                  <div className="media-caption">
                                    <span>
                                      二维 FFT 对数功率谱 · 扩散/GAN 周期特征
                                    </span>
                                    <a
                                      href={artifactUrl(fftSpectrumUri)}
                                      target="_blank"
                                      rel="noreferrer"
                                    >
                                      查看原尺寸 ↗
                                    </a>
                                  </div>
                                  <div className="media-box">
                                    <img
                                      src={artifactUrl(fftSpectrumUri)}
                                      alt="二维 FFT 频域功率谱"
                                    />
                                  </div>
                                </div>
                              )}
                              {compressionTool?.heatmap_uri &&
                                heatmapTool?.tool !== "compression" &&
                                overlayTool?.tool !== "compression" && (
                                  <div>
                                    <div className="media-caption">
                                      <span>
                                        JPEG 重压缩局部残差图 · 编码史与内容溯源
                                      </span>
                                      <a
                                        href={artifactUrl(
                                          compressionTool.heatmap_uri,
                                        )}
                                        target="_blank"
                                        rel="noreferrer"
                                      >
                                        查看原尺寸 ↗
                                      </a>
                                    </div>
                                    <div className="media-box">
                                      <img
                                        src={artifactUrl(
                                          compressionTool.heatmap_uri,
                                        )}
                                        alt="JPEG 重压缩局部残差图"
                                      />
                                    </div>
                                  </div>
                                )}
                            </div>
                          )}

                        {!isVideo && !isImage && (
                          <div>
                            {objectUrl && (
                              <div className="wb-audio-player">
                                <div className="wb-audio-player-meta">
                                  <span className="wb-audio-player-title">
                                    <Icon name="audio" size={16} />
                                    {result.media?.filename || "音频检材"}
                                  </span>
                                  <span className="wb-audio-player-chips">
                                    {result.media?.duration_sec ? (
                                      <span>
                                        时长 {result.media.duration_sec.toFixed(2)}s
                                      </span>
                                    ) : null}
                                    {result.media?.audio_sample_rate ? (
                                      <span>
                                        {result.media.audio_sample_rate} Hz
                                      </span>
                                    ) : null}
                                    {result.media?.audio_channels ? (
                                      <span>
                                        {result.media.audio_channels} 声道
                                      </span>
                                    ) : null}
                                  </span>
                                </div>
                                <audio
                                  controls
                                  src={objectUrl}
                                  preload="metadata"
                                />
                              </div>
                            )}
                            {(audioHeatmapUri || audioOverlayUri) ? (
                              <div className="media-split">
                                {audioHeatmapUri && (
                                  <div>
                                    <div className="media-caption">
                                      <span>
                                        语音波形风险与线性 STFT 频谱图（0–8 kHz）
                                      </span>
                                      <a
                                        href={artifactUrl(audioHeatmapUri)}
                                        target="_blank"
                                        rel="noreferrer"
                                      >
                                        查看原尺寸 ↗
                                      </a>
                                    </div>
                                    <div className="media-box">
                                      <img
                                        src={artifactUrl(audioHeatmapUri)}
                                        alt="语音波形与线性 STFT 频谱图"
                                      />
                                    </div>
                                  </div>
                                )}
                                {audioOverlayUri && (
                                  <div>
                                    <div className="media-caption">
                                      <span>
                                        频谱时序差分与相位群时延残差图（LFCC-Phase）
                                      </span>
                                      <a
                                        href={artifactUrl(audioOverlayUri)}
                                        target="_blank"
                                        rel="noreferrer"
                                      >
                                        查看原尺寸 ↗
                                      </a>
                                    </div>
                                    <div className="media-box">
                                      <img
                                        src={artifactUrl(audioOverlayUri)}
                                        alt="相位群时延残差图"
                                      />
                                    </div>
                                  </div>
                                )}
                              </div>
                            ) : (
                              <div className="empty">
                                <span className="ico">
                                  <Icon name="audio" size={20} />
                                </span>
                                请在下方查看音频分段风险曲线与声学指标
                              </div>
                            )}
                          </div>
                        )}
                      </div>
                    )}

                    {tab === "operators" && (
                      <div style={{ overflowX: "auto" }}>
                        <table className="tool-table">
                          <thead>
                            <tr>
                              <th>检验方法 / 模型</th>
                              <th>运行状态</th>
                              <th>伪造嫌疑</th>
                              <th>结果可信度</th>
                              <th>参考比重</th>
                              <th>推理耗时</th>
                              <th>生成产物</th>
                            </tr>
                          </thead>
                          <tbody>
                            {result.tool_results.map((tool) => {
                              const contribution =
                                result.fusion.weighted_contributions.find(
                                  (c) => c.tool === tool.tool,
                                );
                              return (
                                <tr key={tool.tool}>
                                  <td>
                                    <div className="tool-name">
                                      {toolLabel(tool.tool)}
                                    </div>
                                    <div className="tool-meta">
                                      {tool.tool}
                                      {tool.backend ? ` · ${tool.backend}` : ""}
                                    </div>
                                  </td>
                                  <td>
                                    <span
                                      className={`status-pill status-${tool.status}`}
                                    >
                                      {statusLabel(tool.status)}
                                    </span>
                                  </td>
                                  <td>
                                    <div className="tool-num">
                                      {suspicionText(tool.fake_score)}
                                    </div>
                                    <div
                                      className="score-bar"
                                      style={{ marginTop: 4 }}
                                    >
                                      <span
                                        style={{
                                          width: `${tool.fake_score * 100}%`,
                                          background:
                                            tool.fake_score > 0.5
                                              ? "var(--signal)"
                                              : "var(--moss)",
                                        }}
                                      />
                                    </div>
                                  </td>
                                  <td>
                                    <div className="tool-num">
                                      {Math.round(tool.reliability_score * 100)}
                                      %
                                    </div>
                                    <div
                                      className="score-bar"
                                      style={{ marginTop: 4 }}
                                    >
                                      <span
                                        style={{
                                          width: `${tool.reliability_score * 100}%`,
                                          background: "var(--teal)",
                                        }}
                                      />
                                    </div>
                                  </td>
                                  <td className="tool-num">
                                    {contribution?.feature_only ? (
                                      <span
                                        className="status-pill"
                                        title="辅助线索，不直接决定结论"
                                      >
                                        辅助参考
                                      </span>
                                    ) : contribution ? (
                                      contribution.weight.toFixed(2)
                                    ) : (
                                      "—"
                                    )}
                                    {contribution?.trust !== undefined &&
                                      contribution.trust < 1 &&
                                      !contribution.feature_only && (
                                        <div className="tool-meta">
                                          参考系数 {contribution.trust}
                                        </div>
                                      )}
                                  </td>
                                  <td className="tool-num">
                                    {(tool.latency_ms / 1000).toFixed(1)}s
                                  </td>
                                  <td>
                                    {tool.artifacts.length > 0 ? (
                                      <a
                                        href={artifactUrl(tool.artifacts[0])}
                                        target="_blank"
                                        rel="noreferrer"
                                      >
                                        {tool.artifacts.length} 件产物 ↗
                                      </a>
                                    ) : (
                                      <span className="tool-meta">—</span>
                                    )}
                                    {tool.warnings.length > 0 && (
                                      <div
                                        style={{
                                          color: "var(--amber)",
                                          fontSize: 10.5,
                                          marginTop: 3,
                                          maxWidth: 260,
                                        }}
                                      >
                                        {tool.warnings[0]}
                                      </div>
                                    )}
                                  </td>
                                </tr>
                              );
                            })}
                          </tbody>
                        </table>
                      </div>
                    )}

                    {tab === "evidence" && (
                      <div className="evidence-list">
                        {result.evidence.map((item) => (
                          <div
                            className={`evidence-item lvl-${item.level}`}
                            key={item.id}
                          >
                            <span className="evidence-step">
                              {String(item.step).padStart(2, "0")}
                            </span>
                            <div style={{ flex: 1, minWidth: 0 }}>
                              <div className="evidence-title">
                                {plainLanguage(item.title)}
                                <span className={`tag tag-${item.supports}`}>
                                  {item.supports === "fake"
                                    ? "支持伪造证据"
                                    : item.supports === "real"
                                      ? "支持真实特征"
                                      : "中性特征"}
                                </span>
                              </div>
                              <div className="evidence-desc">
                                {plainLanguage(item.description)}
                              </div>
                              {item.artifacts.length > 0 && (
                                <div className="evidence-artifacts">
                                  {item.artifacts.slice(0, 5).map((uri) => (
                                    <a
                                      key={uri}
                                      className="artifact-link"
                                      href={artifactUrl(uri)}
                                      target="_blank"
                                      rel="noreferrer"
                                    >
                                      <Icon name="file" size={10} />
                                      证据产物 ↗
                                    </a>
                                  ))}
                                </div>
                              )}
                            </div>
                          </div>
                        ))}
                      </div>
                    )}
                  </div>

                  {/* 音视频帧级/分段时序分析 */}
                  {result.timeline.length > 0 && (
                    <div className="sheet">
                      <div className="section-head">
                        <span className="section-mark signal" />
                        <Icon
                          name="activity"
                          size={14}
                          style={{ color: "var(--signal)" }}
                        />
                        <h3 className="section-title">
                          {isAudio
                            ? "音频分段伪造风险时序图"
                            : "音视频帧级/分段伪造风险时序图"}
                        </h3>
                        <span className="section-aside">
                          {result.timeline.length} 个时间点分析
                        </span>
                      </div>
                      <div className="section">
                        <EvidenceTimeline timeline={result.timeline} />
                      </div>
                    </div>
                  )}

                  {/* 生理信号分析 */}
                  {rppgTool && (
                    <div className="sheet">
                      <div className="section-head">
                        <span className="section-mark moss" />
                        <Icon
                          name="pulse"
                          size={14}
                          style={{ color: "var(--moss)" }}
                        />
                        <h3 className="section-title">
                          面部生理脉搏信号 (rPPG Analysis)
                        </h3>
                        <span className="section-aside">{rppgTool.tool}</span>
                      </div>
                      <div className="section">
                        <div
                          className="readout-row"
                          style={{ borderTop: "none", marginBottom: 12 }}
                        >
                          <div className="readout">
                            <div className="readout-label">推断心率</div>
                            <div className="readout-value sm moss">
                              {rppgTool.metrics?.bpm
                                ? `${rppgTool.metrics.bpm}`
                                : "—"}
                            </div>
                            <div className="readout-sub">BPM 搏动频率</div>
                          </div>
                          <div className="readout">
                            <div className="readout-label">信号信噪比</div>
                            <div className="readout-value sm">
                              {rppgTool.metrics?.snr_db !== undefined
                                ? `${rppgTool.metrics.snr_db}`
                                : "—"}
                            </div>
                            <div className="readout-sub">dB</div>
                          </div>
                          <div className="readout">
                            <div className="readout-label">血流信号质量</div>
                            <div className="readout-value sm">
                              {rppgTool.metrics?.quality_score !== undefined
                                ? rppgTool.metrics.quality_score.toFixed(3)
                                : "—"}
                            </div>
                            <div className="readout-sub">0–1 置信度</div>
                          </div>
                          <div className="readout">
                            <div className="readout-label">抽帧采样率</div>
                            <div className="readout-value sm">
                              {rppgTool.metrics?.sampled_fps
                                ? rppgTool.metrics.sampled_fps.toFixed(2)
                                : "—"}
                            </div>
                            <div className="readout-sub">有效 fps</div>
                          </div>
                        </div>
                        <RPPGChart metrics={rppgTool.metrics || {}} />
                      </div>
                    </div>
                  )}

                  {/* 音频伪造分析 */}
                  {hasAudioChannel && audioTool && (
                    <div className="sheet">
                      <div className="section-head">
                        <span className="section-mark amber" />
                        <Icon
                          name="audio"
                          size={14}
                          style={{ color: "var(--amber)" }}
                        />
                        <h3 className="section-title">
                          语音合成与声学特征鉴伪（双通道交叉验证）
                        </h3>
                        <span className="section-aside">
                          {[aasistTool?.tool, lfccAudioTool?.tool]
                            .filter(Boolean)
                            .join(" + ")}
                        </span>
                      </div>
                      <div className="section">
                        <div
                          className="readout-row"
                          style={{ borderTop: "none", marginBottom: 12 }}
                        >
                          {aasistTool && (
                            <div className="readout">
                              <div className="readout-label">
                                原始波形鉴伪 (AASIST)
                              </div>
                              <div className="readout-value sm amber">
                                {Math.round(aasistTool.fake_score * 100)}%
                              </div>
                              <div className="readout-sub">
                                峰值{" "}
                                {Math.round(
                                  (aasistTool.metrics?.peak ??
                                    aasistTool.fake_score) * 100,
                                )}
                                % · 可信度{" "}
                                {aasistTool.reliability_score.toFixed(2)}
                              </div>
                            </div>
                          )}
                          {lfccAudioTool && (
                            <div className="readout">
                              <div className="readout-label">
                                线性频谱相位 (LFCC-Phase)
                              </div>
                              <div className="readout-value sm teal">
                                {Math.round(lfccAudioTool.fake_score * 100)}%
                              </div>
                              <div className="readout-sub">
                                峰值{" "}
                                {Math.round(
                                  (lfccAudioTool.metrics?.peak ??
                                    lfccAudioTool.fake_score) * 100,
                                )}
                                % · 可信度{" "}
                                {lfccAudioTool.reliability_score.toFixed(2)}
                              </div>
                            </div>
                          )}
                          <div className="readout">
                            <div className="readout-label">分析滑窗数</div>
                            <div className="readout-value sm">
                              {lfccAudioTool?.metrics?.window_count ??
                                aasistTool?.metrics?.window_count ??
                                "—"}
                            </div>
                            <div className="readout-sub">
                              16 kHz 多相抗混叠采样
                            </div>
                          </div>
                        </div>
                        <FrequencySpectrum
                          metrics={
                            spectrumTool?.metrics || audioTool.metrics || {}
                          }
                        />
                      </div>
                    </div>
                  )}
                </div>

                {/* -------------------------- 侧栏信息卡片 */}
                <div className="grid" style={{ alignContent: "start" }}>
                  {/* 检材基础信息 */}
                  <div className="sheet side-block">
                    <div className="section-head">
                      <span className="section-mark" />
                      <Icon
                        name="file"
                        size={14}
                        style={{ color: "var(--teal)" }}
                      />
                      <h3 className="section-title">文件信息</h3>
                      <span className="section-aside">
                        {result.media?.modality}
                      </span>
                    </div>
                    <div className="kv">
                      <span className="kv-key">检材文件名</span>
                      <span className="kv-value" title={result.media?.filename}>
                        {(result.media?.filename || "").slice(0, 26)}
                      </span>
                    </div>
                    <div className="kv">
                      <span className="kv-key">文件体积</span>
                      <span className="kv-value">
                        {bytes(result.media?.size_bytes || 0)}
                      </span>
                    </div>
                    <div className="kv">
                      <span className="kv-key">
                        {isAudio ? "采样率 / 声道" : "分辨率 / 帧率"}
                      </span>
                      <span className="kv-value">
                        {isAudio
                          ? `${result.media?.audio_sample_rate || 16000} Hz${result.media?.audio_channels ? ` · ${result.media.audio_channels} 声道` : ""}${result.media?.duration_sec ? ` · ${result.media.duration_sec.toFixed(2)}s` : ""}`
                          : `${result.media?.width}×${result.media?.height}${result.media?.fps ? ` · ${result.media.fps}fps` : ""}`}
                      </span>
                    </div>
                    <div className="kv">
                      <span className="kv-key">SHA-256 完整性</span>
                      <span className="kv-value" title={result.media?.sha256}>
                        {(result.media?.sha256 || "").slice(0, 16)}…
                      </span>
                    </div>
                    <div className="kv">
                      <span className="kv-key">检验时间</span>
                      <span className="kv-value">
                        {result.generated_at.slice(0, 19).replace("T", " ")}
                      </span>
                    </div>
                    {Number(result.fusion.quality_profile?.quality_estimate) >
                      0 && (
                      <div className="kv">
                        <span className="kv-key">
                          压缩质量评估
                          <div className="tool-meta">
                            {result.fusion.quality_profile?.quality_source ===
                            "container"
                              ? "容器量化表精确提取"
                              : "像素域高频残差估计"}
                          </div>
                        </span>
                        <span
                          className="kv-value"
                          style={{
                            color:
                              Number(
                                result.fusion.quality_profile?.quality_estimate,
                              ) < 60
                                ? "var(--amber)"
                                : "var(--ink)",
                          }}
                        >
                          q
                          {Math.round(
                            Number(
                              result.fusion.quality_profile?.quality_estimate,
                            ),
                          )}
                        </span>
                      </div>
                    )}
                    {Object.keys(result.fusion.condition_factors || {}).some(
                      (k) => (result.fusion.condition_factors || {})[k] < 0.999,
                    ) && (
                      <div className="kv">
                        <span className="kv-key">
                          衰减降权因子
                          <div className="tool-meta">
                            图像质量偏离训练标定域，收缩权重
                          </div>
                        </span>
                        <span
                          className="kv-value"
                          style={{ color: "var(--amber)" }}
                        >
                          ×
                          {Math.min(
                            ...Object.values(
                              result.fusion.condition_factors || {},
                            ).filter((v) => v < 0.999),
                          ).toFixed(2)}
                        </span>
                      </div>
                    )}
                    {Number(result.fusion.sensitivity?.expected_tpr) > 0 && (
                      <div className="kv">
                        <span className="kv-key">
                          检出灵敏度期望
                          <div className="tool-meta">
                            {result.fusion.sensitivity?.band_label ||
                              "标准编码区间"}
                            {result.fusion.sensitivity?.encode_generations
                              ? ` · 世代 ${result.fusion.sensitivity.encode_generations}`
                              : ""}
                          </div>
                        </span>
                        <span
                          className="kv-value"
                          style={{
                            color:
                              Number(result.fusion.sensitivity?.expected_tpr) <
                              0.6
                                ? "var(--amber)"
                                : "var(--moss)",
                          }}
                        >
                          {Math.round(
                            Number(result.fusion.sensitivity?.expected_tpr) *
                              100,
                          )}
                          %
                        </span>
                      </div>
                    )}
                    {(result.fusion.gated_tools?.length || 0) > 0 && (
                      <div className="kv">
                        <span className="kv-key">
                          准入策略门禁
                          <div className="tool-meta">
                            仅作辅助线索，不直接决定结论
                          </div>
                        </span>
                        <span
                          className="kv-value"
                          style={{ color: "var(--amber)" }}
                        >
                          {result.fusion.gated_tools!.length} 项辅助
                        </span>
                      </div>
                    )}
                    <div className="kv">
                      <span className="kv-key">
                        结果使用建议
                        <div className="tool-meta">
                          自动分析不能替代人工复核
                        </div>
                      </span>
                      <span
                        className="kv-value"
                        style={{
                          color:
                            result.fusion.verdict === "inconclusive"
                              ? "var(--amber)"
                              : "var(--moss)",
                        }}
                      >
                        {review?.action ?? "结合原件和来源核实"}
                      </span>
                    </div>
                  </div>

                  {/* 证据缺口 */}
                  {result.fusion.missing_tools.length > 0 && (
                    <div className="sheet side-block">
                      <div className="section-head">
                        <span className="section-mark amber" />
                        <Icon
                          name="alert"
                          size={14}
                          style={{ color: "var(--amber)" }}
                        />
                        <h3 className="section-title">证据链缺口</h3>
                        <span className="section-aside">
                          {result.fusion.missing_tools.length} 项
                        </span>
                      </div>
                      <div className="section" style={{ paddingTop: 8 }}>
                        {result.fusion.missing_tools.map((item) => (
                          <div className="kv" key={item.tool}>
                            <span className="kv-key">
                              {toolLabel(item.tool)}
                              <div className="tool-meta">
                                {item.reason.slice(0, 46)}
                              </div>
                            </span>
                            <span
                              className="kv-value"
                              style={{ color: "var(--amber)" }}
                            >
                              {statusLabel(item.status)}
                            </span>
                          </div>
                        ))}
                      </div>
                    </div>
                  )}

                  {/* 实时检验过程事件流 */}
                  <div className="sheet side-block">
                    <div className="section-head">
                      <span className="section-mark" />
                      <Icon
                        name="terminal"
                        size={14}
                        style={{ color: "var(--teal)" }}
                      />
                      <h3 className="section-title">实时审计流水</h3>
                      {live && busy && (
                        <span
                          className="section-aside"
                          style={{ color: "var(--teal)" }}
                        >
                          ● LIVE 监听
                        </span>
                      )}
                    </div>
                    <AgentEventStream
                      events={events as any}
                      live={live && busy}
                    />
                  </div>

                  {/* 冲突裁决 */}
                  {result.conflicts.length > 0 && (
                    <div className="sheet side-block">
                      <div className="section-head">
                        <span className="section-mark amber" />
                        <Icon
                          name="alert"
                          size={14}
                          style={{ color: "var(--amber)" }}
                        />
                        <h3 className="section-title">不同检查的分歧</h3>
                        <span className="section-aside">
                          {result.conflicts.length}
                        </span>
                      </div>
                      <div style={{ paddingTop: 8 }}>
                        {result.conflicts.slice(0, 6).map((conflict) => (
                          <div
                            className={`conflict ${conflict.severity === "high" ? "high" : ""}`}
                            key={conflict.id}
                          >
                            <div className="conflict-title">
                              <span className="ico">
                                <Icon name="alert" size={13} />
                              </span>
                              {conflict.description}
                            </div>
                            {conflict.resolution && (
                              <div className="conflict-resolution">
                                {conflict.resolution}
                              </div>
                            )}
                          </div>
                        ))}
                      </div>
                    </div>
                  )}

                  {/* 雷达图：方法一致性 */}
                  <div className="sheet side-block">
                    <div className="section-head">
                      <span className="section-mark" />
                      <Icon
                        name="chart"
                        size={14}
                        style={{ color: "var(--teal)" }}
                      />
                      <h3 className="section-title">各项检查对照</h3>
                    </div>
                    <div className="section" style={{ paddingTop: 4 }}>
                      <ConfidenceRadar
                        contributions={result.fusion.weighted_contributions}
                      />
                    </div>
                  </div>

                  {/* 检验报告导出 */}
                  <div className="sheet side-block">
                    <div className="section-head">
                      <span className="section-mark" />
                      <Icon
                        name="download"
                        size={14}
                        style={{ color: "var(--teal)" }}
                      />
                      <h3 className="section-title">下载分析报告</h3>
                    </div>
                    <div className="section">
                      <div className="report-links">
                        <a
                          className="report-link"
                          href={reportUrl(result.job_id, "json")}
                          target="_blank"
                          rel="noreferrer"
                        >
                          <span className="ico">
                            <Icon name="code" size={16} />
                          </span>
                          JSON 原始数据
                        </a>
                        <a
                          className="report-link"
                          href={reportUrl(result.job_id, "html")}
                          target="_blank"
                          rel="noreferrer"
                        >
                          <span className="ico">
                            <Icon name="file" size={16} />
                          </span>
                          HTML 网页档案
                        </a>
                        <a
                          className="report-link"
                          href={reportUrl(result.job_id, "pdf")}
                          target="_blank"
                          rel="noreferrer"
                        >
                          <span className="ico">
                            <Icon name="download" size={16} />
                          </span>
                          PDF 分析报告
                        </a>
                      </div>
                      <div className="disclaimer">
                        本记录由自动化多模态取证引擎生成，完整保留了检验链条与审计日志；所有不确定性指标已显式标明，正式法律意见建议经人工复核。
                      </div>
                    </div>
                  </div>

                  {/* 融合依据 */}
                  <div className="sheet side-block">
                    <div className="section-head">
                      <span className="section-mark" />
                      <Icon
                        name="layers"
                        size={14}
                        style={{ color: "var(--teal)" }}
                      />
                      <h3 className="section-title">判断依据</h3>
                    </div>
                    <div className="section" style={{ paddingTop: 8 }}>
                      {result.fusion.confidence_reasons.map((reason) => (
                        <div className="kv" key={reason}>
                          <span className="kv-key">
                            {plainLanguage(reason)}
                          </span>
                        </div>
                      ))}
                    </div>
                  </div>
                </div>
              </div>
            </>
          )}
          <details id="models" className="wb-models">
            <summary>
              <span>
                <Icon name="cpu" size={19} />
                检测能力与运行环境
              </span>
              <span>
                {health ? `${modelCount} 项检查已接入` : "服务状态待确认"}{" "}
                <Icon name="layers" size={15} />
              </span>
            </summary>
            <div className="wb-models-body">
              <div className="wb-runtime">
                <span>
                  计算设备
                  <strong>
                    {health
                      ? health.gpu?.name ||
                        (health.gpu?.available ? "GPU" : "CPU")
                      : "未连接"}
                  </strong>
                </span>
                <span>
                  任务调度
                  <strong>
                    {health
                      ? health.queue?.use_queue
                        ? "分布式队列"
                        : "本地进程"
                      : "未连接"}
                  </strong>
                </span>
                <span>
                  检测模型
                  <strong>
                    {health ? `${nativeCount} / ${modelCount}` : "—"}
                  </strong>
                </span>
              </div>
              <ModelRegistry models={health?.models || {}} />
            </div>
          </details>
        </div>
      </main>

      <footer className="app-footer">
        <div className="container">
          <span>鉴微 Jianwei</span>
          <span>以证据为依据，为专业判断提供支持。</span>
          <Link href="/#principles">了解能力边界 ↗</Link>
        </div>
      </footer>
    </div>
  );
}
