'use client';

import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { AgentEventStream } from '@/components/AgentEventStream';
import { ApiKeyControl } from '@/components/ApiKeyControl';
import { ConfidenceGauge } from '@/components/ConfidenceGauge';
import { ConfidenceRadar } from '@/components/ConfidenceRadar';
import { EvidenceTimeline } from '@/components/EvidenceTimeline';
import { FrequencySpectrum } from '@/components/FrequencySpectrum';
import { Icon } from '@/components/Icon';
import { MaskOverlay } from '@/components/MaskOverlay';
import { ModelRegistry } from '@/components/ModelRegistry';
import { RPPGChart } from '@/components/RPPGChart';
import { UploadPanel } from '@/components/UploadPanel';
import { VideoPlayer } from '@/components/VideoPlayer';
import { artifactUrl, fetchAnalysis, getHealth, reportUrl, uploadFile } from '@/lib/api';
import {
  MODALITY_LABELS,
  RISK_LABELS,
  VERDICT_LABELS,
  statusLabel,
  suspicionText,
  toneColor,
  toolLabel,
  verdictTone,
} from '@/lib/toolLabels';
import { openEventStream } from '@/lib/websocket';
import type { AgentEvent, ForensicResult, HealthResponse } from '@/lib/types';

const IMAGE_TOOLS = ['trufor', 'mvssnet', 'psccnet', 'fft', 'wavelet', 'noise', 'effort'];

type WorkspaceTab = 'overview' | 'operators' | 'evidence';

function bytes(value: number): string {
  if (!value) return '—';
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
  const [tab, setTab] = useState<WorkspaceTab>('overview');
  const closeStreamRef = useRef<(() => void) | null>(null);
  const [needsKey, setNeedsKey] = useState(false);

  const loadHealth = useCallback(() => {
    getHealth()
      .then((data) => {
        setHealth(data);
        setNeedsKey(false);
      })
      .catch((err: any) => {
        setHealth(null);
        if (String(err?.message || '').startsWith('401')) setNeedsKey(true);
      });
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
          if (prev.some((e) => e.seq === event.seq && e.type === event.type)) return prev;
          return [...prev, event];
        });
        if (typeof event.progress === 'number') {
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
        return;
      }
      setProgress((current) => Math.max(current, outcome.progress));
      // AIGC 首次运行需要加载 CLIP ≈ 1–2 分钟，留足轮询窗口。
      if (attempt < 1500) {
        setTimeout(() => void pollResult(id, attempt + 1), 600);
        return;
      }
      setBusy(false);
      setError('分析超时：后台任务可能未启动，请刷新后重试一次');
    } catch (err: any) {
      const message = err?.message || '';
      if (message.startsWith('401')) {
        setNeedsKey(true);
        setBusy(false);
        setError('需要访问密钥');
        return;
      }
      if (attempt < 1500 && !message.includes('404')) {
        setTimeout(() => void pollResult(id, attempt + 1), 900);
        return;
      }
      setBusy(false);
      setError(message || '分析失败');
    }
  }, []);

  const handleAnalyze = useCallback(
    async (file: File, mode: 'forensics' | 'aigc' = 'forensics') => {
      setError(null);
      setBusy(true);
      setProgress(0.02);
      setResult(null);
      setEvents([]);
      setTab('overview');

      setObjectUrl((previous) => {
        if (previous) URL.revokeObjectURL(previous);
        return URL.createObjectURL(file);
      });

      try {
        const upload = await uploadFile(file, mode);
        connectStream(upload.job_id);
        await pollResult(upload.job_id);
      } catch (err: any) {
        setBusy(false);
        const message = err?.message || '上传失败';
        if (message.startsWith('401')) {
          setNeedsKey(true);
          setError('需要访问密钥');
          return;
        }
        setError(message);
      }
    },
    [connectStream, pollResult],
  );

  const toolByName = useMemo(() => {
    const map: Record<string, any> = {};
    (result?.tool_results || []).forEach((tool) => {
      map[tool.tool] = tool;
    });
    return map;
  }, [result]);

  const rppgTool = toolByName.rppg || toolByName.pyvhr || toolByName.rppg_toolbox;
  const audioTool = toolByName.aasist;
  const spectrumTool = toolByName.spectrogram;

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

  const isVideo = result?.media?.modality === 'video' || result?.media?.modality === 'av';
  const isImage = result?.media?.modality === 'image';

  const nativeCount = useMemo(() => {
    const models = health?.models || {};
    return Object.values(models).filter((m: any) => m?.backend === 'native').length;
  }, [health]);

  const modelCount = Object.keys(health?.models || {}).length;

  const verdict = result?.fusion.verdict ?? 'inconclusive';
  const tone = verdictTone(verdict);
  const color = toneColor(tone);
  const risk = result?.fusion.risk_level ?? 'inconclusive';
  const authenticity = result?.fusion.authenticity_score ?? 0;
  const coverage = result?.fusion.coverage ?? 0;
  const confidencePct = Math.round((result?.fusion.authenticity_score_confidence ?? 0) * 100);
  const failedTools = (result?.tool_results || []).filter((t) => t.status !== 'ok').length;

  return (
    <div className="app-shell">
      <header className="app-header">
        <div className="container app-header-inner">
          <div className="brand">
            <span className="brand-mark">
              <Icon name="shield" size={15} strokeWidth={1.8} />
            </span>
            <div className="brand-text">
              <span className="brand-title">数字取证鉴定台</span>
              <span className="brand-sub">forensic inspection console</span>
            </div>
          </div>
          <div className="header-meta">
            <span className={`chip ${nativeCount > 0 ? 'ok' : 'warn'}`}>
              <span className="dot" /> {nativeCount}/{modelCount} 原生模型
            </span>
            <span className={`chip ${health?.gpu?.available ? 'ok' : ''}`}>
              <span className="dot" />
              {health?.gpu?.available ? `GPU ×${health.gpu.device_count}` : 'CPU'}
            </span>
            <span className={`chip ${health?.queue?.use_queue ? 'ok' : 'warn'}`}>
              <span className="dot" /> {health?.queue?.use_queue ? '队列' : '进程内'}
            </span>
            <span className={`chip ${health ? 'ok' : 'err'}`}>
              <span className="dot" /> {health ? '在线' : '离线'}
            </span>
            {busy && (
              <span className="chip busy">
                <span className="dot" /> {Math.round(progress * 100)}%
              </span>
            )}
            <ApiKeyControl onApplied={loadHealth} />
          </div>
        </div>
      </header>

      <main className="main">
        <div className="container">
          {needsKey && (
            <div className="error-banner" style={{ marginBottom: 14 }}>
              <span className="ico">
                <Icon name="shield" size={15} />
              </span>
              该鉴定台已启用访问密钥，点击右上角填写密钥后再提交检材。
            </div>
          )}

          {/* ------------------------------ 指标带 */}
          <div className="console-bar">
            {result ? (
              <>
                <div className="kpi">
                  <span className="kpi-label">判定</span>
                  <span className={`kpi-value sm ${tone === 'clean' ? 'moss' : tone === 'signal' ? 'signal' : tone === 'mid' ? 'amber' : 'teal'}`}>
                    {VERDICT_LABELS[verdict] || verdict}
                  </span>
                  <span className="kpi-sub">风险等级 · {RISK_LABELS[risk] || risk}</span>
                </div>
                <div className="kpi">
                  <span className="kpi-label">真实性</span>
                  <span className="kpi-value">{authenticity.toFixed(3)}</span>
                  <span className="kpi-sub">1.000 = 完全真实</span>
                </div>
                <div className="kpi">
                  <span className="kpi-label">把握度</span>
                  <span className="kpi-value">{confidencePct}%</span>
                  <span className="kpi-sub">
                    一致度 {result.fusion.agreement === null ? '—' : pct(result.fusion.agreement)}
                    {result.fusion.low_independence ? ' · 低独立' : ''}
                  </span>
                </div>
                <div className="kpi">
                  <span className="kpi-label">证据覆盖</span>
                  <span className={`kpi-value ${coverage < 0.5 ? 'amber' : 'teal'}`}>{pct(coverage)}</span>
                  <span className="kpi-sub">
                    {result.fusion.n_usable}/{result.fusion.n_planned} 计划算子
                    {result.fusion.min_usable_required
                      ? ` · 决断≥${result.fusion.min_usable_required}`
                      : ''}
                  </span>
                </div>
                <div className="kpi">
                  <span className="kpi-label">耗时</span>
                  <span className="kpi-value">{(result.duration_ms / 1000).toFixed(1)}s</span>
                  <span className="kpi-sub">{result.evidence.length} 条证据记录</span>
                </div>
              </>
            ) : (
              <>
                <div className="kpi">
                  <span className="kpi-label">原生模型</span>
                  <span className="kpi-value">{nativeCount}</span>
                  <span className="kpi-sub">共 {modelCount} 个算子已登记</span>
                </div>
                <div className="kpi">
                  <span className="kpi-label">计算设备</span>
                  <span className="kpi-value sm">{health?.gpu?.available ? `GPU ×${health.gpu.device_count}` : 'CPU'}</span>
                  <span className="kpi-sub">{health?.gpu?.name || '按需加载'}</span>
                </div>
                <div className="kpi">
                  <span className="kpi-label">任务队列</span>
                  <span className="kpi-value sm">{health?.queue?.use_queue ? 'Celery' : '进程内'}</span>
                  <span className="kpi-sub">{health?.queue?.use_queue ? 'Redis broker' : '单机线程池'}</span>
                </div>
                <div className="kpi">
                  <span className="kpi-label">运行时长</span>
                  <span className="kpi-value sm">{health ? `${Math.round(health.uptime_sec)}s` : '—'}</span>
                  <span className="kpi-sub">版本 {health?.version || '0.1.0'}</span>
                </div>
                <div className="kpi">
                  <span className="kpi-label">访问控制</span>
                  <span className="kpi-value sm">{health?.auth?.api_key_required ? '已启用' : '本机模式'}</span>
                  <span className="kpi-sub">未配置密钥时仅允许本机写入</span>
                </div>
              </>
            )}
          </div>

          {result && (() => {
            const qe = Number(result.fusion.quality_profile?.quality_estimate);
            const gens = Number(result.fusion.sensitivity?.encode_generations || result.fusion.quality_profile?.encode_generations || 0);
            const tpr = Number(result.fusion.sensitivity?.expected_tpr);
            const reencode =
              Boolean(result.fusion.sensitivity?.out_of_support) ||
              gens >= 2 ||
              (qe > 0 && qe < 80);
            const tprTxt = tpr > 0 ? `${Math.round(tpr * 100)}%` : '约 11%';
            const byCat = (result.fusion.sensitivity?.by_category || {}) as Record<
              string,
              { clean?: number; reencoded?: number }
            >;
            const catRows = [
              { key: 'splice', label: '拼接' },
              { key: 'copy_move', label: '复制粘贴' },
            ].filter((r) => byCat[r.key]);
            return (
              <>
                {reencode ? (
                  <div
                    className="sheet"
                    style={{
                      marginBottom: 14,
                      borderColor: 'var(--amber)',
                      color: 'var(--amber)',
                      fontSize: 13,
                      padding: '10px 14px',
                    }}
                  >
                    输入已重新编码
                    {gens >= 2 ? `（估计世代≥${gens}）` : qe > 0 ? `（估计 q${Math.round(qe)}）` : ''}
                    ：按最差类别检出率约 {tprTxt}；若为复制粘贴，重编码后约 11%，阴性不构成排除。genuine
                    徽标已禁用。
                  </div>
                ) : null}
                {catRows.length > 0 ? (
                  <div className="sheet" style={{ marginBottom: 14, padding: '12px 14px', fontSize: 13 }}>
                    <div style={{ fontWeight: 600, marginBottom: 8 }}>按类检出率</div>
                    <div style={{ color: 'var(--muted)', marginBottom: 8, fontSize: 12 }}>
                      CASIA2 标定；运行期类别未知时取最差（复制粘贴）
                    </div>
                    <table style={{ width: '100%', borderCollapse: 'collapse' }}>
                      <thead>
                        <tr style={{ textAlign: 'left', color: 'var(--muted)' }}>
                          <th style={{ padding: '4px 0' }}>类别</th>
                          <th style={{ padding: '4px 0' }}>原件</th>
                          <th style={{ padding: '4px 0' }}>重编码</th>
                        </tr>
                      </thead>
                      <tbody>
                        {catRows.map((row) => {
                          const entry = byCat[row.key] || {};
                          const clean =
                            typeof entry.clean === 'number' ? `${Math.round(entry.clean * 100)}%` : '—';
                          const reenc =
                            typeof entry.reencoded === 'number'
                              ? `${Math.round(entry.reencoded * 100)}%`
                              : '—';
                          return (
                            <tr key={row.key}>
                              <td style={{ padding: '4px 0' }}>{row.label}</td>
                              <td style={{ padding: '4px 0' }}>{clean}</td>
                              <td style={{ padding: '4px 0', color: row.key === 'copy_move' ? 'var(--amber)' : undefined }}>
                                {reenc}
                              </td>
                            </tr>
                          );
                        })}
                      </tbody>
                    </table>
                  </div>
                ) : null}
                {(() => {
                  const n = result.narrative || {};
                  const conclusion = n.conclusion || [];
                  const groups: Array<{ title: string; lines: string[] }> = [
                    { title: '可疑区域解读', lines: n.localization_note || [] },
                    { title: '一致性分析', lines: n.consistency || [] },
                    { title: '局限与不确定性', lines: n.limitations || [] },
                    { title: '建议的人工复核', lines: n.review_points || [] },
                  ].filter((g) => g.lines.length > 0);
                  if (conclusion.length === 0 && groups.length === 0) return null;
                  return (
                    <div className="sheet" style={{ marginBottom: 14, padding: '12px 14px', fontSize: 13 }}>
                      <div style={{ fontWeight: 600, marginBottom: 8 }}>分析意见</div>
                      <ul style={{ margin: 0, paddingLeft: 18, lineHeight: 1.8 }}>
                        {conclusion.map((line, index) => (
                          <li key={`c-${index}`}>{line}</li>
                        ))}
                      </ul>
                      {groups.map((group) => (
                        <div key={group.title} style={{ marginTop: 10 }}>
                          <div style={{ color: 'var(--teal)', fontWeight: 600, marginBottom: 4 }}>
                            {group.title}
                          </div>
                          <ul style={{ margin: 0, paddingLeft: 18, lineHeight: 1.8, color: 'var(--ink-2)' }}>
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

          {result && (result.fusion.low_independence || (result.fusion.n_usable || 0) < (result.fusion.min_usable_required || 0) || (result.fusion.unvalidated_modalities && result.fusion.unvalidated_modalities.length > 0)) && (
            <div
              className="sheet"
              style={{
                marginBottom: 14,
                borderColor: 'var(--amber)',
                color: 'var(--amber)',
                fontSize: 13,
                padding: '10px 14px',
              }}
            >
              {(result.fusion.n_usable || 0) < (result.fusion.min_usable_required || 2)
                ? `可用算子仅 ${result.fusion.n_usable} 项，低于决断门槛 ${result.fusion.min_usable_required}——单算子结论不会被采纳。`
                : result.fusion.unvalidated_modalities && result.fusion.unvalidated_modalities.length > 0
                ? `含未验证模态（${result.fusion.unvalidated_modalities.join('、')}）——该通道尚未在真实库上验收，决断门槛已提高。`
                : null}
            </div>
          )}

          <div className="grid" style={{ marginBottom: 14 }}>
            <UploadPanel onAnalyze={handleAnalyze} busy={busy} error={error} />
          </div>

          {busy && (
            <div className="sheet" style={{ marginBottom: 14 }}>
              <div className="progress-track">
                <div className="progress-fill" style={{ width: `${progress * 100}%` }} />
              </div>
            </div>
          )}

          {result && (
            <>
              {/* ---------------------------- 判定 */}
              <div className={`verdict is-${tone}`} style={{ marginBottom: 14 }}>
                <div className="verdict-head">
                  <span className={`stamp ${tone === 'clean' ? 'clean' : tone === 'mid' ? 'mid' : tone === 'neutral' ? 'neutral' : ''}`}>
                    <Icon name={tone === 'clean' ? 'check' : tone === 'neutral' ? 'activity' : 'alert'} size={14} strokeWidth={2} />
                    {VERDICT_LABELS[verdict] || verdict}
                  </span>
                  <div className="verdict-file">
                    {result.media?.filename}
                    <span className="sep">|</span>
                    <code>{result.job_id}</code>
                    <span className="sep">|</span>
                    {result.media?.width}×{result.media?.height}
                    {result.media?.duration_sec ? ` · ${result.media.duration_sec.toFixed(2)}s` : ''}
                    <span className="sep">|</span>
                    {result.duration_ms} ms
                  </div>
                </div>

                <div className="verdict-body">
                  <div style={{ display: 'flex', gap: 24, alignItems: 'center', flexWrap: 'wrap' }}>
                    <ConfidenceGauge value={authenticity} color={color} label="真实性" />
                    <div style={{ flex: 1, minWidth: 280 }}>
                      <div className="readout-row" style={{ borderTop: 'none' }}>
                        <div className="readout">
                          <div className="readout-label">真实性</div>
                          <div
                            className={`readout-value ${tone === 'clean' ? 'moss' : tone === 'signal' ? 'signal' : tone === 'mid' ? 'amber' : 'neutral'}`}
                          >
                            {Math.round(authenticity * 100)}%
                          </div>
                          <div className="readout-sub">伪造嫌疑约 {Math.round((1 - authenticity) * 100)}%</div>
                        </div>
                        <div className="readout">
                          <div className="readout-label">把握度</div>
                          <div className="readout-value sm teal">{confidencePct}%</div>
                          <div className="readout-sub">
                            一致度 {result.fusion.agreement === null ? '不适用' : pct(result.fusion.agreement)}
                          </div>
                        </div>
                        <div className="readout">
                          <div className="readout-label">算子</div>
                          <div className="readout-value sm">
                            {result.fusion.n_usable}/{result.fusion.n_planned}
                          </div>
                          <div className="readout-sub">
                            {failedTools ? `${failedTools} 项未产出` : '全部产出'}
                          </div>
                        </div>
                        <div className="readout">
                          <div className="readout-label">分歧</div>
                          <div className="readout-value sm">{result.conflicts.length}</div>
                          <div className="readout-sub">待人工复核项</div>
                        </div>
                      </div>

                      <div className="coverage" style={{ marginTop: 12 }}>
                        <div className="coverage-track">
                          <div
                            className={`coverage-fill ${coverage < 0.5 ? 'low' : ''}`}
                            style={{ width: `${Math.max(2, coverage * 100)}%` }}
                          />
                        </div>
                        <div className="coverage-note">
                          <span>证据覆盖度 {pct(coverage)}</span>
                          <span>阈值 50% 以上才给出风险等级</span>
                        </div>
                      </div>

                      <div style={{ marginTop: 10, fontSize: 12.5, lineHeight: 1.55, color: 'var(--ink-2)' }}>
                        {result.fusion.inconclusive_reason
                          ? `未给出结论的原因：${result.fusion.inconclusive_reason}`
                          : result.fusion.confidence_reasons?.[0] || ''}
                      </div>
                    </div>
                  </div>

                  {Object.keys(result.fusion.per_modality).length > 0 && (
                    <div className="readout-row" style={{ marginTop: 14 }}>
                      {Object.entries(result.fusion.per_modality).map(([bucket, score]) => (
                        <div className="readout" key={bucket}>
                          <div className="readout-label">{MODALITY_LABELS[bucket] || bucket}</div>
                          <div className="readout-value sm">{Math.round(score * 100)}%</div>
                          <div className="readout-sub">
                            <div className="score-bar">
                              <span
                                style={{
                                  width: `${Math.min(100, score * 100)}%`,
                                  background: score > 0.5 ? 'var(--signal)' : 'var(--moss)',
                                }}
                              />
                            </div>
                          </div>
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              </div>

              {/* ---------------------------- 主体 */}
              <div className="grid grid-sidebar">
                <div className="grid">
                  <div className="sheet">
                    <div className="segmented">
                      <button className={tab === 'overview' ? 'active' : ''} onClick={() => setTab('overview')} type="button">
                        可视化
                      </button>
                      <button className={tab === 'operators' ? 'active' : ''} onClick={() => setTab('operators')} type="button">
                        算子矩阵
                        <span className="badge-count">{result.tool_results.length}</span>
                      </button>
                      <button className={tab === 'evidence' ? 'active' : ''} onClick={() => setTab('evidence')} type="button">
                        证据链
                        <span className="badge-count">{result.evidence.length}</span>
                      </button>
                    </div>

                    {tab === 'overview' && (
                      <div className="section">
                        {isVideo && objectUrl && (
                          <div style={{ marginBottom: 16 }}>
                            <div className="media-caption">
                              <span>原始视频</span>
                              {heatmapTool && (
                                <a href={artifactUrl(heatmapTool.heatmap_uri)} target="_blank" rel="noreferrer">
                                  热力图
                                </a>
                              )}
                            </div>
                            <VideoPlayer
                              src={objectUrl}
                              poster={heatmapTool?.heatmap_uri ? artifactUrl(heatmapTool.heatmap_uri) : undefined}
                            />
                          </div>
                        )}

                        {isImage && (
                          <div className="media-split">
                            <div>
                              <div className="media-caption">
                                <span>
                                  原始图像
                                  {maskTool ? ` · ${toolLabel(maskTool.tool)} 定位` : ''}
                                </span>
                                {maskTool?.mask_uri && (
                                  <a href={artifactUrl(maskTool.mask_uri)} target="_blank" rel="noreferrer">
                                    掩码
                                  </a>
                                )}
                              </div>
                              <MaskOverlay
                                src={objectUrl || ''}
                                objectUrl={objectUrl}
                                maskSrc={maskTool?.mask_uri ? artifactUrl(maskTool.mask_uri) : null}
                              />
                            </div>
                            {(overlayTool?.overlay_uri || heatmapTool?.heatmap_uri) && (
                              <div>
                                <div className="media-caption">
                                  <span>
                                    {overlayTool
                                      ? `可疑区域叠加 · ${toolLabel(overlayTool.tool)}`
                                      : `可疑区域热力图 · ${toolLabel(heatmapTool!.tool)}`}
                                  </span>
                                  {overlayTool?.heatmap_uri && (
                                    <a
                                      href={artifactUrl(overlayTool.heatmap_uri)}
                                      target="_blank"
                                      rel="noreferrer"
                                    >
                                      纯热力图
                                    </a>
                                  )}
                                  {!overlayTool && heatmapTool?.heatmap_uri && (
                                    <span>嫌疑 {suspicionText(heatmapTool.localization_score ?? 0)}</span>
                                  )}
                                </div>
                                <div className="media-box">
                                  <img
                                    src={artifactUrl(
                                      (overlayTool?.overlay_uri || heatmapTool?.heatmap_uri) as string,
                                    )}
                                    alt="可疑区域"
                                  />
                                </div>
                              </div>
                            )}
                          </div>
                        )}

                        {!isVideo && !isImage && (
                          <div className="empty">
                            <span className="ico">
                              <Icon name="audio" size={20} />
                            </span>
                            音频检材，无可视画面
                          </div>
                        )}
                      </div>
                    )}

                    {tab === 'operators' && (
                      <div style={{ overflowX: 'auto' }}>
                        <table className="tool-table">
                          <thead>
                            <tr>
                              <th>检测方法</th>
                              <th>状态</th>
                              <th>嫌疑</th>
                              <th>可信度</th>
                              <th>融合权重</th>
                              <th>耗时</th>
                              <th>产物</th>
                            </tr>
                          </thead>
                          <tbody>
                            {result.tool_results.map((tool) => {
                              const contribution = result.fusion.weighted_contributions.find(
                                (c) => c.tool === tool.tool,
                              );
                              return (
                                <tr key={tool.tool}>
                                  <td>
                                    <div className="tool-name">{toolLabel(tool.tool)}</div>
                                    <div className="tool-meta">
                                      {tool.tool}
                                      {tool.backend ? ` · ${tool.backend}` : ''}
                                    </div>
                                  </td>
                                  <td>
                                    <span className={`status-pill status-${tool.status}`}>{statusLabel(tool.status)}</span>
                                  </td>
                                  <td>
                                    <div className="tool-num">{suspicionText(tool.fake_score)}</div>
                                    <div className="score-bar" style={{ marginTop: 4 }}>
                                      <span
                                        style={{
                                          width: `${tool.fake_score * 100}%`,
                                          background: tool.fake_score > 0.5 ? 'var(--signal)' : 'var(--moss)',
                                        }}
                                      />
                                    </div>
                                  </td>
                                  <td>
                                    <div className="tool-num">{Math.round(tool.reliability_score * 100)}%</div>
                                    <div className="score-bar" style={{ marginTop: 4 }}>
                                      <span style={{ width: `${tool.reliability_score * 100}%`, background: 'var(--teal)' }} />
                                    </div>
                                  </td>
                                  <td className="tool-num">
                                    {contribution?.feature_only ? (
                                      <span className="status-pill" title="辅助参考结果，不参与加权">
                                        辅助参考
                                      </span>
                                    ) : contribution ? (
                                      contribution.weight.toFixed(2)
                                    ) : (
                                      '—'
                                    )}
                                    {contribution?.trust !== undefined && contribution.trust < 1 && !contribution.feature_only && (
                                      <div className="tool-meta">trust {contribution.trust}</div>
                                    )}
                                  </td>
                                  <td className="tool-num">{(tool.latency_ms / 1000).toFixed(1)}s</td>
                                  <td>
                                    {tool.artifacts.length > 0 ? (
                                      <a href={artifactUrl(tool.artifacts[0])} target="_blank" rel="noreferrer">
                                        {tool.artifacts.length} 件
                                      </a>
                                    ) : (
                                      <span className="tool-meta">—</span>
                                    )}
                                    {tool.warnings.length > 0 && (
                                      <div style={{ color: 'var(--amber)', fontSize: 10, marginTop: 3, maxWidth: 260 }}>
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

                    {tab === 'evidence' && (
                      <div className="evidence-list">
                        {result.evidence.map((item) => (
                          <div className={`evidence-item lvl-${item.level}`} key={item.id}>
                            <span className="evidence-step">{String(item.step).padStart(2, '0')}</span>
                            <div style={{ flex: 1, minWidth: 0 }}>
                              <div className="evidence-title">
                                {item.title}
                                <span className={`tag tag-${item.supports}`}>{item.supports}</span>
                              </div>
                              <div className="evidence-desc">{item.description}</div>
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
                                      产物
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

                  {result.timeline.length > 0 && (
                    <div className="sheet">
                      <div className="section-head">
                        <span className="section-mark signal" />
                        <h3 className="section-title">帧级风险</h3>
                        <span className="section-aside">{result.timeline.length} frames</span>
                      </div>
                      <div className="section">
                        <EvidenceTimeline timeline={result.timeline} />
                      </div>
                    </div>
                  )}

                  {rppgTool && (
                    <div className="sheet">
                      <div className="section-head">
                        <span className="section-mark moss" />
                        <h3 className="section-title">生理信号</h3>
                        <span className="section-aside">{rppgTool.tool}</span>
                      </div>
                      <div className="section">
                        <div className="readout-row" style={{ borderTop: 'none', marginBottom: 12 }}>
                          <div className="readout">
                            <div className="readout-label">心率</div>
                            <div className="readout-value sm moss">
                              {rppgTool.metrics?.bpm ? `${rppgTool.metrics.bpm}` : '—'}
                            </div>
                            <div className="readout-sub">BPM</div>
                          </div>
                          <div className="readout">
                            <div className="readout-label">信噪比</div>
                            <div className="readout-value sm">
                              {rppgTool.metrics?.snr_db !== undefined ? `${rppgTool.metrics.snr_db}` : '—'}
                            </div>
                            <div className="readout-sub">dB</div>
                          </div>
                          <div className="readout">
                            <div className="readout-label">信号质量</div>
                            <div className="readout-value sm">
                              {rppgTool.metrics?.quality_score !== undefined
                                ? rppgTool.metrics.quality_score.toFixed(3)
                                : '—'}
                            </div>
                            <div className="readout-sub">0–1</div>
                          </div>
                          <div className="readout">
                            <div className="readout-label">采样率</div>
                            <div className="readout-value sm">
                              {rppgTool.metrics?.sampled_fps ? rppgTool.metrics.sampled_fps.toFixed(2) : '—'}
                            </div>
                            <div className="readout-sub">fps（抽帧后）</div>
                          </div>
                        </div>
                        <RPPGChart metrics={rppgTool.metrics || {}} />
                      </div>
                    </div>
                  )}

                  {audioTool && (
                    <div className="sheet">
                      <div className="section-head">
                        <span className="section-mark amber" />
                        <h3 className="section-title">音频伪造</h3>
                        <span className="section-aside">{audioTool.tool}</span>
                      </div>
                      <div className="section">
                        <div className="readout-row" style={{ borderTop: 'none', marginBottom: 12 }}>
                          <div className="readout">
                            <div className="readout-label">伪造得分</div>
                            <div className="readout-value sm amber">{audioTool.fake_score.toFixed(3)}</div>
                            <div className="readout-sub">0–1</div>
                          </div>
                          <div className="readout">
                            <div className="readout-label">可信度</div>
                            <div className="readout-value sm teal">{audioTool.reliability_score.toFixed(2)}</div>
                            <div className="readout-sub">0–1</div>
                          </div>
                        </div>
                        <FrequencySpectrum metrics={spectrumTool?.metrics || audioTool.metrics || {}} />
                      </div>
                    </div>
                  )}
                </div>

                {/* -------------------------- 侧栏 */}
                <div className="grid" style={{ alignContent: 'start' }}>
                  <div className="sheet side-block">
                    <div className="section-head">
                      <span className="section-mark" />
                      <h3 className="section-title">检材信息</h3>
                      <span className="section-aside">{result.media?.modality}</span>
                    </div>
                    <div className="kv">
                      <span className="kv-key">文件名</span>
                      <span className="kv-value" title={result.media?.filename}>
                        {(result.media?.filename || '').slice(0, 26)}
                      </span>
                    </div>
                    <div className="kv">
                      <span className="kv-key">大小</span>
                      <span className="kv-value">{bytes(result.media?.size_bytes || 0)}</span>
                    </div>
                    <div className="kv">
                      <span className="kv-key">尺寸 / 帧率</span>
                      <span className="kv-value">
                        {result.media?.width}×{result.media?.height}
                        {result.media?.fps ? ` · ${result.media.fps}fps` : ''}
                      </span>
                    </div>
                    <div className="kv">
                      <span className="kv-key">SHA-256</span>
                      <span className="kv-value" title={result.media?.sha256}>
                        {(result.media?.sha256 || '').slice(0, 16)}…
                      </span>
                    </div>
                    <div className="kv">
                      <span className="kv-key">完成时间</span>
                      <span className="kv-value">{result.generated_at.slice(0, 19).replace('T', ' ')}</span>
                    </div>
                    {Number(result.fusion.quality_profile?.quality_estimate) > 0 && (
                      <div className="kv">
                        <span className="kv-key">
                          输入压缩质量
                          <div className="tool-meta">
                            {result.fusion.quality_profile?.quality_source === 'container'
                              ? '来自容器量化表'
                              : '由像素 JPEG 痕迹恢复'}
                          </div>
                        </span>
                        <span
                          className="kv-value"
                          style={{
                            color:
                              Number(result.fusion.quality_profile?.quality_estimate) < 60
                                ? 'var(--amber)'
                                : 'var(--ink)',
                          }}
                        >
                          q{Math.round(Number(result.fusion.quality_profile?.quality_estimate))}
                        </span>
                      </div>
                    )}
                    {Object.keys(result.fusion.condition_factors || {}).some(
                      (k) => (result.fusion.condition_factors || {})[k] < 0.999,
                    ) && (
                      <div className="kv">
                        <span className="kv-key">
                          降权因子
                          <div className="tool-meta">输入质量偏离标定区间，定位类算子已收缩</div>
                        </span>
                        <span className="kv-value" style={{ color: 'var(--amber)' }}>
                          ×
                          {Math.min(
                            ...Object.values(result.fusion.condition_factors || {}).filter(
                              (v) => v < 0.999,
                            ),
                          ).toFixed(2)}
                        </span>
                      </div>
                    )}
                  {Number(result.fusion.sensitivity?.expected_tpr) > 0 && (
                      <div className="kv">
                        <span className="kv-key">
                          检出灵敏度
                          <div className="tool-meta">
                            {result.fusion.sensitivity?.band_label || '编码档'}
                            {result.fusion.sensitivity?.encode_generations
                              ? ` · 世代 ${result.fusion.sensitivity.encode_generations}`
                              : ''}
                            {result.fusion.sensitivity?.source
                              ? ` · ${result.fusion.sensitivity.source}`
                              : ''}
                          </div>
                        </span>
                        <span
                          className="kv-value"
                          style={{
                            color:
                              Number(result.fusion.sensitivity?.expected_tpr) < 0.6
                                ? 'var(--amber)'
                                : 'var(--moss)',
                          }}
                        >
                          {Math.round(Number(result.fusion.sensitivity?.expected_tpr) * 100)}%
                        </span>
                      </div>
                    )}
                    {(result.fusion.gated_tools?.length || 0) > 0 && (
                      <div className="kv">
                        <span className="kv-key">
                          算子准入
                          <div className="tool-meta">辅助参考结果，不参与加权</div>
                        </span>
                        <span className="kv-value" style={{ color: 'var(--amber)' }}>
                          {result.fusion.gated_tools!.length} 辅助参考
                        </span>
                      </div>
                    )}
                    <div className="kv">
                      <span className="kv-key">
                        验收状态
                        <div className="tool-meta">对照 eval/acceptance.yaml Done 表</div>
                      </span>
                      <span
                        className="kv-value"
                        style={{
                          color:
                            result.fusion.verdict === 'inconclusive'
                              ? 'var(--amber)'
                              : 'var(--moss)',
                        }}
                      >
                        {result.fusion.verdict === 'inconclusive' ? '需人工复核' : '可出决断'}
                      </span>
                    </div>
                  </div>

                  {result.fusion.missing_tools.length > 0 && (
                    <div className="sheet side-block">
                      <div className="section-head">
                        <span className="section-mark amber" />
                        <h3 className="section-title">证据缺口</h3>
                        <span className="section-aside">{result.fusion.missing_tools.length}</span>
                      </div>
                      <div className="section" style={{ paddingTop: 8 }}>
                        {result.fusion.missing_tools.map((item) => (
                          <div className="kv" key={item.tool}>
                            <span className="kv-key">
                              {toolLabel(item.tool)}
                              <div className="tool-meta">{item.reason.slice(0, 46)}</div>
                            </span>
                            <span className="kv-value" style={{ color: 'var(--amber)' }}>
                              {statusLabel(item.status)}
                            </span>
                          </div>
                        ))}
                      </div>
                    </div>
                  )}

                  <div className="sheet side-block">
                    <div className="section-head">
                      <span className="section-mark" />
                      <h3 className="section-title">检验过程</h3>
                      {live && busy && (
                        <span className="section-aside" style={{ color: 'var(--teal)' }}>
                          ● LIVE
                        </span>
                      )}
                    </div>
                    <AgentEventStream events={events as any} live={live && busy} />
                  </div>

                  {result.conflicts.length > 0 && (
                    <div className="sheet side-block">
                      <div className="section-head">
                        <span className="section-mark amber" />
                        <h3 className="section-title">结论冲突</h3>
                        <span className="section-aside">{result.conflicts.length}</span>
                      </div>
                      <div style={{ paddingTop: 8 }}>
                        {result.conflicts.slice(0, 6).map((conflict) => (
                          <div className={`conflict ${conflict.severity === 'high' ? 'high' : ''}`} key={conflict.id}>
                            <div className="conflict-title">
                              <span className="ico">
                                <Icon name="alert" size={13} />
                              </span>
                              {conflict.description}
                            </div>
                            {conflict.resolution && <div className="conflict-resolution">{conflict.resolution}</div>}
                          </div>
                        ))}
                        {result.conflicts.length > 6 && (
                          <div className="kv">
                            <span className="kv-key">其余 {result.conflicts.length - 6} 项冲突已在证据链中列出</span>
                          </div>
                        )}
                      </div>
                    </div>
                  )}

                  <div className="sheet side-block">
                    <div className="section-head">
                      <span className="section-mark" />
                      <h3 className="section-title">方法一致性</h3>
                    </div>
                    <div className="section" style={{ paddingTop: 4 }}>
                      <ConfidenceRadar contributions={result.fusion.weighted_contributions} />
                    </div>
                  </div>

                  <div className="sheet side-block">
                    <div className="section-head">
                      <span className="section-mark" />
                      <h3 className="section-title">检验报告</h3>
                    </div>
                    <div className="section">
                      <div className="report-links">
                        <a className="report-link" href={reportUrl(result.job_id, 'json')} target="_blank" rel="noreferrer">
                          <span className="ico">
                            <Icon name="code" size={16} />
                          </span>
                          JSON
                        </a>
                        <a className="report-link" href={reportUrl(result.job_id, 'html')} target="_blank" rel="noreferrer">
                          <span className="ico">
                            <Icon name="file" size={16} />
                          </span>
                          HTML
                        </a>
                        <a className="report-link" href={reportUrl(result.job_id, 'pdf')} target="_blank" rel="noreferrer">
                          <span className="ico">
                            <Icon name="download" size={16} />
                          </span>
                          PDF
                        </a>
                      </div>
                      <div className="disclaimer">
                        本记录为自动化检验初筛结果；不确定性已通过覆盖度与把握度显式标注，正式结论须经人工复核。
                      </div>
                    </div>
                  </div>

                  <div className="sheet side-block">
                    <div className="section-head">
                      <span className="section-mark" />
                      <h3 className="section-title">融合依据</h3>
                    </div>
                    <div className="section" style={{ paddingTop: 8 }}>
                      {result.fusion.confidence_reasons.map((reason) => (
                        <div className="kv" key={reason}>
                          <span className="kv-key">{reason}</span>
                        </div>
                      ))}
                    </div>
                  </div>

                  <div className="sheet side-block">
                    <div className="section-head">
                      <span className="section-mark" />
                      <h3 className="section-title">可用检测方法</h3>
                      <span className="section-aside">{modelCount} loaded</span>
                    </div>
                    <div className="section" style={{ paddingTop: 6 }}>
                      <ModelRegistry models={health?.models || {}} />
                    </div>
                  </div>
                </div>
              </div>
            </>
          )}
        </div>
      </main>

      <footer className="app-footer">
        <div className="container">
          TruFor
          <span className="sep">·</span>
          MVSS-Net
          <span className="sep">·</span>
          PSCC-Net
          <span className="sep">·</span>
          DeepfakeBench
          <span className="sep">·</span>
          Effort / NPR
          <span className="sep">·</span>
          rPPG-Toolbox
          <span className="sep">·</span>
          AASIST
          <span className="sep">·</span>
          证据融合 v2
        </div>
      </footer>
    </div>
  );
}