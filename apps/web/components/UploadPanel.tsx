'use client';

import { useCallback, useEffect, useRef, useState } from 'react';
import type { AnalysisMode } from '@/lib/types';
import { Icon } from './Icon';

type Tab = 'image' | 'video' | 'audio';

interface Props {
  onAnalyze: (file: File, mode: AnalysisMode) => Promise<void>;
  busy?: boolean;
  error?: string | null;
}

const ACCEPT: Record<Tab, string> = {
  image: 'image/jpeg,image/png,image/bmp,image/tiff,image/webp',
  video: 'video/mp4,video/quicktime,video/x-msvideo,video/x-matroska,video/webm',
  audio: 'audio/wav,audio/mpeg,audio/flac,audio/mp4,audio/aac,audio/ogg',
};

const TABS: Array<{ key: Tab; label: string; icon: 'image' | 'video' | 'audio' }> = [
  { key: 'image', label: '图像', icon: 'image' },
  { key: 'video', label: '视频', icon: 'video' },
  { key: 'audio', label: '音频', icon: 'audio' },
];

const FORMATS: Record<Tab, string> = {
  image: 'JPG PNG BMP TIFF WEBP',
  video: 'MP4 MOV AVI MKV WEBM',
  audio: 'WAV MP3 FLAC M4A AAC OGG',
};

const SAMPLES_FORENSICS: Array<{
  label: string;
  file: string;
  icon: 'image' | 'video' | 'audio' | 'target';
}> = [
  { label: '自然图像', file: 'sample_photo.jpg', icon: 'image' },
  { label: '拼接篡改', file: 'sample_tampered.jpg', icon: 'target' },
  { label: '视频片段', file: 'sample_video.mp4', icon: 'video' },
  { label: '音频片段', file: 'sample_audio.wav', icon: 'audio' },
];

const SAMPLES_AIGC: Array<{
  label: string;
  file: string;
  icon: 'image' | 'video' | 'audio' | 'target';
}> = [
  { label: '真实照片', file: 'sample_photo.jpg', icon: 'image' },
  { label: 'AIGC伪造(ProGAN)', file: 'sample_aigc.png', icon: 'target' },
  { label: '视频片段', file: 'sample_video.mp4', icon: 'video' },
];

function formatSize(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

/**
 * Sample intake for the inspection bench.
 *
 * The drop zone is mounted on a shallow 3D tray that tips toward the
 * pointer, and a scan beam sweeps across it while the analysis runs.
 * "开始分析" stays disabled until a file has actually been chosen.
 */
const MISSIONS: Array<{
  key: AnalysisMode;
  label: string;
  hint: string;
}> = [
  {
    key: 'forensics',
    label: '篡改取证',
    hint: '定位拼接 / Deepfake / 局部篡改（TruFor · MVSS · PSCC）',
  },
  {
    key: 'aigc',
    label: 'AIGC生成检测',
    hint: '判定整图是否由生成模型产生（Effort · GenImage）',
  },
];

export function UploadPanel({ onAnalyze, busy, error }: Props) {
  const [mode, setMode] = useState<AnalysisMode>('forensics');
  const [tab, setTab] = useState<Tab>('image');
  const [file, setFile] = useState<File | null>(null);
  const [dragging, setDragging] = useState(false);
  const [loadingSample, setLoadingSample] = useState(false);
  const inputRef = useRef<HTMLInputElement | null>(null);
  const stageRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (mode === 'aigc' && tab === 'audio') setTab('image');
  }, [mode, tab]);

  // Pointer-driven tilt on the tray.
  const handlePointerMove = useCallback((event: React.PointerEvent<HTMLDivElement>) => {
    const stage = stageRef.current;
    if (!stage) return;
    const rect = stage.getBoundingClientRect();
    const px = (event.clientX - rect.left) / rect.width - 0.5;
    const py = (event.clientY - rect.top) / rect.height - 0.5;
    stage.style.setProperty('--tilt-x', `${(-py * 7).toFixed(2)}deg`);
    stage.style.setProperty('--tilt-y', `${(px * 9).toFixed(2)}deg`);
  }, []);

  const resetTilt = useCallback(() => {
    const stage = stageRef.current;
    if (!stage) return;
    stage.style.setProperty('--tilt-x', '0deg');
    stage.style.setProperty('--tilt-y', '0deg');
  }, []);

  useEffect(() => {
    if (busy) return;
    const stage = stageRef.current;
    if (!stage) return;
    stage.classList.remove('tilting');
  }, [busy]);

  const pick = (next: File) => setFile(next);

  const loadSample = async (name: string) => {
    setLoadingSample(true);
    try {
      const response = await fetch(`/samples/${name}`);
      if (!response.ok) return;
      const blob = await response.blob();
      pick(new File([blob], name, { type: blob.type }));
    } finally {
      setLoadingSample(false);
    }
  };

  const canAnalyze = !!file && !busy && !loadingSample;

  return (
    <div className="sheet">
      <div className="section">
        <div className="section-head">
          <span className="section-mark" />
          <h3 className="section-title">提交检材</h3>
          <span className="section-aside">
            {mode === 'aigc' ? 'Effort AIGC' : '14 operators'}
          </span>
        </div>

        <div className="mission-switch" role="radiogroup" aria-label="分析任务">
          {MISSIONS.map((item) => (
            <button
              key={item.key}
              type="button"
              role="radio"
              aria-checked={mode === item.key}
              className={`mission-card ${mode === item.key ? 'active' : ''}`}
              disabled={busy}
              onClick={() => setMode(item.key)}
            >
              <span className="mission-label">{item.label}</span>
              <span className="mission-hint">{item.hint}</span>
            </button>
          ))}
        </div>

        {error && (
          <div className="error-banner">
            <span className="ico">
              <Icon name="alert" size={15} />
            </span>
            {error}
          </div>
        )}

        <div className="upload-grid">
          <div className="tray">
            <div
              className="tray-stage"
              ref={stageRef}
              onPointerMove={handlePointerMove}
              onPointerLeave={resetTilt}
            >
              <span className="tray-grid" aria-hidden="true" />

              <div className="upload-tabs" role="tablist" aria-label="检材类型">
                {TABS.filter((item) => mode !== 'aigc' || item.key !== 'audio').map((item) => (
                  <button
                    key={item.key}
                    className={`tab ${tab === item.key ? 'active' : ''}`}
                    onClick={() => setTab(item.key)}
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

              <div
                className={`upload-drop ${dragging ? 'dragging' : ''} ${file ? 'has-file' : ''}`}
                onClick={() => inputRef.current?.click()}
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
                <div className="upload-icon">
                  <Icon name={file ? 'check' : 'upload'} size={19} />
                </div>
                <h3>{file ? '检材已就绪' : '拖拽检材到此处，或点击选择'}</h3>
                <div className="upload-formats">{FORMATS[tab]}</div>
                <input
                  ref={inputRef}
                  type="file"
                  accept={ACCEPT[tab]}
                  style={{ display: 'none' }}
                  onChange={(e) => {
                    const picked = e.target.files;
                    if (picked && picked.length) pick(picked[0]);
                    e.target.value = '';
                  }}
                />
              </div>

              {/* 分析进行中：光束扫过检材 */}
              <div className={`scanbeam ${busy ? 'active' : ''}`} aria-hidden="true" />

              {file && (
                <div className="file-slip">
                  <span className="ico">
                    <Icon name="file" size={16} />
                  </span>
                  <div style={{ minWidth: 0, flex: 1 }}>
                    <div className="file-slip-name">{file.name}</div>
                    <div className="file-slip-meta">
                      {formatSize(file.size)} · {file.type || 'unknown'}
                    </div>
                  </div>
                  <button
                    type="button"
                    className="file-slip-clear"
                    onClick={() => setFile(null)}
                    aria-label="移除检材"
                    disabled={busy}
                  >
                    <Icon name="x" size={13} />
                  </button>
                </div>
              )}
            </div>

            <button
              type="button"
              className="btn btn-primary btn-lg"
              style={{ width: '100%', marginTop: 22 }}
              disabled={!canAnalyze}
              onClick={() => {
                if (file) void onAnalyze(file, mode);
              }}
            >
              <Icon name={busy ? 'clock' : 'scan'} size={15} />
              {busy ? '分析中…' : mode === 'aigc' ? '开始 AIGC 检测' : '开始篡改取证'}
            </button>
          </div>

          <div>
            <div className="section-head" style={{ marginBottom: 10 }}>
              <span className="section-mark amber" />
              <h3 className="section-title" style={{ fontSize: 12 }}>
                内置检材
              </h3>
            </div>
            <div className="sample-list">
              {(mode === 'aigc' ? SAMPLES_AIGC : SAMPLES_FORENSICS).map((sample) => (
                <button
                  key={`${mode}-${sample.file}`}
                  type="button"
                  className={`sample-btn ${file?.name === sample.file ? 'selected' : ''}`}
                  disabled={busy || loadingSample}
                  onClick={() => void loadSample(sample.file)}
                >
                  <span className="ico">
                    <Icon name={sample.icon} size={14} />
                  </span>
                  {sample.label}
                </button>
              ))}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
