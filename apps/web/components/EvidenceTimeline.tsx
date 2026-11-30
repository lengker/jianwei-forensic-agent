'use client';

import ReactECharts from 'echarts-for-react';
import { useMemo } from 'react';
import { toolLabel } from '@/lib/toolLabels';

interface Props {
  timeline: Array<{ time: number; score: number; peak?: number; tool?: string }>;
  height?: number;
}

const AXIS = '#6d8492';
const GRID = '#dce5f1';
const MONO = 'IBM Plex Mono, Consolas, monospace';

const TOOL_COLOR: Record<string, string> = {
  deepfakebench: '#dc3545',
  video_temporal: '#2859e8',
  aasist: '#d97706',
  lfcc_audio: '#2563eb',
  effort: '#7c3aed',
  spec_clip: '#0284c7',
  npr: '#e11d48',
  univfd: '#0f766e',
  trufor: '#f5a524',
  mvssnet: '#a78bfa',
  psccnet: '#2fb8d4',
  rppg: '#16a34a',
  pyvhr: '#38bdf8',
  optical_flow: '#ca8a04',
  temporal_consistency: '#ec4899',
  fft: '#0891b2',
  wavelet: '#9333ea',
  noise: '#64748b',
};

/** Frame/segment-level risk timeline for video and audio analyses. */
export function EvidenceTimeline({ timeline, height = 268 }: Props) {
  const option = useMemo(() => {
    const byTool: Record<string, Array<[number, number]>> = {};
    timeline.forEach((entry) => {
      const tool = entry.tool || 'risk';
      if (!byTool[tool]) {
        byTool[tool] = [];
      }
      byTool[tool].push([Number(entry.time ?? 0), Number(entry.score ?? 0)]);
    });
    Object.values(byTool).forEach((pts) => pts.sort((a, b) => a[0] - b[0]));

    const series = Object.entries(byTool).map(([tool, points], index) => ({
      name: toolLabel(tool),
      type: 'line' as const,
      smooth: true,
      showSymbol: points.length <= 24,
      symbolSize: 5,
      data: points,
      areaStyle: index === 0 ? { opacity: 0.1 } : undefined,
      itemStyle: { color: TOOL_COLOR[tool] || '#2859e8' },
      lineStyle: { width: 2, color: TOOL_COLOR[tool] || '#2859e8' },
    }));

    return {
      backgroundColor: 'transparent',
      tooltip: {
        trigger: 'axis' as const,
        backgroundColor: '#ffffff',
        borderColor: '#d4dfed',
        borderWidth: 1,
        padding: [7, 10],
        textStyle: { color: '#344b69', fontSize: 11, fontFamily: MONO },
        extraCssText: 'box-shadow: 0 18px 40px -20px rgba(35,62,100,.15); border-radius: 4px;',
      },
      legend: {
        data: Object.keys(byTool).map((t) => toolLabel(t)),
        textStyle: { color: AXIS, fontSize: 10, fontFamily: MONO },
        top: 0,
        itemWidth: 9,
        itemHeight: 9,
        icon: 'roundRect',
      },
      grid: { left: 44, right: 18, top: 34, bottom: 28 },
      xAxis: {
        type: 'value',
        name: 's',
        nameTextStyle: { color: AXIS, fontSize: 10, fontFamily: MONO },
        min: 'dataMin',
        max: 'dataMax',
        axisLabel: {
          color: AXIS,
          fontSize: 10,
          fontFamily: MONO,
          formatter: (val: number) => `${Number(val).toFixed(1)}s`,
        },
        axisLine: { lineStyle: { color: GRID } },
        splitLine: { lineStyle: { color: '#eef3f9' } },
      },
      yAxis: {
        type: 'value',
        min: 0,
        max: 1,
        axisLabel: { color: AXIS, fontSize: 10, fontFamily: MONO },
        splitLine: { lineStyle: { color: GRID } },
      },
      series,
    };
  }, [timeline]);

  if (!timeline.length) {
    return <div className="empty">静态媒体，无时间轴</div>;
  }
  return <ReactECharts option={option} style={{ height, width: '100%' }} notMerge lazyUpdate />;
}