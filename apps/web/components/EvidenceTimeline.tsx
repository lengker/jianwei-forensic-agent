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
  deepfakebench: '#ff5c47',
  trufor: '#f5a524',
  mvssnet: '#a78bfa',
  psccnet: '#2fb8d4',
  rppg: '#35d07f',
  pyvhr: '#38bdf8',
  optical_flow: '#facc15',
  temporal_consistency: '#f472b6',
  fft: '#22d3ee',
  wavelet: '#c084fc',
  noise: '#94a3b8',
};

/** Frame-level risk timeline for video analyses. */
export function EvidenceTimeline({ timeline, height = 268 }: Props) {
  const option = useMemo(() => {
    const byTool: Record<string, number[]> = {};
    const times: number[] = [];
    timeline.forEach((entry) => {
      const tool = entry.tool || 'risk';
      if (!byTool[tool]) {
        byTool[tool] = [];
        times.push(entry.time);
      }
      byTool[tool].push(entry.score);
    });

    const series = Object.entries(byTool).map(([tool, values], index) => ({
      name: toolLabel(tool),
      type: 'line' as const,
      smooth: true,
      showSymbol: false,
      data: values,
      areaStyle: index === 0 ? { opacity: 0.12 } : undefined,
      itemStyle: { color: TOOL_COLOR[tool] || '#2fb8d4' },
      lineStyle: { width: 1.5, color: TOOL_COLOR[tool] || '#2fb8d4' },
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
      grid: { left: 40, right: 14, top: 34, bottom: 26 },
      xAxis: {
        type: 'category',
        data: times.map((t) => t.toFixed(2)),
        axisLabel: { color: AXIS, fontSize: 10, fontFamily: MONO },
        axisLine: { lineStyle: { color: GRID } },
        axisTick: { show: false },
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