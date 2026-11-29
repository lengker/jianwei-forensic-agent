'use client';

import { useMemo } from 'react';
import ReactECharts from 'echarts-for-react';

interface Props {
  metrics: Record<string, any>;
  height?: number;
}

const AXIS = '#6d8492';
const GRID = '#dce5f1';
const MONO = 'IBM Plex Mono, Consolas, monospace';

/** rPPG physiological-signal panel: BPM series + SNR curve. */
export function RPPGChart({ metrics, height = 270 }: Props) {
  const option = useMemo(() => {
    const series = metrics?.heart_rate_series || [];
    const times = series.map((s: any) => s.time);
    const bpm = series.map((s: any) => s.bpm);
    const snr = series.map((s: any) => s.snr);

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
        data: ['心率', 'SNR'],
        textStyle: { color: AXIS, fontSize: 10, fontFamily: MONO },
        top: 0,
        itemWidth: 9,
        itemHeight: 9,
        icon: 'roundRect',
      },
      grid: { left: 42, right: 42, top: 34, bottom: 26 },
      xAxis: {
        type: 'category',
        data: times.map((t: number) => t.toFixed(2)),
        axisLabel: { color: AXIS, fontSize: 10, fontFamily: MONO },
        axisLine: { lineStyle: { color: GRID } },
        axisTick: { show: false },
      },
      yAxis: [
        {
          type: 'value',
          name: 'BPM',
          nameTextStyle: { color: AXIS, fontSize: 10, fontFamily: MONO },
          axisLabel: { color: AXIS, fontSize: 10, fontFamily: MONO },
          splitLine: { lineStyle: { color: GRID } },
        },
        {
          type: 'value',
          name: 'dB',
          nameTextStyle: { color: AXIS, fontSize: 10, fontFamily: MONO },
          axisLabel: { color: AXIS, fontSize: 10, fontFamily: MONO },
          splitLine: { show: false },
        },
      ],
      series: [
        {
          name: '心率',
          type: 'line',
          smooth: true,
          data: bpm,
          lineStyle: { color: '#35d07f', width: 1.7 },
          itemStyle: { color: '#35d07f' },
          areaStyle: { color: 'rgba(53,208,127,0.12)' },
        },
        {
          name: 'SNR',
          type: 'line',
          yAxisIndex: 1,
          smooth: true,
          data: snr,
          lineStyle: { color: '#a78bfa', width: 1.2, type: 'dashed' },
          itemStyle: { color: '#a78bfa' },
        },
      ],
    };
  }, [metrics]);

  const hasSignal = (metrics?.heart_rate_series || []).length > 0;

  if (!hasSignal) {
    return <div className="empty">未提取到稳定生理信号</div>;
  }

  return <ReactECharts option={option} style={{ height, width: '100%' }} notMerge lazyUpdate />;
}