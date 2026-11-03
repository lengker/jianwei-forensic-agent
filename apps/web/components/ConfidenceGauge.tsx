'use client';

import ReactECharts from 'echarts-for-react';
import { useMemo } from 'react';

interface GaugeProps {
  value: number;
  label?: string;
  color?: string;
}

const TRACK = '#16222b';
const MONO = 'IBM Plex Mono, Consolas, monospace';

/** Circular authenticity gauge (0..1, 1 = fully genuine). */
export function ConfidenceGauge({ value, label = '真实性', color = '#2fb8d4' }: GaugeProps) {
  const option = useMemo(
    () => ({
      backgroundColor: 'transparent',
      series: [
        {
          type: 'gauge',
          startAngle: 210,
          endAngle: -30,
          min: 0,
          max: 1,
          radius: '100%',
          center: ['50%', '58%'],
          progress: { show: true, width: 7, roundCap: true, itemStyle: { color } },
          axisLine: {
            lineStyle: {
              width: 7,
              color: [
                [0.35, 'rgba(255,92,71,0.18)'],
                [0.6, 'rgba(245,165,36,0.18)'],
                [1, 'rgba(53,208,127,0.16)'],
              ],
            },
          },
          axisTick: { show: false },
          splitLine: { show: false },
          axisLabel: { show: false },
          pointer: { show: false },
          anchor: { show: false },
          title: { show: false },
          detail: {
            valueAnimation: true,
            offsetCenter: [0, '-6%'],
            formatter: (v: number) => `{v|${v.toFixed(3)}}`,
            rich: {
              v: {
                fontSize: 24,
                fontWeight: 600,
                color,
                fontFamily: MONO,
              },
            },
          },
          data: [{ value: Math.max(0, Math.min(1, value)) }],
        },
      ],
    }),
    [value, color],
  );

  return (
    <div className="gauge">
      <ReactECharts option={option} style={{ height: 126, width: 126 }} notMerge lazyUpdate />
      <div className="gauge-center">
        <div className="gauge-label">{label}</div>
      </div>
    </div>
  );
}