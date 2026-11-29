'use client';

import ReactECharts from 'echarts-for-react';
import { useMemo } from 'react';

interface GaugeProps {
  value: number;
  label?: string;
  color?: string;
}

const TRACK = '#16222b';
const MONO = 'JetBrains Mono, IBM Plex Mono, Consolas, monospace';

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
          center: ['50%', '56%'],
          progress: {
            show: true,
            width: 10,
            roundCap: true,
            itemStyle: {
              color: {
                type: 'linear',
                x: 0,
                y: 0,
                x2: 1,
                y2: 0,
                colorStops: [
                  { offset: 0, color: color + 'aa' },
                  { offset: 1, color },
                ],
              },
              shadowColor: color + '66',
              shadowBlur: 12,
            },
          },
          axisLine: {
            lineStyle: {
              width: 10,
              color: [
                [0.35, 'rgba(255,92,71,0.12)'],
                [0.6, 'rgba(245,165,36,0.12)'],
                [1, 'rgba(53,208,127,0.10)'],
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
                fontSize: 28,
                fontWeight: 700,
                color,
                fontFamily: MONO,
                textShadowColor: color + '44',
                textShadowBlur: 8,
              },
            },
          },
          animationDuration: 1200,
          animationEasingUpdate: 'cubicOut',
          data: [{ value: Math.max(0, Math.min(1, value)) }],
        },
      ],
    }),
    [value, color],
  );

  return (
    <div className="gauge">
      <ReactECharts option={option} style={{ height: 148, width: 148 }} notMerge lazyUpdate />
      <div className="gauge-center">
        <div className="gauge-label">{label}</div>
      </div>
    </div>
  );
}
