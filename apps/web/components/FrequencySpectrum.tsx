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

/** Radar chart of the audio anomaly indicators. */
export function FrequencySpectrum({ metrics, height = 250 }: Props) {
  const option = useMemo(() => {
    const anomalyKeys = [
      ['spectral_curvature', '频谱曲率'],
      ['frame_variance', '帧间方差'],
      ['hf_ratio_db', '高频能量比'],
      ['upper_band_flatness', '高频平坦度'],
    ] as const;

    const indicator = anomalyKeys.map(([key, name]) => ({
      name,
      max: Math.max(1, key === 'hf_ratio_db' ? 40 : 1),
    }));
    const values = anomalyKeys.map(([key]) => {
      const raw = Number(metrics?.[key] ?? 0);
      if (key === 'hf_ratio_db') return Number(((raw + 40) / 80).toFixed(4));
      return Number(Math.min(1, Math.max(0, raw)).toFixed(4));
    });

    return {
      backgroundColor: 'transparent',
      tooltip: {
        backgroundColor: '#ffffff',
        borderColor: '#d4dfed',
        borderWidth: 1,
        padding: [7, 10],
        textStyle: { color: '#344b69', fontSize: 11, fontFamily: MONO },
        extraCssText: 'box-shadow: 0 18px 40px -20px rgba(35,62,100,.15); border-radius: 4px;',
      },
      radar: {
        indicator,
        radius: '62%',
        center: ['50%', '50%'],
        axisName: { color: AXIS, fontSize: 10 },
        splitArea: { areaStyle: { color: ['rgba(229,237,250,0.55)', 'rgba(247,249,253,0.55)'] } },
        splitLine: { lineStyle: { color: GRID } },
        axisLine: { lineStyle: { color: GRID } },
      },
      series: [
        {
          type: 'radar',
          symbolSize: 3.5,
          data: [
            {
              value: values,
              name: '音频异常指标',
              areaStyle: { color: 'rgba(245,165,36,0.18)' },
              lineStyle: { color: '#f5a524', width: 1.4 },
              itemStyle: { color: '#f5a524' },
            },
          ],
        },
      ],
    };
  }, [metrics]);

  const profile = metrics?.segment_profile || [];
  const hasData = Object.keys(metrics || {}).length > 0;

  if (!hasData) {
    return <div className="empty">无频谱数据</div>;
  }

  return (
    <div>
      <ReactECharts option={option} style={{ height, width: '100%' }} notMerge lazyUpdate />
      {profile.length > 0 && (
        <div style={{ marginTop: 8 }}>
          <div className="kv">
            <span className="kv-key">能量跳变</span>
            <span className="kv-value">
              {metrics?.energy_jumps ?? '-'}
              {metrics?.jump_fraction !== undefined ? `（${(metrics.jump_fraction * 100).toFixed(1)}%）` : ''}
            </span>
          </div>
          <div className="kv">
            <span className="kv-key">时长</span>
            <span className="kv-value">{metrics?.duration_sec ?? '-'} s</span>
          </div>
        </div>
      )}
    </div>
  );
}