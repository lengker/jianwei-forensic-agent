'use client';

import ReactECharts from 'echarts-for-react';
import { useMemo } from 'react';
import { toolLabel } from '@/lib/toolLabels';

interface Props {
  contributions: Array<{
    tool: string;
    modality: string;
    fake_score: number;
    reliability: number;
    contribution: number;
  }>;
}

const AXIS = '#6d8492';
const GRID = '#dce5f1';
const MONO = 'IBM Plex Mono, Consolas, monospace';

const TOOLTIP = {
  backgroundColor: '#ffffff',
  borderColor: '#d4dfed',
  borderWidth: 1,
  padding: [7, 10],
  textStyle: { color: '#344b69', fontSize: 11, fontFamily: MONO },
  extraCssText: 'box-shadow: 0 18px 40px -20px rgba(35,62,100,.15); border-radius: 4px;',
};

/** Radar chart comparing each method's suspicion and reliability. */
export function ConfidenceRadar({ contributions }: Props) {
  const option = useMemo(() => {
    const top = contributions.slice(0, 8);
    const names = top.map((c) => toolLabel(c.tool));
    return {
      backgroundColor: 'transparent',
      tooltip: TOOLTIP,
      legend: {
        data: ['伪造嫌疑', '结果可信度'],
        textStyle: { color: AXIS, fontSize: 10 },
        bottom: 0,
        itemWidth: 9,
        itemHeight: 9,
        icon: 'roundRect',
      },
      radar: {
        indicator: names.map((name) => ({ name, max: 1 })),
        radius: '60%',
        center: ['50%', '45%'],
        splitNumber: 4,
        axisName: { color: AXIS, fontSize: 9.5, fontFamily: MONO },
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
              value: top.map((c) => c.fake_score),
              name: '伪造嫌疑',
              areaStyle: { color: 'rgba(255,92,71,0.16)' },
              lineStyle: { color: '#ff5c47', width: 1.4 },
              itemStyle: { color: '#ff5c47' },
            },
            {
              value: top.map((c) => c.reliability),
              name: '结果可信度',
              areaStyle: { color: 'rgba(47,184,212,0.16)' },
              lineStyle: { color: '#2fb8d4', width: 1.4 },
              itemStyle: { color: '#2fb8d4' },
            },
          ],
        },
      ],
    };
  }, [contributions]);

  if (!contributions.length) {
    return <div className="empty">暂无方法贡献数据</div>;
  }
  return <ReactECharts option={option} className="chart" notMerge lazyUpdate />;
}