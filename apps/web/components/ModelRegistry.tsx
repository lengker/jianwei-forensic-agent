'use client';

import { toolLabel } from '@/lib/toolLabels';
import { Icon } from './Icon';

interface Props {
  models: Record<string, any>;
}

/** Compact registry of available detection methods. */
export function ModelRegistry({ models }: Props) {
  const entries = Object.entries(models || {});

  if (!entries.length) {
    return (
      <div className="empty">
        <span className="ico">
          <Icon name="cpu" size={20} />
        </span>
        检测方法列表暂不可用
      </div>
    );
  }

  const sorted = entries.slice().sort((a, b) => {
    const na = a[1]?.backend === 'native' ? 0 : 1;
    const nb = b[1]?.backend === 'native' ? 0 : 1;
    return na - nb || String(a[0]).localeCompare(String(b[0]));
  });

  const nativeCount = entries.filter(([, v]) => v?.backend === 'native').length;

  return (
    <div>
      <div
        style={{
          display: 'flex',
          justifyContent: 'space-between',
          alignItems: 'center',
          marginBottom: 10,
        }}
      >
        <span style={{ fontSize: 11, color: 'var(--ink-dim)' }}>
          共 {entries.length} 种方法
        </span>
        <span style={{ display: 'flex', gap: 5 }}>
          <span className="tag badge-native">正式模型 {nativeCount}</span>
          <span className="tag badge-heuristic">
            备用规则 {entries.length - nativeCount}
          </span>
        </span>
      </div>
      <div className="registry-grid">
        {sorted.map(([name, meta]) => (
          <div className={`registry-item ${meta?.loaded ? 'loaded' : ''}`} key={name}>
            <span className="ico">
              <Icon name={meta?.backend === 'native' ? 'cpu' : 'activity'} size={14} />
            </span>
            <div style={{ minWidth: 0, flex: 1 }}>
              <div className="registry-name">
                {toolLabel(name)}
                {meta?.enabled === false && <span className="tag">关闭</span>}
              </div>
              <div className="registry-sub">
                {meta?.backend === 'native' ? '正式模型' : '备用规则'} · {name}
              </div>
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}
