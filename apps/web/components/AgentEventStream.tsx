'use client';

import { useEffect, useRef } from 'react';
import { plainLanguage, toolLabel } from '@/lib/toolLabels';

interface Props {
  events: Array<{
    seq: number;
    message: string;
    level: string;
    tool?: string | null;
    type: string;
  }>;
  live?: boolean;
}

/** Live evidence-chain event stream (structured events, not model reasoning). */
export function AgentEventStream({ events, live }: Props) {
  const ref = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    const node = ref.current;
    if (node) node.scrollTop = node.scrollHeight;
  }, [events.length]);

  if (!events.length) {
    return (
      <div className="empty">
        <span
          style={{
            width: 6,
            height: 6,
            borderRadius: '50%',
            background: 'var(--ink-faint)',
            display: 'inline-block',
            marginRight: 8,
          }}
        />
        等待检查开始…
      </div>
    );
  }

  return (
    <div className="event-log" ref={ref}>
      {events.map((event) => (
        <div className={`event-row event-lvl-${event.level}`} key={`${event.seq}-${event.type}`}>
          <span className="event-seq">{String(event.seq).padStart(3, '0')}</span>
          <span className="event-msg">{plainLanguage(event.message)}</span>
          {event.tool && (
            <span className="tag" style={{ marginLeft: 'auto', alignSelf: 'flex-start' }}>
              {toolLabel(event.tool)}
            </span>
          )}
        </div>
      ))}
      {live && (
        <div className="event-row" style={{ color: 'var(--teal)' }}>
          <span className="event-seq" style={{ animation: 'pulse 1s infinite', color: 'var(--teal)' }}>
            ●
          </span>
          <span className="event-msg" style={{ color: 'var(--teal)' }}>
            正在检查文件…
          </span>
        </div>
      )}
    </div>
  );
}
