'use client';

import { useEffect, useRef } from 'react';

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
    return <div className="empty">等待检验事件…</div>;
  }

  return (
    <div className="event-log" ref={ref}>
      {events.map((event) => (
        <div className="event-row" key={`${event.seq}-${event.type}`}>
          <span className="event-seq">{event.seq}</span>
          <span className={`event-msg event-lvl-${event.level}`}>{event.message}</span>
          {event.tool && <span className="tag">{event.tool}</span>}
        </div>
      ))}
      {live && (
        <div className="event-row">
          <span className="event-seq">•</span>
          <span className="event-msg" style={{ color: 'var(--teal)' }}>
            监听中
          </span>
        </div>
      )}
    </div>
  );
}
