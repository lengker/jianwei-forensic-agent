import type { AgentEvent } from './types';
import { getApiKey } from './auth';

/**
 * Base URL of the FastAPI WebSocket endpoint.
 *
 * The stream is opened from the browser, so it is addressed relative to
 * the current origin: the Next dev server proxies ``/analysis/*`` to the
 * backend. ``NEXT_PUBLIC_WS_BASE_URL`` still overrides this for setups
 * that terminate WebSockets elsewhere.
 */
const WS_BASE = (() => {
  const configured = process.env.NEXT_PUBLIC_WS_BASE_URL;
  if (configured) return configured.replace(/^http/, 'ws');
  if (typeof window !== 'undefined') {
    const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
    return `${protocol}//${window.location.host}`;
  }
  return 'ws://localhost:8000';
})();

export interface EventStreamOptions {
  jobId: string;
  afterSeq?: number;
  onEvent: (event: AgentEvent) => void;
  onOpen?: () => void;
  onClose?: () => void;
  onError?: (error: Event) => void;
}

/**
 * Opens a WebSocket to the agent event stream and auto-reconnects.
 */
export function openEventStream(options: EventStreamOptions): () => void {
  const { jobId, afterSeq = 0, onEvent, onOpen, onClose, onError } = options;
  let socket: WebSocket | null = null;
  let closed = false;
  let retry = 0;
  let timer: ReturnType<typeof setTimeout> | null = null;

  const connect = () => {
    if (closed) return;
    // Browsers cannot set headers on a WebSocket handshake, so the key
    // travels as a query parameter.
    const key = getApiKey();
    const auth = key ? `&api_key=${encodeURIComponent(key)}` : '';
    const url = `${WS_BASE}/analysis/${jobId}/events?after_seq=${afterSeq}${auth}`;
    try {
      socket = new WebSocket(url);
    } catch (error) {
      onError?.(error as Event);
      scheduleRetry();
      return;
    }

    socket.onopen = () => {
      retry = 0;
      onOpen?.();
    };
    socket.onmessage = (message) => {
      try {
        const payload = JSON.parse(message.data as string);
        if (payload.type === 'ping') return;
        onEvent(payload as AgentEvent);
      } catch {
        /* ignore malformed frames */
      }
    };
    socket.onerror = (error) => onError?.(error);
    socket.onclose = () => {
      onClose?.();
      scheduleRetry();
    };
  };

  const scheduleRetry = () => {
    if (closed) return;
    retry += 1;
    const delay = Math.min(1000 * 2 ** Math.min(retry, 4), 15000);
    timer = setTimeout(connect, delay);
  };

  connect();

  return () => {
    closed = true;
    if (timer) clearTimeout(timer);
    socket?.close();
  };
}
