import { useCallback, useEffect, useRef, useState } from 'react';

const MAX_BACKOFF_MS = 15000;
const HEARTBEAT_MS = 25000;

/**
 * Live connection to the backend push channel.
 *
 * Two bugs this had to fix:
 *
 *  1. `ws.onclose` scheduled `setTimeout(connect, delay)` but never stored the
 *     timer id, so the effect cleanup could not cancel it. Unmounting therefore
 *     left a pending reconnect that opened a brand-new socket after the
 *     component was gone.
 *  2. That cleanup called `ws.close()`, which fires `onclose`, which scheduled
 *     another reconnect — so unmounting actively *started* an endless
 *     reconnect loop. Under React 18 StrictMode (which mounts, unmounts and
 *     remounts every component in development) this happened on every page load.
 *
 * A `closedByUs` flag now distinguishes a deliberate teardown from a dropped
 * connection, and every timer is tracked and cleared.
 */
export default function useWebSocket(url) {
  const [status, setStatus] = useState('connecting'); // connecting | online | offline
  const [lastMessage, setLastMessage] = useState(null);

  const wsRef = useRef(null);
  const retryRef = useRef(0);
  const reconnectTimerRef = useRef(null);
  const heartbeatRef = useRef(null);
  const closedByUsRef = useRef(false);

  const clearTimers = useCallback(() => {
    if (reconnectTimerRef.current) {
      clearTimeout(reconnectTimerRef.current);
      reconnectTimerRef.current = null;
    }
    if (heartbeatRef.current) {
      clearInterval(heartbeatRef.current);
      heartbeatRef.current = null;
    }
  }, []);

  const connect = useCallback(() => {
    if (!url) {
      setStatus('offline');
      return;
    }
    if (closedByUsRef.current) return;

    let ws;
    try {
      ws = new WebSocket(url);
    } catch {
      setStatus('offline');
      return;
    }
    wsRef.current = ws;

    ws.onopen = () => {
      if (closedByUsRef.current) {
        ws.close();
        return;
      }
      setStatus('online');
      retryRef.current = 0;
      // Keeps intermediaries from dropping an idle connection. The server
      // answers {"type":"ping"} with a pong and ignores everything else.
      heartbeatRef.current = setInterval(() => {
        if (ws.readyState === WebSocket.OPEN) {
          ws.send(JSON.stringify({ type: 'ping' }));
        }
      }, HEARTBEAT_MS);
    };

    ws.onmessage = (evt) => {
      let payload;
      try {
        payload = JSON.parse(evt.data);
      } catch {
        payload = evt.data;
      }
      // Heartbeat replies are not application messages.
      if (payload && payload.type === 'pong') return;
      setLastMessage(payload);
    };

    ws.onclose = () => {
      if (heartbeatRef.current) {
        clearInterval(heartbeatRef.current);
        heartbeatRef.current = null;
      }
      if (closedByUsRef.current) return;   // deliberate teardown — do not retry
      setStatus('offline');
      const delay = Math.min(1000 * 2 ** retryRef.current, MAX_BACKOFF_MS);
      retryRef.current += 1;
      reconnectTimerRef.current = setTimeout(connect, delay);
    };

    ws.onerror = () => {
      try {
        ws.close();      // onclose handles the retry scheduling
      } catch {
        /* already closing */
      }
    };
  }, [url]);

  useEffect(() => {
    closedByUsRef.current = false;
    retryRef.current = 0;
    connect();
    return () => {
      closedByUsRef.current = true;
      clearTimers();
      const ws = wsRef.current;
      wsRef.current = null;
      if (ws && (ws.readyState === WebSocket.OPEN || ws.readyState === WebSocket.CONNECTING)) {
        ws.close();
      }
    };
  }, [connect, clearTimers]);

  const send = useCallback((data) => {
    const ws = wsRef.current;
    if (ws?.readyState === WebSocket.OPEN) {
      ws.send(typeof data === 'string' ? data : JSON.stringify(data));
      return true;
    }
    return false;
  }, []);

  return { status, lastMessage, send };
}
