"use client";

import { useEffect, useRef, useCallback } from "react";
import { useWorkoutStore } from "@/store/workoutStore";
import type { SSEPayload } from "@/lib/types";

const API_BASE = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";
const RECONNECT_DELAY = 3000;
const MAX_RECONNECT_ATTEMPTS = 10;

// Throttle interval in ms — 10 UI updates per second is smooth and battery-efficient
const THROTTLE_MS = 100;

export function useSSE() {
  const isSessionActive = useWorkoutStore((s) => s.isSessionActive);
  const updateFromSSE = useWorkoutStore((s) => s.updateFromSSE);
  const setConnected = useWorkoutStore((s) => s.setConnected);
  const setReconnecting = useWorkoutStore((s) => s.setReconnecting);

  const esRef = useRef<EventSource | null>(null);
  const reconnectAttempts = useRef(0);
  const reconnectTimer = useRef<NodeJS.Timeout | null>(null);

  // Throttle refs — keep latest payload, flush on interval
  const latestPayload = useRef<SSEPayload | null>(null);
  const throttleTimer = useRef<NodeJS.Timeout | null>(null);

  const flushPayload = useCallback(() => {
    if (latestPayload.current) {
      updateFromSSE(latestPayload.current);
      latestPayload.current = null;
    }
  }, [updateFromSSE]);

  const handleMessage = useCallback(
    (event: MessageEvent) => {
      try {
        const data = JSON.parse(event.data);
        // If status is explicitly inactive, we don't process as live data
        if (data.status === "inactive") return;

        // Store latest, schedule throttled flush
        latestPayload.current = data as SSEPayload;
        if (!throttleTimer.current) {
          throttleTimer.current = setTimeout(() => {
            flushPayload();
            throttleTimer.current = null;
          }, THROTTLE_MS);
        }
      } catch (err) {
        // ignore parse errors
      }
    },
    [flushPayload],
  );

  const connect = useCallback(() => {
    if (esRef.current) {
      esRef.current.close();
    }

    const es = new EventSource(`${API_BASE}/stream`);
    esRef.current = es;

    es.onopen = () => {
      setConnected(true);
      setReconnecting(false);
      reconnectAttempts.current = 0;
    };

    es.onmessage = handleMessage;

    es.onerror = () => {
      es.close();
      esRef.current = null;
      setConnected(false);

      if (reconnectAttempts.current < MAX_RECONNECT_ATTEMPTS) {
        setReconnecting(true);
        reconnectAttempts.current += 1;
        if (reconnectTimer.current) clearTimeout(reconnectTimer.current);
        reconnectTimer.current = setTimeout(connect, RECONNECT_DELAY);
      } else {
        setReconnecting(false);
      }
    };
  }, [handleMessage, setConnected, setReconnecting]);

  const disconnect = useCallback(() => {
    if (reconnectTimer.current) {
      clearTimeout(reconnectTimer.current);
      reconnectTimer.current = null;
    }
    if (throttleTimer.current) {
      clearTimeout(throttleTimer.current);
      throttleTimer.current = null;
    }
    if (esRef.current) {
      esRef.current.close();
      esRef.current = null;
    }
    latestPayload.current = null;
    setConnected(false);
    setReconnecting(false);
  }, [setConnected, setReconnecting]);

  useEffect(() => {
    if (isSessionActive) {
      connect();
    } else {
      disconnect();
    }
    return () => {
      disconnect();
    };
  }, [isSessionActive, connect, disconnect]);

  return { connect, disconnect };
}

// API helper functions
export async function startSession(): Promise<boolean> {
  try {
    const res = await fetch(`${API_BASE}/session/start`, { method: "POST" });
    return res.ok;
  } catch {
    return false;
  }
}

export async function endSession(): Promise<boolean> {
  try {
    const res = await fetch(`${API_BASE}/session/end`, { method: "POST" });
    return res.ok;
  } catch {
    return false;
  }
}

export async function fetchSessionSummary() {
  const res = await fetch(`${API_BASE}/session_summary`);
  if (!res.ok) throw new Error("Failed to fetch summary");
  return res.json();
}

export const getVideoFeedUrl = () =>
  `${(process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000")}/video_feed`;
