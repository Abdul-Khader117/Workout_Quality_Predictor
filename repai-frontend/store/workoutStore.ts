import { create } from "zustand";
import type { SSEPayload, SessionSummary } from "@/lib/types";

interface WorkoutState {
  // Connection
  isConnected: boolean;
  isSessionActive: boolean;
  isReconnecting: boolean;

  // Live data from SSE
  fps: number;
  bufferFill: number;
  bufferMax: number;
  prediction: SSEPayload["prediction"];
  quality: SSEPayload["quality"];

  // Session summary
  summary: SessionSummary | null;
  isSummaryLoading: boolean;

  // Actions
  setConnected: (v: boolean) => void;
  setSessionActive: (v: boolean) => void;
  setReconnecting: (v: boolean) => void;
  updateFromSSE: (payload: SSEPayload) => void;
  setSummary: (s: SessionSummary | null) => void;
  setSummaryLoading: (v: boolean) => void;
  reset: () => void;
}

const initialPrediction: SSEPayload["prediction"] = {
  class: "Buffering...",
  confidence: 0,
  state: "buffering",
};

const initialQuality: SSEPayload["quality"] = {
  reps: 0,
  rep_progress: 0,
  form_score: 0,
  rep_hint: "",
  form_issues: [],
  danger_landmarks: [],
};

export const useWorkoutStore = create<WorkoutState>((set) => ({
  isConnected: false,
  isSessionActive: false,
  isReconnecting: false,

  fps: 0,
  bufferFill: 0,
  bufferMax: 30,
  prediction: initialPrediction,
  quality: initialQuality,

  summary: null,
  isSummaryLoading: false,

  setConnected: (v) => set({ isConnected: v }),
  setSessionActive: (v) => set({ isSessionActive: v }),
  setReconnecting: (v) => set({ isReconnecting: v }),

  updateFromSSE: (payload) =>
    set({
      fps: payload.fps,
      bufferFill: payload.buffer_fill,
      bufferMax: payload.buffer_max,
      prediction: payload.prediction,
      quality: payload.quality,
    }),

  setSummary: (s) => set({ summary: s }),
  setSummaryLoading: (v) => set({ isSummaryLoading: v }),

  reset: () =>
    set({
      fps: 0,
      bufferFill: 0,
      bufferMax: 30,
      prediction: initialPrediction,
      quality: initialQuality,
      isConnected: false,
      isSessionActive: false,
      isReconnecting: false,
      summary: null,
    }),
}));
