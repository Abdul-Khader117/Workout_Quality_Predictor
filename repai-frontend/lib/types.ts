// ── SSE Payload (from FastAPI /stream) ──────────────────────────────────────

export interface PredictionData {
  class: string;
  confidence: number;
  state: "buffering" | "confident" | "medium" | "low" | "unsure";
}

export interface QualityData {
  reps: number;
  rep_progress: number;
  form_score: number;
  rep_hint: string;
  form_issues: string[];
  danger_landmarks?: [number, number][]; // [x, y] normalized coordinates
}

export interface SSEPayload {
  fps: number;
  buffer_fill: number;
  buffer_max: number;
  prediction: PredictionData;
  quality: QualityData;
  status?: string;
}

// ── Session Summary (from GET /session_summary) ─────────────────────────────

export interface FormOverTimeEntry {
  rep: number;
  exercise: string;
  score: number;
}

export interface ExerciseSummary {
  name: string;
  reps: number;
  avg_score: number;
  great_form_pct: number;
  great_reps: number;
  scores: number[];
}

export interface RepTimelineEntry {
  timestamp: string;
  exercise: string;
  rep_number: number;
  score: number;
}

export interface SessionSummary {
  session_start: string;
  exercises: number;
  total_reps: number;
  avg_quality: number;
  accuracy: number;
  form_over_time: FormOverTimeEntry[];
  exercise_summaries: ExerciseSummary[];
  rep_timeline: RepTimelineEntry[];
}
