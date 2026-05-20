"use client";

import { memo } from "react";
import { useWorkoutStore } from "@/store/workoutStore";

function getScoreColor(score: number): string {
  if (score >= 80) return "var(--accent-teal)";
  if (score >= 50) return "var(--accent-amber)";
  return "var(--accent-red)";
}

function getScoreLabel(score: number): string {
  if (score >= 80) return "Great";
  if (score >= 50) return "Okay";
  return "Needs Work";
}

function FormScoreBarInner() {
  const form_score = useWorkoutStore((s) => s.quality.form_score);
  const color = getScoreColor(form_score);

  return (
    <div
      style={{
        display: "flex",
        flexDirection: "column",
        alignItems: "center",
        padding: "24px 16px",
        borderRadius: "16px",
        backgroundColor: "var(--bg-elevated)",
        border: "1px solid var(--border-subtle)",
      }}
    >
      <p
        style={{
          fontSize: "11px",
          fontWeight: 600,
          textTransform: "uppercase",
          letterSpacing: "0.1em",
          marginBottom: "8px",
          color: "var(--text-secondary)",
        }}
      >
        Form Score
      </p>
      <p
        className="tabular-nums"
        style={{
          fontSize: "40px",
          fontWeight: 700,
          lineHeight: 1,
          marginBottom: "6px",
          color: "var(--text-primary)",
        }}
      >
        {form_score.toFixed(1)}
      </p>
      <span
        style={{
          fontSize: "12px",
          fontWeight: 600,
          color: color,
          marginBottom: "16px",
        }}
      >
        {getScoreLabel(form_score)}
      </span>

      {/* Horizontal progress bar — CSS transition instead of framer-motion */}
      <div style={{ width: "100%" }}>
        <div
          style={{
            width: "100%",
            height: "10px",
            borderRadius: "999px",
            overflow: "hidden",
            backgroundColor: "var(--border-subtle)",
          }}
        >
          <div
            style={{
              height: "100%",
              borderRadius: "999px",
              width: `${Math.min(form_score, 100)}%`,
              backgroundColor: color,
              transition: "width 0.15s ease-out, background-color 0.3s ease",
            }}
          />
        </div>
        <div
          style={{
            display: "flex",
            justifyContent: "space-between",
            marginTop: "6px",
          }}
        >
          <span style={{ fontSize: "10px", color: "var(--text-muted)" }}>
            0
          </span>
          <span style={{ fontSize: "10px", color: "var(--text-muted)" }}>
            100
          </span>
        </div>
      </div>
    </div>
  );
}

export default memo(FormScoreBarInner);
