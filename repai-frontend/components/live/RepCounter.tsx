"use client";

import { memo } from "react";
import { useWorkoutStore } from "@/store/workoutStore";

function RepCounterInner() {
  const reps = useWorkoutStore((s) => s.quality.reps);
  const rep_progress = useWorkoutStore((s) => s.quality.rep_progress);

  // SVG arc calculations
  const size = 110;
  const strokeWidth = 7;
  const radius = (size - strokeWidth) / 2;
  const circumference = 2 * Math.PI * radius;
  const offset = circumference * (1 - rep_progress);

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
        Reps
      </p>
      <p
        className="tabular-nums"
        style={{
          fontSize: "48px",
          fontWeight: 700,
          lineHeight: 1,
          marginBottom: "16px",
          color: "var(--text-primary)",
        }}
      >
        {reps}
      </p>

      {/* Circular progress arc — CSS transition instead of framer-motion */}
      <div style={{ position: "relative", width: size, height: size }}>
        <svg
          width={size}
          height={size}
          style={{ transform: "rotate(-90deg)" }}
        >
          {/* Background track */}
          <circle
            cx={size / 2}
            cy={size / 2}
            r={radius}
            fill="none"
            stroke="var(--border-subtle)"
            strokeWidth={strokeWidth}
          />
          {/* Progress arc — CSS transition is GPU-composited, unlike framer-motion JS */}
          <circle
            cx={size / 2}
            cy={size / 2}
            r={radius}
            fill="none"
            stroke="var(--accent-teal)"
            strokeWidth={strokeWidth}
            strokeLinecap="round"
            strokeDasharray={circumference}
            strokeDashoffset={offset}
            style={{
              transition: "stroke-dashoffset 0.15s ease-out",
            }}
          />
        </svg>
        <div
          style={{
            position: "absolute",
            inset: 0,
            display: "flex",
            alignItems: "center",
            justifyContent: "center",
          }}
        >
          <span
            className="tabular-nums"
            style={{
              fontSize: "13px",
              fontWeight: 600,
              color: "var(--text-secondary)",
            }}
          >
            {Math.round(rep_progress * 100)}%
          </span>
        </div>
      </div>
    </div>
  );
}

export default memo(RepCounterInner);
