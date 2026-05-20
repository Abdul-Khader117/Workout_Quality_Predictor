"use client";

import { useState, useMemo } from "react";
import { Search } from "lucide-react";
import type { RepTimelineEntry } from "@/lib/types";

interface RepTimelineProps {
  timeline: RepTimelineEntry[];
}

function getScoreBadgeStyle(score: number) {
  if (score >= 60)
    return {
      backgroundColor: "var(--accent-teal-15)",
      color: "var(--accent-teal)",
      border: "1px solid rgba(29, 184, 133, 0.3)",
    };
  if (score >= 40)
    return {
      backgroundColor: "var(--accent-amber-15)",
      color: "var(--accent-amber)",
      border: "1px solid rgba(240, 160, 32, 0.3)",
    };
  return {
    backgroundColor: "var(--accent-red-15)",
    color: "var(--accent-red)",
    border: "1px solid rgba(226, 75, 74, 0.3)",
  };
}

export default function RepTimeline({ timeline }: RepTimelineProps) {
  const [filter, setFilter] = useState("");

  const filtered = useMemo(() => {
    if (!filter) return timeline;
    const q = filter.toLowerCase();
    return timeline.filter((e) => e.exercise.toLowerCase().includes(q));
  }, [timeline, filter]);

  return (
    <div
      className="rounded-xl p-6"
      style={{
        backgroundColor: "var(--bg-surface)",
        border: "1px solid var(--border-subtle)",
      }}
    >
      <div className="flex items-center justify-between mb-4">
        <h3
          className="text-sm font-semibold uppercase tracking-widest"
          style={{ color: "var(--text-secondary)" }}
        >
          Rep Timeline
        </h3>

        {/* Filter input */}
        <div
          className="flex items-center gap-2 px-3 py-1.5 rounded-lg"
          style={{
            backgroundColor: "var(--bg-elevated)",
            border: "1px solid var(--border-subtle)",
          }}
        >
          <Search size={14} style={{ color: "var(--text-muted)" }} />
          <input
            type="text"
            placeholder="Filter by exercise..."
            value={filter}
            onChange={(e) => setFilter(e.target.value)}
            className="bg-transparent border-none outline-none text-xs w-36"
            style={{ color: "var(--text-primary)" }}
          />
        </div>
      </div>

      {/* Scrollable table */}
      <div
        className="space-y-1 overflow-y-auto pr-1"
        style={{ maxHeight: 320 }}
      >
        {filtered.length === 0 ? (
          <p className="text-sm py-4 text-center" style={{ color: "var(--text-muted)" }}>
            No reps found
          </p>
        ) : (
          filtered.map((entry, i) => {
            const badgeStyle = getScoreBadgeStyle(entry.score);
            const displayName = entry.exercise
              .replace(/_/g, " ")
              .replace(/\b\w/g, (c) => c.toUpperCase());

            return (
              <div
                key={`${entry.timestamp}-${i}`}
                className="flex items-center gap-4 px-4 py-2.5 rounded-lg transition-colors duration-150 cursor-default"
                style={{ backgroundColor: "transparent" }}
                onMouseEnter={(e) => {
                  e.currentTarget.style.backgroundColor = "var(--bg-elevated)";
                }}
                onMouseLeave={(e) => {
                  e.currentTarget.style.backgroundColor = "transparent";
                }}
              >
                {/* Timestamp */}
                <span
                  className="text-xs font-mono shrink-0 w-20 tabular-nums"
                  style={{ color: "var(--text-muted)" }}
                >
                  {entry.timestamp.split(" ")[1] || entry.timestamp}
                </span>

                {/* Exercise chip */}
                <span
                  className="text-xs font-semibold px-2.5 py-1 rounded-md shrink-0"
                  style={{
                    backgroundColor: "var(--accent-purple-15)",
                    color: "var(--accent-purple)",
                  }}
                >
                  {displayName}
                </span>

                {/* Rep number */}
                <span
                  className="text-xs flex-1"
                  style={{ color: "var(--text-secondary)" }}
                >
                  Rep #{entry.rep_number}
                </span>

                {/* Score badge */}
                <span
                  className="text-xs font-semibold px-2.5 py-1 rounded-md tabular-nums"
                  style={badgeStyle}
                >
                  {(entry.score ?? 0).toFixed(1)}
                </span>
              </div>
            );
          })
        )}
      </div>
    </div>
  );
}
