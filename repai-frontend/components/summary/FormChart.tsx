"use client";

import {
  LineChart,
  Line,
  XAxis,
  YAxis,
  Tooltip,
  ReferenceLine,
  ResponsiveContainer,
  CartesianGrid,
} from "recharts";
import type { FormOverTimeEntry } from "@/lib/types";

interface FormChartProps {
  data: FormOverTimeEntry[];
}

const EXERCISE_COLORS: Record<string, string> = {};
const COLOR_PALETTE = ["#1DB885", "#6C8EEF", "#F07A6A", "#F0A020", "#7C6FE8", "#E24B4A"];

function getExerciseColor(exercise: string): string {
  if (!EXERCISE_COLORS[exercise]) {
    const idx = Object.keys(EXERCISE_COLORS).length % COLOR_PALETTE.length;
    EXERCISE_COLORS[exercise] = COLOR_PALETTE[idx];
  }
  return EXERCISE_COLORS[exercise];
}

// eslint-disable-next-line @typescript-eslint/no-explicit-any
function CustomTooltip({ active, payload }: any) {
  if (!active || !payload?.length) return null;
  const d = payload[0].payload as FormOverTimeEntry;
  const name = d.exercise.replace(/_/g, " ").replace(/\b\w/g, (c: string) => c.toUpperCase());

  return (
    <div
      className="rounded-lg px-3 py-2 text-sm shadow-xl"
      style={{
        backgroundColor: "var(--bg-surface)",
        border: "1px solid var(--border-subtle)",
        color: "var(--text-primary)",
      }}
    >
      <p className="font-semibold">{name} Rep #{d.rep}</p>
      <p className="tabular-nums" style={{ color: getExerciseColor(d.exercise) }}>
        {d.score}/100
      </p>
    </div>
  );
}

export default function FormChart({ data }: FormChartProps) {
  // Group data by exercise for separate lines
  const exercises = [...new Set(data.map((d) => d.exercise))];

  return (
    <div
      className="rounded-xl p-6"
      style={{
        backgroundColor: "var(--bg-surface)",
        border: "1px solid var(--border-subtle)",
      }}
    >
      <h3
        className="text-sm font-semibold uppercase tracking-widest mb-4"
        style={{ color: "var(--text-secondary)" }}
      >
        Form Over Time
      </h3>

      <ResponsiveContainer width="100%" height={260}>
        <LineChart data={data}>
          <CartesianGrid stroke="var(--border-subtle)" strokeDasharray="3 3" />
          <XAxis
            dataKey="rep"
            stroke="var(--text-muted)"
            fontSize={11}
            tickLine={false}
            axisLine={false}
          />
          <YAxis
            domain={[0, 100]}
            stroke="var(--text-muted)"
            fontSize={11}
            tickLine={false}
            axisLine={false}
          />
          <Tooltip content={<CustomTooltip />} />
          <ReferenceLine
            y={60}
            stroke="var(--accent-teal)"
            strokeDasharray="6 3"
            label={{
              value: "Great form",
              fill: "var(--accent-teal)",
              fontSize: 11,
              position: "right",
            }}
          />
          {exercises.map((exercise) => (
            <Line
              key={exercise}
              data={data.filter((d) => d.exercise === exercise)}
              dataKey="score"
              stroke={getExerciseColor(exercise)}
              strokeWidth={2}
              dot={{ r: 3, fill: getExerciseColor(exercise) }}
              activeDot={{ r: 5 }}
              connectNulls
            />
          ))}
        </LineChart>
      </ResponsiveContainer>

      {/* Legend */}
      <div className="flex flex-wrap gap-4 mt-3">
        {exercises.map((exercise) => (
          <div key={exercise} className="flex items-center gap-1.5">
            <span
              className="w-3 h-3 rounded-full"
              style={{ backgroundColor: getExerciseColor(exercise) }}
            />
            <span className="text-xs" style={{ color: "var(--text-secondary)" }}>
              {exercise.replace(/_/g, " ").replace(/\b\w/g, (c) => c.toUpperCase())}
            </span>
          </div>
        ))}
      </div>
    </div>
  );
}
