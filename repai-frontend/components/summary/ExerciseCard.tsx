"use client";

import { motion } from "framer-motion";
import {
  BarChart,
  Bar,
  ResponsiveContainer,
  Cell,
} from "recharts";
import type { ExerciseSummary } from "@/lib/types";

interface ExerciseCardProps {
  exercise: ExerciseSummary;
  index: number;
}

function getBarColor(score: number): string {
  if (score >= 60) return "var(--accent-teal)";
  if (score >= 40) return "var(--accent-amber)";
  return "var(--accent-red)";
}

export default function ExerciseCard({ exercise, index }: ExerciseCardProps) {
  const displayName = exercise.name
    .replace(/_/g, " ")
    .replace(/\b\w/g, (c) => c.toUpperCase());

  const barData = exercise.scores.map((s, i) => ({ rep: i + 1, score: s }));

  return (
    <motion.div
      initial={{ opacity: 0, y: 20 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ delay: index * 0.08, duration: 0.4 }}
      className="rounded-xl p-5 card-glow"
      style={{
        backgroundColor: "var(--bg-surface)",
        border: "1px solid var(--border-subtle)",
        minWidth: 280,
      }}
    >
      <h4 className="text-lg font-bold mb-1" style={{ color: "var(--text-primary)" }}>
        {displayName}
      </h4>
      <p className="text-sm mb-4" style={{ color: "var(--text-secondary)" }}>
        {exercise.reps} reps · Avg {exercise.avg_score}/100
      </p>

      {/* Great form bar */}
      <div className="mb-4">
        <div className="flex justify-between text-xs mb-1">
          <span style={{ color: "var(--text-secondary)" }}>Great form</span>
          <span className="font-semibold" style={{ color: "var(--accent-teal)" }}>
            {exercise.great_form_pct}%
          </span>
        </div>
        <div
          className="w-full h-2 rounded-full overflow-hidden"
          style={{ backgroundColor: "var(--border-subtle)" }}
        >
          <motion.div
            className="h-full rounded-full"
            initial={{ width: 0 }}
            animate={{ width: `${exercise.great_form_pct}%` }}
            transition={{ duration: 0.6, delay: index * 0.08 + 0.3 }}
            style={{ backgroundColor: "var(--accent-teal)" }}
          />
        </div>
      </div>

      {/* Mini histogram */}
      <div style={{ height: 80 }}>
        <ResponsiveContainer width="100%" height="100%">
          <BarChart data={barData} margin={{ top: 0, right: 0, bottom: 0, left: 0 }}>
            <Bar dataKey="score" radius={[2, 2, 0, 0]}>
              {barData.map((entry, i) => (
                <Cell key={i} fill={getBarColor(entry.score)} />
              ))}
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      </div>

      {/* Chip */}
      <div
        className="mt-3 inline-flex items-center gap-1 px-3 py-1 rounded-full text-xs font-semibold"
        style={{
          backgroundColor: "var(--accent-teal-15)",
          color: "var(--accent-teal)",
        }}
      >
        {exercise.great_reps} great reps / {exercise.reps}
      </div>
    </motion.div>
  );
}
