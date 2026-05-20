"use client";

import { memo } from "react";
import { motion, AnimatePresence } from "framer-motion";
import { useWorkoutStore } from "@/store/workoutStore";
import StatusBadge from "@/components/shared/StatusBadge";
import { Dumbbell } from "lucide-react";

function ExerciseChipInner() {
  const prediction = useWorkoutStore((s) => s.prediction);
  const displayName = prediction.class
    .replace(/_/g, " ")
    .replace(/\b\w/g, (c) => c.toUpperCase());

  return (
    <div
      style={{
        borderRadius: "16px",
        padding: "24px",
        textAlign: "center",
        background:
          "linear-gradient(135deg, var(--accent-purple-15), rgba(124, 111, 232, 0.06))",
        border: "1px solid rgba(124, 111, 232, 0.35)",
      }}
    >
      <div
        style={{
          display: "flex",
          alignItems: "center",
          justifyContent: "center",
          gap: "10px",
          marginBottom: "8px",
        }}
      >
        <Dumbbell size={20} style={{ color: "var(--accent-purple)", opacity: 0.7 }} />
        <span
          style={{
            fontSize: "11px",
            fontWeight: 600,
            textTransform: "uppercase",
            letterSpacing: "0.12em",
            color: "var(--accent-purple)",
          }}
        >
          Detected Exercise
        </span>
      </div>
      <AnimatePresence mode="wait">
        <motion.p
          key={prediction.class}
          initial={{ opacity: 0, y: 6 }}
          animate={{ opacity: 1, y: 0 }}
          exit={{ opacity: 0, y: -6 }}
          transition={{ duration: 0.2 }}
          style={{
            fontSize: "26px",
            fontWeight: 700,
            color: "var(--text-primary)",
            marginBottom: "6px",
          }}
        >
          {displayName}
        </motion.p>
      </AnimatePresence>
      <StatusBadge
        state={prediction.state}
        confidence={prediction.confidence}
      />
    </div>
  );
}

export default memo(ExerciseChipInner);
