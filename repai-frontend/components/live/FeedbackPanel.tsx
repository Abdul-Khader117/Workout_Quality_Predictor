"use client";

import { memo, useRef } from "react";
import { motion, AnimatePresence } from "framer-motion";
import { useWorkoutStore } from "@/store/workoutStore";
import { CheckCircle2, AlertTriangle } from "lucide-react";

function FeedbackPanelInner() {
  const rep_hint = useWorkoutStore((s) => s.quality.rep_hint);
  const form_issues = useWorkoutStore((s) => s.quality.form_issues);

  // Stabilize issue keys so AnimatePresence doesn't churn
  const issueKeyMap = useRef<Map<string, string>>(new Map());
  const stableKeys = form_issues.map((issue) => {
    if (!issueKeyMap.current.has(issue)) {
      issueKeyMap.current.set(issue, `issue-${issueKeyMap.current.size}-${Date.now()}`);
    }
    return issueKeyMap.current.get(issue)!;
  });

  return (
    <div
      style={{
        borderRadius: "16px",
        padding: "20px 24px",
        backgroundColor: "var(--bg-elevated)",
        border: "1px solid var(--border-subtle)",
        flex: 1,
        minHeight: "120px",
      }}
    >
      <p
        style={{
          fontSize: "11px",
          fontWeight: 600,
          textTransform: "uppercase",
          letterSpacing: "0.1em",
          marginBottom: "16px",
          color: "var(--text-secondary)",
        }}
      >
        Real-time Feedback
      </p>

      {/* Rep hint */}
      {rep_hint && (
        <div
          style={{
            display: "flex",
            alignItems: "center",
            gap: "10px",
            padding: "10px 14px",
            borderRadius: "10px",
            marginBottom: "14px",
            backgroundColor: "var(--accent-amber-15)",
            border: "1px solid rgba(240, 160, 32, 0.25)",
          }}
        >
          <AlertTriangle size={16} style={{ color: "var(--accent-amber)", flexShrink: 0 }} />
          <p
            style={{
              fontSize: "15px",
              fontWeight: 500,
              color: "var(--accent-amber)",
            }}
          >
            {rep_hint}
          </p>
        </div>
      )}

      {/* Form issues */}
      <AnimatePresence mode="popLayout">
        {form_issues.length > 0 ? (
          <div style={{ display: "flex", flexWrap: "wrap", gap: "8px" }}>
            {form_issues.slice(0, 3).map((issue, i) => (
              <motion.div
                key={stableKeys[i]}
                initial={{ opacity: 0, scale: 0.9 }}
                animate={{ opacity: 1, scale: 1 }}
                exit={{ opacity: 0, scale: 0.9 }}
                transition={{ duration: 0.15 }}
                style={{
                  display: "inline-flex",
                  alignItems: "center",
                  gap: "6px",
                  padding: "8px 14px",
                  borderRadius: "10px",
                  fontSize: "13px",
                  fontWeight: 500,
                  backgroundColor: "var(--accent-red-15)",
                  color: "var(--accent-red)",
                  border: "1px solid rgba(226, 75, 74, 0.3)",
                }}
              >
                • {issue}
              </motion.div>
            ))}
          </div>
        ) : (
          <motion.div
            key="good-form"
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            style={{
              display: "flex",
              alignItems: "center",
              gap: "10px",
              padding: "10px 14px",
              borderRadius: "10px",
              backgroundColor: "var(--accent-teal-15)",
              border: "1px solid rgba(29, 184, 133, 0.25)",
            }}
          >
            <CheckCircle2 size={18} style={{ color: "var(--accent-teal)" }} />
            <span
              style={{
                fontSize: "14px",
                fontWeight: 600,
                color: "var(--accent-teal)",
              }}
            >
              Great form — keep it up!
            </span>
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  );
}

export default memo(FeedbackPanelInner);
