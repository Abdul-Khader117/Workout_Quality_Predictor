"use client";

import { useEffect, useState } from "react";
import { useRouter } from "next/navigation";
import { motion } from "framer-motion";
import { Download, ArrowRight } from "lucide-react";
import Topbar from "@/components/shared/Topbar";
import HeroStats from "@/components/summary/HeroStats";
import FormChart from "@/components/summary/FormChart";
import ExerciseCard from "@/components/summary/ExerciseCard";
import RepTimeline from "@/components/summary/RepTimeline";
import { fetchSessionSummary, startSession } from "@/hooks/useSSE";
import { useWorkoutStore } from "@/store/workoutStore";
import type { SessionSummary } from "@/lib/types";

export default function SummaryPage() {
  const router = useRouter();
  const { setSessionActive } = useWorkoutStore();
  const [summary, setSummary] = useState<SessionSummary | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  useEffect(() => {
    const load = async () => {
      try {
        const data = await fetchSessionSummary();
        setSummary(data);
      } catch {
        setError("Failed to load session summary.");
      } finally {
        setLoading(false);
      }
    };
    load();
  }, []);

  const handleDownloadLog = () => {
    if (!summary) return;
    let text = `RepAI Workout Summary — ${summary.session_start}\n`;
    text += "=".repeat(60) + "\n\n";
    text += `Exercises: ${summary.exercises}\n`;
    text += `Total Reps: ${summary.total_reps}\n`;
    text += `Avg Quality: ${summary.avg_quality}/100\n`;
    text += `Accuracy: ${summary.accuracy}%\n\n`;
    text += "--- REP TIMELINE ---\n";
    summary.rep_timeline.forEach((r) => {
      text += `[${r.timestamp}] ${r.exercise} - Rep #${r.rep_number} | Score: ${r.score}\n`;
    });

    const blob = new Blob([text], { type: "text/plain" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `repai_workout_${Date.now()}.txt`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const handleNewSession = async () => {
    const ok = await startSession();
    if (ok) {
      setSessionActive(true);
      router.push("/live");
    }
  };

  return (
    <div className="min-h-screen" style={{ backgroundColor: "var(--bg-primary)" }}>
      <Topbar />

      <main className="pt-20 pb-12 px-4 md:px-6 max-w-[1100px] mx-auto">
        {/* Header */}
        <motion.div
          initial={{ opacity: 0, y: 20 }}
          animate={{ opacity: 1, y: 0 }}
          className="mb-8"
        >
          <h1
            className="text-3xl font-bold mb-1"
            style={{ color: "var(--text-primary)" }}
          >
            Workout Summary
          </h1>
          {summary?.session_start && (
            <p className="text-sm" style={{ color: "var(--text-muted)" }}>
              Session started at {summary.session_start}
            </p>
          )}
        </motion.div>

        {loading ? (
          /* Skeleton loader */
          <div className="space-y-6">
            <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
              {[...Array(4)].map((_, i) => (
                <div key={i} className="skeleton h-28 rounded-xl" />
              ))}
            </div>
            <div className="skeleton h-72 rounded-xl" />
            <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
              {[...Array(3)].map((_, i) => (
                <div key={i} className="skeleton h-64 rounded-xl" />
              ))}
            </div>
            <div className="skeleton h-80 rounded-xl" />
          </div>
        ) : error ? (
          <div
            className="text-center py-16 rounded-xl"
            style={{
              backgroundColor: "var(--bg-surface)",
              border: "1px solid var(--border-subtle)",
            }}
          >
            <p className="text-lg mb-2" style={{ color: "var(--accent-red)" }}>
              {error}
            </p>
            <p className="text-sm" style={{ color: "var(--text-muted)" }}>
              Make sure you completed a session first.
            </p>
          </div>
        ) : summary ? (
          <div className="space-y-6">
            {/* Section 1: Hero Stats */}
            <HeroStats summary={summary} />

            {/* Section 2: Form Over Time */}
            {summary.form_over_time.length > 0 && (
              <motion.div
                initial={{ opacity: 0, y: 20 }}
                animate={{ opacity: 1, y: 0 }}
                transition={{ delay: 0.4 }}
              >
                <FormChart data={summary.form_over_time} />
              </motion.div>
            )}

            {/* Section 3: Per-Exercise Cards */}
            {summary.exercise_summaries.length > 0 && (
              <div>
                <h3
                  className="text-sm font-semibold uppercase tracking-widest mb-4"
                  style={{ color: "var(--text-secondary)" }}
                >
                  Per-Exercise Breakdown
                </h3>
                <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
                  {summary.exercise_summaries.map((ex, i) => (
                    <ExerciseCard key={ex.name} exercise={ex} index={i} />
                  ))}
                </div>
              </div>
            )}

            {/* Section 4: Rep Timeline */}
            {summary.rep_timeline.length > 0 && (
              <motion.div
                initial={{ opacity: 0, y: 20 }}
                animate={{ opacity: 1, y: 0 }}
                transition={{ delay: 0.6 }}
              >
                <RepTimeline timeline={summary.rep_timeline} />
              </motion.div>
            )}

            {/* Section 5: Actions */}
            <motion.div
              initial={{ opacity: 0, y: 20 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ delay: 0.8 }}
              className="flex flex-wrap gap-3 pt-4"
            >
              <button
                onClick={handleDownloadLog}
                className="inline-flex items-center gap-2 px-5 py-2.5 rounded-xl text-sm font-semibold cursor-pointer transition-all"
                style={{
                  border: "1px solid var(--border-subtle)",
                  color: "var(--text-primary)",
                  backgroundColor: "transparent",
                }}
                onMouseEnter={(e) => {
                  e.currentTarget.style.backgroundColor = "var(--bg-elevated)";
                }}
                onMouseLeave={(e) => {
                  e.currentTarget.style.backgroundColor = "transparent";
                }}
              >
                <Download size={16} />
                Download Log (.txt)
              </button>

              <button
                onClick={handleNewSession}
                className="inline-flex items-center gap-2 px-5 py-2.5 rounded-xl text-sm font-semibold cursor-pointer transition-all"
                style={{
                  background:
                    "linear-gradient(135deg, var(--accent-purple), #5B4FCF)",
                  color: "#fff",
                  boxShadow: "0 4px 16px rgba(124, 111, 232, 0.3)",
                }}
                onMouseEnter={(e) => {
                  e.currentTarget.style.transform = "translateY(-1px)";
                  e.currentTarget.style.boxShadow =
                    "0 6px 24px rgba(124, 111, 232, 0.4)";
                }}
                onMouseLeave={(e) => {
                  e.currentTarget.style.transform = "translateY(0)";
                  e.currentTarget.style.boxShadow =
                    "0 4px 16px rgba(124, 111, 232, 0.3)";
                }}
              >
                <ArrowRight size={16} />
                Start New Session
              </button>
            </motion.div>
          </div>
        ) : null}
      </main>
    </div>
  );
}
