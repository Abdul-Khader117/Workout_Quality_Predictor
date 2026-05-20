"use client";

import { useState, useCallback } from "react";
import { useRouter } from "next/navigation";
import Topbar from "@/components/shared/Topbar";
import VideoPanel from "@/components/live/VideoPanel";
import ExerciseChip from "@/components/live/ExerciseChip";
import RepCounter from "@/components/live/RepCounter";
import FormScoreBar from "@/components/live/FormScoreBar";
import FeedbackPanel from "@/components/live/FeedbackPanel";
import { useSSE, endSession } from "@/hooks/useSSE";
import { useWorkoutStore } from "@/store/workoutStore";

export default function LivePage() {
  const router = useRouter();
  const setSessionActive = useWorkoutStore((s) => s.setSessionActive);
  const [showEndModal, setShowEndModal] = useState(false);

  // Connect SSE
  useSSE();

  const handleEndSession = useCallback(async () => {
    await endSession();
    setSessionActive(false);
    router.push("/summary");
  }, [setSessionActive, router]);

  return (
    <div className="min-h-screen" style={{ backgroundColor: "var(--bg-primary)" }}>
      <Topbar onEndSession={() => setShowEndModal(true)} />

      <main className="pt-16 pb-6 px-4 md:px-6 lg:px-8">
        <div className="flex flex-col lg:flex-row gap-4 h-[calc(100vh-5rem)]">
          {/* LEFT COLUMN: Video */}
          <div className="flex-1 lg:flex-[5] flex">
            <VideoPanel />
          </div>

          {/* RIGHT COLUMN: Quality & Feedback */}
          <div
            className="flex-1 lg:flex-[5] flex flex-col gap-4 rounded-2xl p-6 overflow-y-auto"
            style={{
              backgroundColor: "var(--bg-surface)",
              border: "1px solid var(--border-subtle)",
            }}
          >
            {/* Section 1: Exercise Prediction */}
            <ExerciseChip />

            {/* Section 2: Reps + Form Score */}
            <div className="grid grid-cols-2 gap-6">
              <RepCounter />
              <FormScoreBar />
            </div>

            {/* Section 3: Real-time Feedback */}
            <FeedbackPanel />
          </div>
        </div>
      </main>

      {/* End Session Confirmation Modal */}
      {showEndModal && (
        <div
          className="fixed inset-0 z-[100] flex items-center justify-center"
          style={{ backgroundColor: "rgba(10, 10, 15, 0.85)" }}
        >
          <div
            className="rounded-2xl p-8 max-w-sm w-full mx-4 text-center"
            style={{
              backgroundColor: "var(--bg-surface)",
              border: "1px solid var(--border-subtle)",
              boxShadow: "0 24px 48px rgba(0,0,0,0.5)",
            }}
          >
            <h2
              className="text-xl font-bold mb-2"
              style={{ color: "var(--text-primary)" }}
            >
              End Session?
            </h2>
            <p
              className="text-sm mb-6"
              style={{ color: "var(--text-secondary)" }}
            >
              This will stop the workout and take you to the summary page.
            </p>
            <div className="flex gap-3 justify-center">
              <button
                onClick={() => setShowEndModal(false)}
                className="px-5 py-2.5 rounded-lg text-sm font-semibold cursor-pointer transition-colors"
                style={{
                  backgroundColor: "var(--bg-elevated)",
                  color: "var(--text-primary)",
                  border: "1px solid var(--border-subtle)",
                }}
              >
                Cancel
              </button>
              <button
                onClick={handleEndSession}
                className="px-5 py-2.5 rounded-lg text-sm font-semibold cursor-pointer transition-colors"
                style={{
                  backgroundColor: "var(--accent-red)",
                  color: "#fff",
                }}
              >
                End Session
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
