"use client";

import { useState } from "react";
import { useRouter } from "next/navigation";
import { motion } from "framer-motion";
import { Camera, Zap, BarChart3, Shield, ChevronRight, UploadCloud } from "lucide-react";
import Topbar from "@/components/shared/Topbar";
import { useWorkoutStore } from "@/store/workoutStore";
import { startSession } from "@/hooks/useSSE";

export default function HomePage() {
  const router = useRouter();
  const setSessionActive = useWorkoutStore((s) => s.setSessionActive);
  const [isConnecting, setIsConnecting] = useState(false);
  const [error, setError] = useState("");

  const handleStart = async () => {
    setIsConnecting(true);
    setError("");
    try {
      const ok = await startSession();
      if (ok) {
        setSessionActive(true);
        router.push("/live");
      } else {
        setError("Failed to start session. Is the backend running?");
      }
    } catch {
      setError("Cannot connect to the API server. Make sure it's running on port 8000.");
    } finally {
      setIsConnecting(false);
    }
  };

  const features = [
    {
      icon: <Camera size={24} />,
      title: "Live Pose Tracking",
      desc: "MediaPipe-powered pose estimation at 30+ FPS",
    },
    {
      icon: <Zap size={24} />,
      title: "AI Exercise Classification",
      desc: "BiLSTM model classifies exercises in real-time",
    },
    {
      icon: <BarChart3 size={24} />,
      title: "Form Scoring",
      desc: "Biomechanical heuristics score your form 0-100",
    },
    {
      icon: <Shield size={24} />,
      title: "Rep Counting",
      desc: "Hysteresis-based state machine counts every rep",
    },
  ];

  return (
    <div className="min-h-screen" style={{ backgroundColor: "var(--bg-primary)" }}>
      <Topbar />

      <main className="pt-14 flex flex-col items-center justify-center min-h-screen px-6">
        {/* Hero section */}
        <motion.div
          initial={{ opacity: 0, y: 30 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.6 }}
          className="text-center max-w-2xl mx-auto"
        >
          {/* Glowing orb behind title */}
          <div className="relative inline-block mb-6">
            <div
              className="absolute -inset-8 rounded-full blur-3xl opacity-30"
              style={{
                background:
                  "radial-gradient(circle, var(--accent-purple) 0%, transparent 70%)",
              }}
            />
            <div
              className="relative w-20 h-20 rounded-2xl flex items-center justify-center mx-auto"
              style={{
                background:
                  "linear-gradient(135deg, var(--accent-purple), #5B4FCF)",
                boxShadow: "0 8px 32px rgba(124, 111, 232, 0.3)",
              }}
            >
              <Zap size={36} color="#fff" />
            </div>
          </div>

          <h1
            className="text-5xl md:text-6xl font-extrabold tracking-tight mb-4"
            style={{ color: "var(--text-primary)" }}
          >
            Your AI
            <br />
            <span
              style={{
                background:
                  "linear-gradient(135deg, var(--accent-purple), var(--accent-teal))",
                WebkitBackgroundClip: "text",
                WebkitTextFillColor: "transparent",
              }}
            >
              Workout Coach
            </span>
          </h1>

          <p
            className="text-lg mb-8 max-w-md mx-auto leading-relaxed"
            style={{ color: "var(--text-secondary)" }}
          >
            Real-time exercise classification, rep counting, and form analysis
            powered by deep learning.
          </p>

          <div className="flex flex-col sm:flex-row items-center justify-center gap-4">
            <button
              onClick={handleStart}
              disabled={isConnecting}
              className="inline-flex items-center justify-center gap-2 px-8 py-3.5 rounded-xl text-base font-semibold transition-all duration-300 cursor-pointer disabled:opacity-50 w-full sm:w-auto"
              style={{
                background:
                  "linear-gradient(135deg, var(--accent-purple), #5B4FCF)",
                color: "#fff",
                boxShadow: "0 4px 24px rgba(124, 111, 232, 0.4)",
              }}
              onMouseEnter={(e) => {
                if (!isConnecting) {
                  e.currentTarget.style.boxShadow =
                    "0 8px 32px rgba(124, 111, 232, 0.5)";
                  e.currentTarget.style.transform = "translateY(-2px)";
                }
              }}
              onMouseLeave={(e) => {
                e.currentTarget.style.boxShadow =
                  "0 4px 24px rgba(124, 111, 232, 0.4)";
                e.currentTarget.style.transform = "translateY(0)";
              }}
            >
              {isConnecting ? (
                <>
                  <div className="w-5 h-5 border-2 border-white/30 border-t-white rounded-full animate-spin" />
                  Connecting Camera...
                </>
              ) : (
                <>
                  <Camera size={20} />
                  Start Workout Session
                  <ChevronRight size={18} />
                </>
              )}
            </button>

            <button
              onClick={() => router.push("/upload")}
              className="inline-flex items-center justify-center gap-2 px-8 py-3.5 rounded-xl text-base font-semibold transition-all duration-300 cursor-pointer w-full sm:w-auto"
              style={{
                backgroundColor: "var(--bg-elevated)",
                color: "var(--text-primary)",
                border: "1px solid var(--border-subtle)",
              }}
              onMouseEnter={(e) => {
                e.currentTarget.style.borderColor = "var(--text-secondary)";
                e.currentTarget.style.transform = "translateY(-2px)";
              }}
              onMouseLeave={(e) => {
                e.currentTarget.style.borderColor = "var(--border-subtle)";
                e.currentTarget.style.transform = "translateY(0)";
              }}
            >
              <UploadCloud size={20} />
              Analyze Recorded Video
            </button>
          </div>

          {error && (
            <motion.p
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              className="mt-4 text-sm px-4 py-2 rounded-lg inline-block"
              style={{
                color: "var(--accent-red)",
                backgroundColor: "var(--accent-red-15)",
              }}
            >
              {error}
            </motion.p>
          )}
        </motion.div>

        {/* Feature grid */}
        <motion.div
          initial={{ opacity: 0, y: 40 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ delay: 0.3, duration: 0.6 }}
          className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4 mt-16 max-w-5xl w-full"
        >
          {features.map((feat, i) => (
            <motion.div
              key={feat.title}
              initial={{ opacity: 0, y: 20 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ delay: 0.4 + i * 0.1 }}
              className="rounded-xl p-5 card-glow"
              style={{
                backgroundColor: "var(--bg-surface)",
                border: "1px solid var(--border-subtle)",
              }}
            >
              <div
                className="w-10 h-10 rounded-lg flex items-center justify-center mb-3"
                style={{
                  backgroundColor: "var(--accent-purple-15)",
                  color: "var(--accent-purple)",
                }}
              >
                {feat.icon}
              </div>
              <h3
                className="text-sm font-semibold mb-1"
                style={{ color: "var(--text-primary)" }}
              >
                {feat.title}
              </h3>
              <p className="text-xs leading-relaxed" style={{ color: "var(--text-muted)" }}>
                {feat.desc}
              </p>
            </motion.div>
          ))}
        </motion.div>

        {/* Footer hint */}
        <p
          className="mt-12 mb-8 text-xs"
          style={{ color: "var(--text-muted)" }}
        >
          Ensure the FastAPI backend is running on{" "}
          <code
            className="px-1.5 py-0.5 rounded text-xs"
            style={{
              backgroundColor: "var(--bg-elevated)",
              color: "var(--text-secondary)",
            }}
          >
            localhost:8000
          </code>
        </p>
      </main>
    </div>
  );
}
