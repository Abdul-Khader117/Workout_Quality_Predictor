"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { Activity, Settings, X } from "lucide-react";
import { useWorkoutStore } from "@/store/workoutStore";

interface TopbarProps {
  onEndSession?: () => void;
}

export default function Topbar({ onEndSession }: TopbarProps) {
  const pathname = usePathname();
  const isSessionActive = useWorkoutStore((s) => s.isSessionActive);
  const isLive = pathname === "/live";

  return (
    <header
      className="fixed top-0 left-0 right-0 z-50 h-14 flex items-center justify-between px-6"
      style={{
        backgroundColor: "var(--bg-surface)",
        borderBottom: "1px solid var(--border-subtle)",
        backdropFilter: "blur(12px)",
      }}
    >
      {/* Left: Logo */}
      <Link href="/" className="flex items-center gap-2 no-underline">
        <div
          className="w-8 h-8 rounded-lg flex items-center justify-center"
          style={{ background: "var(--accent-purple)" }}
        >
          <Activity size={18} color="#fff" strokeWidth={2.5} />
        </div>
        <span
          className="text-lg font-bold tracking-tight"
          style={{ color: "var(--text-primary)" }}
        >
          Rep<span style={{ color: "var(--accent-purple)" }}>AI</span>
        </span>
      </Link>

      {/* Center: Session active badge (live page only) */}
      {isLive && isSessionActive && (
        <div className="flex items-center gap-2">
          <span
            className="pulse-dot inline-block w-2.5 h-2.5 rounded-full"
            style={{ backgroundColor: "var(--accent-teal)" }}
          />
          <span
            className="text-xs font-semibold uppercase tracking-widest"
            style={{ color: "var(--accent-teal)" }}
          >
            Session Active
          </span>
        </div>
      )}

      {/* Right: Actions */}
      <div className="flex items-center gap-3">
        {isLive && isSessionActive && onEndSession && (
          <button
            onClick={onEndSession}
            className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-semibold uppercase tracking-wide transition-all duration-200 cursor-pointer"
            style={{
              border: "1px solid var(--accent-red)",
              color: "var(--accent-red)",
              background: "transparent",
            }}
            onMouseEnter={(e) => {
              e.currentTarget.style.background = "var(--accent-red-15)";
            }}
            onMouseLeave={(e) => {
              e.currentTarget.style.background = "transparent";
            }}
          >
            <X size={14} />
            End Session
          </button>
        )}
        <button
          className="p-2 rounded-lg transition-colors duration-200 cursor-pointer"
          style={{ color: "var(--text-secondary)" }}
          onMouseEnter={(e) => {
            e.currentTarget.style.color = "var(--text-primary)";
            e.currentTarget.style.background = "var(--bg-elevated)";
          }}
          onMouseLeave={(e) => {
            e.currentTarget.style.color = "var(--text-secondary)";
            e.currentTarget.style.background = "transparent";
          }}
        >
          <Settings size={18} />
        </button>
      </div>
    </header>
  );
}
