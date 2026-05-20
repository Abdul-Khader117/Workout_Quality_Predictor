"use client";

import { memo } from "react";
import { useWorkoutStore } from "@/store/workoutStore";
import { getVideoFeedUrl } from "@/hooks/useSSE";
import BufferBar from "./BufferBar";
import { Loader2 } from "lucide-react";
import InjuryOverlay from "./InjuryOverlay";

function VideoPanelInner() {
  // Individual selectors prevent re-renders when unrelated store fields change
  const fps = useWorkoutStore((s) => s.fps);
  const isConnected = useWorkoutStore((s) => s.isConnected);
  const isReconnecting = useWorkoutStore((s) => s.isReconnecting);
  const isSessionActive = useWorkoutStore((s) => s.isSessionActive);

  return (
    <div
      className="video-panel"
      style={{
        position: "relative",
        borderRadius: "16px",
        overflow: "hidden",
        flex: 1,
        backgroundColor: "var(--bg-elevated)",
        border: "1px solid var(--border-subtle)",
        minHeight: "420px",
      }}
    >
      {isSessionActive && isConnected ? (
        <>
          {/* MJPEG video stream */}
          {/* eslint-disable-next-line @next/next/no-img-element */}
          <img
            src={getVideoFeedUrl()}
            alt="Live workout feed"
            style={{
              width: "100%",
              height: "100%",
              objectFit: "cover",
              minHeight: "420px",
              display: "block",
            }}
          />

          {/* Visual Injury Overlay Layer */}
          <InjuryOverlay />

          {/* FPS Badge */}
          <div
            style={{
              position: "absolute",
              top: "16px",
              left: "16px",
              padding: "6px 12px",
              borderRadius: "8px",
              fontSize: "12px",
              fontFamily: "monospace",
              fontWeight: 600,
              backgroundColor: "rgba(17, 17, 24, 0.85)",
              color: "var(--accent-teal)",
              backdropFilter: "blur(4px)",
            }}
          >
            FPS: {fps.toFixed(1)}
          </div>

          {/* Buffer Bar */}
          <div
            style={{
              position: "absolute",
              top: "16px",
              left: "50%",
              transform: "translateX(-50%)",
              width: "200px",
            }}
          >
            <BufferBar />
          </div>

          {/* Bottom hint */}
          <div
            style={{
              position: "absolute",
              bottom: "16px",
              left: "16px",
              fontSize: "10px",
              padding: "4px 10px",
              borderRadius: "6px",
              color: "var(--text-muted)",
              backgroundColor: "rgba(17, 17, 24, 0.7)",
            }}
          >
            Press Q in terminal to stop
          </div>
        </>
      ) : (
        <div
          style={{
            display: "flex",
            flexDirection: "column",
            alignItems: "center",
            justifyContent: "center",
            height: "100%",
            gap: "16px",
            minHeight: "420px",
          }}
        >
          {isReconnecting ? (
            <>
              <Loader2
                size={40}
                className="animate-spin"
                style={{ color: "var(--accent-amber)" }}
              />
              <p
                style={{
                  fontSize: "14px",
                  color: "var(--text-secondary)",
                }}
              >
                Reconnecting to camera feed...
              </p>
            </>
          ) : (
            <>
              <div
                style={{
                  width: "80px",
                  height: "80px",
                  borderRadius: "16px",
                  display: "flex",
                  alignItems: "center",
                  justifyContent: "center",
                  backgroundColor: "var(--bg-surface)",
                }}
              >
                <svg
                  width="40"
                  height="40"
                  viewBox="0 0 24 24"
                  fill="none"
                  stroke="var(--text-muted)"
                  strokeWidth="1.5"
                >
                  <path d="M23 19a2 2 0 0 1-2 2H3a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h4l2-3h6l2 3h4a2 2 0 0 1 2 2z" />
                  <circle cx="12" cy="13" r="4" />
                </svg>
              </div>
              <p
                style={{
                  fontSize: "14px",
                  fontWeight: 500,
                  color: "var(--text-secondary)",
                }}
              >
                {isSessionActive
                  ? "Waiting for camera feed..."
                  : "Start a session to see your workout"}
              </p>
            </>
          )}
        </div>
      )}

      {/* Reconnecting overlay */}
      {isReconnecting && isSessionActive && (
        <div
          style={{
            position: "absolute",
            inset: 0,
            display: "flex",
            alignItems: "center",
            justifyContent: "center",
            borderRadius: "16px",
            backgroundColor: "rgba(10, 10, 15, 0.8)",
          }}
        >
          <div
            style={{
              display: "flex",
              flexDirection: "column",
              alignItems: "center",
              gap: "12px",
            }}
          >
            <Loader2
              size={36}
              className="animate-spin"
              style={{ color: "var(--accent-amber)" }}
            />
            <p
              style={{
                fontSize: "14px",
                fontWeight: 500,
                color: "var(--accent-amber)",
              }}
            >
              Reconnecting...
            </p>
          </div>
        </div>
      )}
    </div>
  );
}

export default memo(VideoPanelInner);
