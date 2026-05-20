"use client";

import { useEffect, useRef } from "react";
import { useWorkoutStore } from "@/store/workoutStore";

export default function InjuryOverlay() {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const dangerLandmarks = useWorkoutStore((s) => s.quality.danger_landmarks);
  const isSessionActive = useWorkoutStore((s) => s.isSessionActive);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;

    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    // Clear canvas
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    if (!isSessionActive || !dangerLandmarks || dangerLandmarks.length === 0) return;

    // Draw red patches
    dangerLandmarks.forEach(([x, y]) => {
      const scaledX = x * canvas.width;
      const scaledY = y * canvas.height;

      // Draw a translucent red circle
      ctx.beginPath();
      // Use a gradient for a professional "glowing" look
      const gradient = ctx.createRadialGradient(scaledX, scaledY, 5, scaledX, scaledY, 35);
      gradient.addColorStop(0, "rgba(255, 50, 50, 0.8)");
      gradient.addColorStop(1, "rgba(255, 50, 50, 0)");
      
      ctx.fillStyle = gradient;
      ctx.arc(scaledX, scaledY, 35, 0, 2 * Math.PI);
      ctx.fill();

      // Inner tighter circle for precision
      ctx.beginPath();
      ctx.arc(scaledX, scaledY, 12, 0, 2 * Math.PI);
      ctx.fillStyle = "rgba(255, 0, 0, 0.6)";
      ctx.fill();
      
      // Pulse effect (optional detail - using a fixed size for now)
      ctx.strokeStyle = "rgba(255, 255, 255, 0.4)";
      ctx.lineWidth = 2;
      ctx.stroke();
    });
  }, [dangerLandmarks, isSessionActive]);

  // Handle resizing
  useEffect(() => {
    const updateSize = () => {
      const canvas = canvasRef.current;
      const parent = canvas?.parentElement;
      if (canvas && parent) {
        canvas.width = parent.clientWidth;
        canvas.height = parent.clientHeight;
      }
    };

    window.addEventListener("resize", updateSize);
    updateSize();

    return () => window.removeEventListener("resize", updateSize);
  }, []);

  return (
    <canvas
      ref={canvasRef}
      style={{
        position: "absolute",
        top: 0,
        left: 0,
        width: "100%",
        height: "100%",
        pointerEvents: "none",
        zIndex: 10,
      }}
    />
  );
}
