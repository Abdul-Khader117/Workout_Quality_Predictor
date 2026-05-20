"use client";

import { memo } from "react";
import { useWorkoutStore } from "@/store/workoutStore";

function BufferBarInner() {
  // Use a selector so this only re-renders when buffer values change
  const bufferFill = useWorkoutStore((s) => s.bufferFill);
  const bufferMax = useWorkoutStore((s) => s.bufferMax);
  const progress = bufferMax > 0 ? bufferFill / bufferMax : 0;
  const isFull = progress >= 1;

  return (
    <div className="flex flex-col items-center gap-1">
      <span
        className="text-[10px] font-semibold tracking-wide"
        style={{
          color: isFull ? "var(--accent-teal)" : "var(--accent-amber)",
        }}
      >
        Buffer: {bufferFill}/{bufferMax}
      </span>
      <div
        className="w-full h-1.5 rounded-full overflow-hidden"
        style={{ backgroundColor: "var(--border-subtle)" }}
      >
        <div
          className="h-full rounded-full"
          style={{
            width: `${Math.min(progress * 100, 100)}%`,
            backgroundColor: isFull
              ? "var(--accent-teal)"
              : "var(--accent-amber)",
            transition: "width 0.15s ease-out",
          }}
        />
      </div>
    </div>
  );
}

export default memo(BufferBarInner);
