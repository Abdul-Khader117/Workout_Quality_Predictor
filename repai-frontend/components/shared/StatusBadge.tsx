"use client";

interface StatusBadgeProps {
  state: "confident" | "medium" | "low" | "unsure" | "buffering";
  confidence: number;
}

const stateConfig = {
  confident: { color: "var(--accent-teal)", label: "High Confidence" },
  medium: { color: "var(--accent-amber)", label: "Medium Confidence" },
  low: { color: "var(--accent-red)", label: "Low Confidence" },
  unsure: { color: "var(--accent-red)", label: "Unsure" },
  buffering: { color: "var(--text-muted)", label: "Buffering" },
};

export default function StatusBadge({ state, confidence }: StatusBadgeProps) {
  const config = stateConfig[state] || stateConfig.buffering;

  return (
    <div className="flex items-center gap-2 mt-1">
      <span
        className="inline-block w-2 h-2 rounded-full"
        style={{ backgroundColor: config.color }}
      />
      <span
        className="text-sm font-medium tabular-nums"
        style={{ color: config.color }}
      >
        {Math.round(confidence * 100)}% — {config.label}
      </span>
    </div>
  );
}
