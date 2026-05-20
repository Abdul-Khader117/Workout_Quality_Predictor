"use client";

import MetricCard from "@/components/shared/MetricCard";
import type { SessionSummary } from "@/lib/types";

interface HeroStatsProps {
  summary: SessionSummary;
}

export default function HeroStats({ summary }: HeroStatsProps) {
  const cards = [
    { label: "Exercises", value: summary.exercises },
    { label: "Total Reps", value: summary.total_reps },
    { label: "Avg Quality", value: `${summary.avg_quality} / 100` },
    { label: "Accuracy", value: `${summary.accuracy}%` },
  ];

  return (
    <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
      {cards.map((card, i) => (
        <MetricCard key={card.label} label={card.label} value={card.value} index={i} />
      ))}
    </div>
  );
}
