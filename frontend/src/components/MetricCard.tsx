import type { LucideIcon } from "lucide-react";

const SPARK_PATHS: Record<"up" | "wave" | "down", string> = {
  up: "M2 22 C12 20, 18 11, 28 14 C38 17, 45 6, 56 8 C63 9, 68 4, 74 2",
  wave: "M2 18 C12 22, 20 8, 30 12 C40 16, 48 20, 58 10 C64 5, 69 7, 74 4",
  down: "M2 8 C12 6, 22 15, 32 13 C42 11, 50 19, 60 16 C66 14, 70 10, 74 6",
};

export default function MetricCard({
  label,
  value,
  note,
  icon: Icon,
  tone = "green",
  spark = "up",
}: {
  label: string;
  value: string;
  note: string;
  icon: LucideIcon;
  tone?: "green" | "mint" | "amber" | "blue" | "violet" | "rose";
  spark?: "up" | "wave" | "down";
}) {
  const strokeColor =
    tone === "mint" ? "#22B573" : tone === "rose" ? "#FF5A1F" : tone === "amber" ? "#F59E0B" : "#FF6B35";

  return (
    <article className="metric-card">
      <div className="metric-card-top">
        <div className={`metric-icon ${tone}`}><Icon size={18} strokeWidth={1.9} /></div>
        <p className="metric-label">{label}</p>
      </div>
      <div className="metric-main-row">
        <strong className="metric-value">{value}</strong>
        <svg className="metric-sparkline" viewBox="0 0 76 26" fill="none" aria-hidden="true">
          <path
            d={SPARK_PATHS[spark]}
            stroke={strokeColor}
            strokeWidth="2"
            strokeLinecap="round"
            strokeLinejoin="round"
          />
        </svg>
      </div>
      <span className="metric-note">{note}</span>
    </article>
  );
}
