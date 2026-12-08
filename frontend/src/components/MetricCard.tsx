import type { LucideIcon } from "lucide-react";

export default function MetricCard({
  label,
  value,
  note,
  icon: Icon,
  tone = "rose",
}: {
  label: string;
  value: string;
  note?: string;
  icon: LucideIcon;
  tone?: "green" | "mint" | "amber" | "blue" | "violet" | "rose";
  spark?: "up" | "wave" | "down";
}) {
  return (
    <article className="metric-card">
      <div className={`metric-icon ${tone}`}><Icon size={18} strokeWidth={1.9} /></div>
      <div className="metric-copy">
        <p className="metric-label">{label}</p>
        <strong className="metric-value">{value}</strong>
        {note && <span className="metric-note">{note}</span>}
      </div>
    </article>
  );
}
