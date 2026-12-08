import { CheckCircle2, Clock3, LoaderCircle, XCircle } from "lucide-react";
import { useEffect, useState } from "react";
import { useWorkspace } from "../context/WorkspaceContext";
import type { AutoMLJobStatus } from "../services/universalApi";

const FRIENDLY_STAGES = [
  { id: "check", label: "Checking your data", backendIds: ["dataset_validation", "data_profiling", "task_detection"] },
  { id: "prepare", label: "Preparing your data", backendIds: ["algorithm_selection", "preprocessing"] },
  { id: "train", label: "Training models", backendIds: ["model_training"] },
  { id: "compare", label: "Comparing results", backendIds: ["evaluation_comparison", "explainability_generation"] },
  { id: "ready", label: "Preparing your dashboard", backendIds: ["dashboard_ready"] },
];

export function mapFriendlyStages(job: AutoMLJobStatus) {
  const backendSteps = job.progress?.steps ?? [];
  const stepMap = new Map(backendSteps.map((s) => [s.id, s.status]));
  return FRIENDLY_STAGES.map((stage) => {
    const statuses = stage.backendIds.map((id) => stepMap.get(id) ?? "pending");
    let status: "pending" | "in_progress" | "completed" = "pending";
    if (job.status === "completed" || statuses.every((s) => s === "completed")) status = "completed";
    else if (statuses.some((s) => s === "in_progress" || s === "completed")) status = "in_progress";
    return { id: stage.id, label: stage.label, status };
  });
}

export default function AutoMLProgressBanner({
  job,
  onCancel,
}: {
  job: AutoMLJobStatus | null;
  onCancel?: () => void;
}) {
  const { jobStartedAt } = useWorkspace();
  const [now, setNow] = useState(() => Date.now());

  const isRunning = job?.status === "queued" || job?.status === "running";
  useEffect(() => {
    if (!isRunning) return;
    const timer = window.setInterval(() => setNow(Date.now()), 1000);
    return () => window.clearInterval(timer);
  }, [isRunning]);

  if (!job) return null;
  const isCompleted = job.status === "completed";
  const isCancelled = job.status === "cancelled";
  const isFailed = job.status === "failed";
  if (!isRunning && !isCancelled && !isFailed && !isCompleted) return null;

  const percent = job.progress?.percent ?? (isCompleted ? 100 : 0);
  const stages = mapFriendlyStages(job);
  const modelStatuses = Object.entries(job.progress?.model_statuses ?? {});

  let etaText: string | null = null;
  if (isRunning && jobStartedAt && percent >= 12 && percent < 98) {
    const elapsedSec = Math.max(1, (now - jobStartedAt) / 1000);
    if (elapsedSec >= 3) {
      const estRemaining = Math.max(1, Math.round((elapsedSec / percent) * (100 - percent)));
      etaText = `~${estRemaining}s remaining`;
    }
  }

  return (
    <section
      className={`panel automl-progress-banner ${isFailed ? "is-failed" : isCancelled ? "is-cancelled" : isCompleted ? "is-completed" : ""}`}
      role="status"
    >
      <div className="automl-progress-head">
        <div className="automl-progress-title">
          {isRunning ? <LoaderCircle size={18} className="spin" color="#FF6B35" /> : isCompleted ? <CheckCircle2 size={18} color="#1B9C63" /> : <XCircle size={18} color="#D6453A" />}
          <div>
            <strong>
              {isRunning
                ? "Training your models…"
                : isCompleted
                  ? `Ready — Best model selected: ${job.selected_model ?? "complete"}`
                  : isCancelled
                    ? "Training cancelled"
                    : "Training could not complete"}
            </strong>
            <p style={{ margin: "2px 0 0", fontSize: 13, color: "#5A606B" }}>
              {job.error_message || job.progress?.message || "Working through your dataset automatically."}
            </p>
          </div>
        </div>
        <div className="table-actions-row">
          {etaText && (
            <span className="pill pill-neutral"><Clock3 size={12} /> {etaText}</span>
          )}
          <span className={`pill ${isCompleted ? "pill-green" : isFailed ? "pill-red" : ""}`}>{percent}%</span>
          {isRunning && onCancel && (
            <button type="button" className="button button-outline btn-sm" onClick={onCancel}>
              Cancel
            </button>
          )}
        </div>
      </div>

      <div className="automl-progress-track">
        <div className="automl-progress-fill" style={{ width: `${percent}%` }} />
      </div>

      <div className="automl-step-grid">
        {stages.map((step) => (
          <span key={step.id} className={`automl-step-pill status-${step.status}`}>
            {step.label}
          </span>
        ))}
      </div>

      {modelStatuses.length > 0 && (
        <div className="automl-model-status-row">
          {modelStatuses.map(([algo, st]) => (
            <span key={algo} className={`automl-model-chip status-${st}`}>
              {algo.replaceAll("_", " ")}: <strong>{st}</strong>
            </span>
          ))}
        </div>
      )}
    </section>
  );
}
