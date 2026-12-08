import { CheckCircle2, LoaderCircle, Sparkles, XCircle } from "lucide-react";
import type { AutoMLJobStatus } from "../services/universalApi";

export default function AutoMLProgressBanner({
  job,
  onCancel,
}: {
  job: AutoMLJobStatus | null;
  onCancel?: () => void;
}) {
  if (!job) return null;
  const isRunning = job.status === "queued" || job.status === "running";
  const isCompleted = job.status === "completed";
  const isCancelled = job.status === "cancelled";
  const isFailed = job.status === "failed";
  if (!isRunning && !isCancelled && !isFailed && !isCompleted) return null;

  const percent = job.progress?.percent ?? (isCompleted ? 100 : 0);
  const steps = job.progress?.steps ?? [];
  const modelStatuses = Object.entries(job.progress?.model_statuses ?? {});

  return (
    <section
      className={`panel automl-progress-banner ${isFailed ? "is-failed" : isCancelled ? "is-cancelled" : isCompleted ? "is-completed" : "is-running"}`}
      role="status"
    >
      <div className="automl-progress-head">
        <div className="automl-progress-title">
          {isRunning ? <LoaderCircle size={17} className="spin" /> : isCompleted ? <CheckCircle2 size={17} /> : <XCircle size={17} />}
          <div>
            <strong>
              One-Click AutoML · {job.run_id} · {job.status.toUpperCase()}
            </strong>
            <p>{job.error_message || job.progress?.message || "Executing automated dataset pipeline…"}</p>
          </div>
        </div>
        <div className="automl-progress-actions">
          <span className="best-pill">{percent}%</span>
          {isRunning && onCancel && (
            <button type="button" className="button button-outline btn-sm" onClick={onCancel}>
              Cancel Run
            </button>
          )}
        </div>
      </div>

      <div className="automl-progress-track">
        <div className="automl-progress-fill" style={{ width: `${percent}%` }} />
      </div>

      {steps.length > 0 && (
        <div className="automl-step-grid">
          {steps.map((step) => (
            <span key={step.id} className={`automl-step-pill status-${step.status}`}>
              <Sparkles size={11} /> {step.label}
            </span>
          ))}
        </div>
      )}

      {modelStatuses.length > 0 && (
        <div className="automl-model-status-row">
          {modelStatuses.map(([algo, st]) => (
            <span key={algo} className={`automl-model-chip status-${st}`}>
              {algo}: <strong>{st}</strong>
            </span>
          ))}
        </div>
      )}
    </section>
  );
}
