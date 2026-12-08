import { Check, CheckCircle2, Database, LoaderCircle, Play, XCircle } from "lucide-react";
import { Link } from "react-router-dom";
import { mapFriendlyStages } from "../components/AutoMLProgressBanner";
import PageHeading from "../components/PageHeading";
import { useWorkspace } from "../context/WorkspaceContext";

export default function TrainingProgress() {
  const { isDefaultWorkspace, activeDetail, activeJob, startOneClickAutoML, cancelActiveJob } = useWorkspace();

  if (isDefaultWorkspace) {
    return (
      <div className="page-stack">
        <PageHeading
          title="Training in progress"
          description="Your built-in demo dataset already has trained models ready."
        />
        <div className="empty-panel">
          <div className="empty-icon"><Database size={22} /></div>
          <h2 style={{ margin: 0 }}>Demo dataset ready</h2>
          <p style={{ margin: 0, color: "#626872" }}>Upload a file in Add Data to track live model training here.</p>
          <div className="table-actions-row">
            <Link className="button button-primary" to="/add-data">Add Data</Link>
            <Link className="button button-outline" to="/models">Open Models</Link>
          </div>
        </div>
      </div>
    );
  }

  if (!activeJob) {
    return (
      <div className="page-stack">
        <PageHeading
          title="Training in progress"
          description="We're analysing your data and training the best models."
        />
        <div className="empty-panel">
          <div className="empty-icon"><Play size={22} /></div>
          <h2 style={{ margin: 0 }}>Ready to train</h2>
          <p style={{ margin: 0, color: "#626872" }}>Start training on {activeDetail?.dataset.name ?? "your dataset"} to see live stage updates.</p>
          <button type="button" className="button button-primary" onClick={() => void startOneClickAutoML()}>
            <Play size={15} /> Start training
          </button>
        </div>
      </div>
    );
  }

  const isRunning = activeJob.status === "queued" || activeJob.status === "running";
  const isCompleted = activeJob.status === "completed";
  const isCancelled = activeJob.status === "cancelled";
  const isFailed = activeJob.status === "failed";
  const percent = activeJob.progress?.percent ?? (isCompleted ? 100 : 0);
  const stages = mapFriendlyStages(activeJob);

  const stageTitle = isRunning
    ? (stages.find((s) => s.status === "in_progress")?.label ?? "Training models...")
    : isCompleted
      ? "All done!"
      : isCancelled
        ? "Training cancelled"
        : "Training failed";

  return (
    <div className="page-stack">
      <PageHeading
        title="Training in progress"
        description="We're analysing your data and training the best models."
      />

      <section className="panel progress-hero">
        <div className="progress-ring-group">
          <div className="progress-circle">{percent}%</div>
          <div>
            <strong style={{ display: "block", fontSize: 16 }}>
              {stageTitle}
            </strong>
            <span style={{ fontSize: 13, color: "#626872" }}>
              {activeJob.error_message || activeJob.progress?.message || (isRunning ? "This may take a few moments." : "Finished.")}
            </span>
          </div>
        </div>

        <div className="table-actions-row">
          {isRunning && (
            <button type="button" className="button button-outline" onClick={() => void cancelActiveJob()}>
              Cancel
            </button>
          )}
          {isCompleted && (
            <Link className="button button-primary" to="/">
              <CheckCircle2 size={15} /> View results
            </Link>
          )}
          {(isCancelled || isFailed) && (
            <button type="button" className="button button-primary" onClick={() => void startOneClickAutoML()}>
              Retry training
            </button>
          )}
        </div>
      </section>

      <section className="panel">
        <div className="check-list">
          {stages.map((st, idx) => (
            <div key={st.id} className={`stage-row${st.status === "in_progress" ? " is-active" : ""}`}>
              <div style={{ flex: 1 }}>
                <div className="stage-row-left">
                  {st.status === "completed" ? (
                    <span className="check-badge"><Check size={12} /></span>
                  ) : st.status === "in_progress" ? (
                    <LoaderCircle size={17} className="spin" color="#FF6B35" />
                  ) : isFailed || isCancelled ? (
                    <XCircle size={17} color="#8E95A0" />
                  ) : (
                    <span className="step-num" style={{ background: "#EFE8DF", color: "#8E95A0", width: 20, height: 20, fontSize: 11 }}>{idx + 1}</span>
                  )}
                  <div>
                    <strong style={{ fontSize: 13 }}>{idx + 1}. {st.label}</strong>
                    {st.status === "in_progress" && activeJob.progress?.message && (
                      <div style={{ fontSize: 12, color: "#626872" }}>{activeJob.progress.message}</div>
                    )}
                  </div>
                </div>
                {st.status === "in_progress" && (
                  <div className="stage-bar">
                    <div style={{ width: `${percent}%` }} />
                  </div>
                )}
              </div>
            </div>
          ))}
        </div>
      </section>
    </div>
  );
}
