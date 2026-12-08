import { useEffect, useState } from "react";
import { CheckCircle2, Clock3, History, Play, ShieldAlert, XCircle } from "lucide-react";
import { Link, useNavigate } from "react-router-dom";
import AutoMLProgressBanner from "../components/AutoMLProgressBanner";
import PageHeading from "../components/PageHeading";
import { useWorkspace } from "../context/WorkspaceContext";
import { api, type ModelsResponse } from "../services/api";

export default function TrainingHistory() {
  const navigate = useNavigate();
  const { isDefaultWorkspace, activeDetail, activeJob, runs, startOneClickAutoML, cancelActiveJob } = useWorkspace();
  const [defaultModels, setDefaultModels] = useState<ModelsResponse | null>(null);

  useEffect(() => {
    if (!isDefaultWorkspace) return;
    api.models().then(setDefaultModels).catch(() => {});
  }, [isDefaultWorkspace]);

  if (isDefaultWorkspace) {
    return (
      <div className="page-stack">
        <PageHeading
          eyebrow="MORE TOOLS · TRAINING HISTORY"
          title="Training History"
          description="Chronological run details for the built-in Demo Data workspace. Switch to an uploaded dataset to view multi-run job logs."
          action={<Link className="button button-primary" to="/models"><Play size={15} /> Open Models</Link>}
        />
        <article className="panel table-panel">
          <div className="panel-heading">
            <div>
              <h2>Saved Demo Models</h2>
              <p>Persisted classifiers on backend/artifacts</p>
            </div>
            <History size={18} color="#8A909B" />
          </div>
          {defaultModels?.trained ? (
            <div className="table-scroll">
              <table>
                <thead>
                  <tr><th>Model</th><th>Status</th><th>Last Trained</th><th>PR-AUC</th><th>F1 Score</th></tr>
                </thead>
                <tbody>
                  {defaultModels.models.map((m) => (
                    <tr key={m.name} className={m.name === defaultModels.selected_model ? "active-dataset-row" : ""}>
                      <td><strong>{m.name}</strong> {m.name === defaultModels.selected_model && <span className="pill pill-green">Best Model</span>}</td>
                      <td>Ready</td>
                      <td>{defaultModels.trained_at ? new Date(defaultModels.trained_at).toLocaleString() : "—"}</td>
                      <td>{m.metrics.pr_auc.toFixed(4)}</td>
                      <td>{m.metrics.f1_score.toFixed(4)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : (
            <div style={{ padding: 24, textAlign: "center", color: "#8A909B" }}>
              No trained models found yet. Open Models to train.
            </div>
          )}
        </article>
      </div>
    );
  }

  async function startNew() {
    const job = await startOneClickAutoML();
    if (job) navigate("/training-progress");
  }

  return (
    <div className="page-stack">
      <PageHeading
        eyebrow={`MORE TOOLS · TRAINING HISTORY · ${activeDetail?.dataset.name ?? ""}`}
        title="Training History"
        description="Record of all completed, running, cancelled, and failed training runs for your dataset."
        action={
          <button
            type="button"
            className="button button-primary"
            disabled={activeJob?.status === "queued" || activeJob?.status === "running"}
            onClick={() => void startNew()}
          >
            <Play size={15} /> Train Models
          </button>
        }
      />

      <AutoMLProgressBanner job={activeJob} onCancel={cancelActiveJob} />

      <article className="panel table-panel">
        <div className="panel-heading">
          <div>
            <h2>All Runs ({runs.length})</h2>
            <p>Active working run: <code>{activeDetail?.dataset.active_run_id ?? "none"}</code></p>
          </div>
        </div>
        {runs.length === 0 ? (
          <div style={{ padding: 24, textAlign: "center", color: "#8A909B" }}>
            No training runs recorded for this dataset yet.
          </div>
        ) : (
          <div className="table-scroll">
            <table>
              <thead>
                <tr><th>Run ID</th><th>Status</th><th>Task &amp; Target</th><th>Best Model</th><th>Results</th><th>Date</th></tr>
              </thead>
              <tbody>
                {runs.map((run) => (
                  <tr key={run.run_id} className={run.is_active ? "active-dataset-row" : ""}>
                    <td>
                      <code>{run.run_id}</code>
                      {run.is_active && <span className="pill pill-green" style={{ marginLeft: 6 }}>Active</span>}
                    </td>
                    <td>
                      <span style={{ display: "inline-flex", alignItems: "center", gap: 6, textTransform: "capitalize" }}>
                        {run.status === "completed" ? <CheckCircle2 size={14} color="#1B9C63" /> : run.status === "cancelled" ? <XCircle size={14} color="#C97A16" /> : run.status === "failed" ? <ShieldAlert size={14} color="#D6453A" /> : <Clock3 size={14} />}
                        {run.status}
                      </span>
                      {run.error_message && <div style={{ color: "#D6453A", fontSize: 12 }}>{run.error_message}</div>}
                    </td>
                    <td>
                      <strong>{run.task_type.replaceAll("_", " ")}</strong>
                      <div style={{ fontSize: 12, color: "#8A909B" }}>{run.target_column ?? "Unsupervised"}</div>
                    </td>
                    <td>{run.selected_model ?? "—"}</td>
                    <td>
                      {run.models_summary.length > 0
                        ? run.models_summary.map((m) => `${m.label ?? m.name}: ${m.selection_score}`).join(" · ")
                        : run.progress?.message ?? "—"}
                    </td>
                    <td>{new Date(run.created_at).toLocaleString()}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </article>
    </div>
  );
}
