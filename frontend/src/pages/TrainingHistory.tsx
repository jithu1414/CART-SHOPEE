import { useEffect, useState } from "react";
import { CheckCircle2, Clock3, Database, History, Play, ShieldAlert, XCircle } from "lucide-react";
import { Link } from "react-router-dom";
import AutoMLProgressBanner from "../components/AutoMLProgressBanner";
import PageHeading from "../components/PageHeading";
import { useWorkspace } from "../context/WorkspaceContext";
import { api, type ModelsResponse } from "../services/api";

export default function TrainingHistory() {
  const {
    isDefaultWorkspace,
    activeDetail,
    activeJob,
    runs,
    startOneClickAutoML,
    cancelActiveJob,
  } = useWorkspace();
  const [defaultModels, setDefaultModels] = useState<ModelsResponse | null>(null);

  useEffect(() => {
    if (!isDefaultWorkspace) return;
    api.models().then(setDefaultModels).catch(() => {});
  }, [isDefaultWorkspace]);

  if (isDefaultWorkspace) {
    return (
      <div className="page-stack">
        <PageHeading
          eyebrow="SYSTEM  /  TRAINING HISTORY"
          title="CartSense 100K Training History"
          description="Chronological 70/15/15 run metadata for the built-in CartSense synthetic dataset. Switch to an uploaded dataset to inspect multi-run AutoML job logs."
          action={<Link className="button button-primary" to="/models"><Play size={15} /> Open Model Lab</Link>}
        />
        <article className="panel table-panel">
          <div className="panel-heading">
            <div>
              <h2>Active CartSense Artifact Manifest</h2>
              <p>Latest persisted run on backend/artifacts</p>
            </div>
            <History size={18} className="muted-icon" />
          </div>
          {defaultModels?.trained ? (
            <div className="table-scroll">
              <table>
                <thead>
                  <tr>
                    <th>Selected Model</th>
                    <th>Trained At</th>
                    <th>Split Strategy</th>
                    <th>Models Fitted</th>
                    <th>Validation PR-AUC</th>
                    <th>Test F1</th>
                  </tr>
                </thead>
                <tbody>
                  {defaultModels.models.map((m) => (
                    <tr key={m.name}>
                      <td>
                        <strong>{m.name}</strong>
                        {m.name === defaultModels.selected_model && <span className="best-pill" style={{ marginLeft: 8 }}>ACTIVE</span>}
                      </td>
                      <td>{defaultModels.trained_at ? new Date(defaultModels.trained_at).toLocaleString() : "—"}</td>
                      <td>70 / 15 / 15 chronological</td>
                      <td>{defaultModels.models.length}</td>
                      <td>{m.metrics.pr_auc.toFixed(4)}</td>
                      <td>{m.metrics.f1_score.toFixed(4)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : (
            <div className="chart-empty">No CartSense training run found yet. Open Model Lab to train.</div>
          )}
        </article>
      </div>
    );
  }

  return (
    <div className="page-stack">
      <PageHeading
        eyebrow={`TRAINING HISTORY  /  ${activeDetail?.dataset.name ?? "DATASET"}`}
        title="Model Training & AutoML Run Ledger"
        description="Complete audit history of queued, completed, failed, and cancelled training runs with dataset SHA-256 verification and model reproducibility."
        action={
          <button
            type="button"
            className="button button-primary"
            disabled={activeJob?.status === "queued" || activeJob?.status === "running"}
            onClick={() => void startOneClickAutoML()}
          >
            <Play size={15} /> Analyze &amp; Train All Models
          </button>
        }
      />

      <AutoMLProgressBanner job={activeJob} onCancel={cancelActiveJob} />

      <article className="panel table-panel">
        <div className="panel-heading">
          <div>
            <h2>Training Runs ({runs.length})</h2>
            <p>Active run ID: <code>{activeDetail?.dataset.active_run_id ?? "none"}</code> · Dataset SHA-256: <code>{activeDetail?.dataset.sha256?.slice(0, 14) ?? "—"}</code></p>
          </div>
          <Database size={18} className="muted-icon" />
        </div>
        {runs.length === 0 ? (
          <div className="chart-empty">No training runs recorded yet for this dataset. Click &ldquo;Analyze &amp; Train All Models&rdquo; above.</div>
        ) : (
          <div className="table-scroll">
            <table>
              <thead>
                <tr>
                  <th>Run ID</th>
                  <th>Status</th>
                  <th>Task &amp; Target</th>
                  <th>Selected Model</th>
                  <th>Models Summary</th>
                  <th>Timestamp</th>
                </tr>
              </thead>
              <tbody>
                {runs.map((run) => (
                  <tr key={run.run_id} className={run.is_active ? "active-dataset-row" : ""}>
                    <td>
                      <code>{run.run_id}</code>
                      {run.is_active && <span className="best-pill" style={{ marginLeft: 6 }}>ACTIVE</span>}
                    </td>
                    <td>
                      <span className="run-status-cell">
                        {run.status === "completed" ? <CheckCircle2 size={14} color="#22B573" /> : run.status === "cancelled" ? <XCircle size={14} color="#E6A23C" /> : run.status === "failed" ? <ShieldAlert size={14} color="#EF4444" /> : <Clock3 size={14} />}
                        {run.status}
                      </span>
                      {run.error_message && <div><small style={{ color: "#EF4444" }}>{run.error_message}</small></div>}
                    </td>
                    <td>
                      <strong>{run.task_type.replaceAll("_", " ")}</strong>
                      <div><small>{run.target_column ?? "unsupervised"}</small></div>
                    </td>
                    <td>{run.selected_model ?? "—"}</td>
                    <td>
                      {run.models_summary.length > 0
                        ? run.models_summary.map((m) => `${m.label ?? m.name} (${m.selection_score})`).join(" · ")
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
