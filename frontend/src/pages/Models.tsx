import { useEffect, useState } from "react";
import { AlertTriangle, Check, ChevronDown, ChevronRight, History, Play, Shield } from "lucide-react";
import { Link, useNavigate } from "react-router-dom";
import AutoMLProgressBanner from "../components/AutoMLProgressBanner";
import PageHeading from "../components/PageHeading";
import { useWorkspace } from "../context/WorkspaceContext";
import { api, type ModelsResponse } from "../services/api";

const labels: Record<string, string> = { adaboost: "AdaBoost", xgboost: "XGBoost", catboost: "CatBoost" };
const fmt = (value: number | null | undefined, digits = 3) => (value == null ? "—" : value.toFixed(digits));

function modelCompareValue(taskType: string, m: Record<string, any>) {
  if (taskType === "classification") return { val: Number(m.f1_score ?? m.pr_auc ?? 0), label: "F1 score", display: fmt(m.f1_score, 3) };
  if (taskType === "regression") return { val: Math.max(0, Number(m.r2 ?? 0)), label: "R² score", display: fmt(m.r2, 3) };
  if (taskType === "clustering") return { val: Math.max(0, Number(m.silhouette_score ?? 0)), label: "Silhouette score", display: fmt(m.silhouette_score, 3) };
  if (taskType === "time_series") return { val: 1, label: "Holdout RMSE", display: fmt(m.rmse, 2) };
  return { val: Math.max(0.05, Number(m.f1_score ?? m.anomaly_rate ?? 0.5)), label: m.f1_score != null ? "F1 score" : "Anomaly rate", display: m.f1_score != null ? fmt(m.f1_score, 3) : `${((m.anomaly_rate ?? 0) * 100).toFixed(1)}%` };
}

function UniversalModelsPage() {
  const navigate = useNavigate();
  const { activeDetail, activeDashboard, activeJob, error, startOneClickAutoML, cancelActiveJob } = useWorkspace();
  const [trials, setTrials] = useState<1 | 2 | 5>(2);
  const [techOpen, setTechOpen] = useState(false);

  if (!activeDetail || !activeDashboard) return <div className="page-loading">Loading…</div>;

  const jobRunning = activeJob?.status === "queued" || activeJob?.status === "running";
  const taskType = activeDashboard.task_type;
  const modelsList = activeDashboard.models ?? [];
  const scoreInfo = activeDashboard.score_explanation;

  async function retrain() {
    const job = await startOneClickAutoML(undefined, { tuning_trials: trials });
    if (job) navigate("/training-progress");
  }

  return (
    <div className="page-stack">
      <PageHeading
        title="Models"
        description={`We train multiple models compatible with ${taskType.replaceAll("_", " ")} and pick the best one for you.`}
      />

      {error && <div className="alert error">{error}</div>}
      <AutoMLProgressBanner job={activeJob} onCancel={cancelActiveJob} />

      {!activeDashboard.trained ? (
        <div className="empty-panel">
          <div className="empty-icon"><Shield size={22} /></div>
          <h2 style={{ margin: 0 }}>No models trained yet</h2>
          <p style={{ margin: 0, color: "#626872" }}>Train models on {activeDetail.dataset.name} to compare performance.</p>
          <button type="button" className="button button-primary" disabled={jobRunning} onClick={() => void retrain()}>
            <Play size={15} /> Start training
          </button>
        </div>
      ) : (
        <>
          <section className="panel" style={{ display: "flex", flexWrap: "wrap", alignItems: "center", justifyContent: "space-between", gap: 16 }}>
            <div style={{ display: "flex", alignItems: "center", gap: 14 }}>
              <div className="action-card-icon" style={{ width: 46, height: 46, background: "#FF6B35", color: "#FFFFFF" }}>
                <Shield size={22} />
              </div>
              <div>
                <span className="pill" style={{ marginBottom: 4 }}>Best model</span>
                <strong style={{ display: "block", fontSize: 20 }}>{activeDashboard.best_model?.label ?? activeDashboard.selected_model}</strong>
                <span style={{ fontSize: 12, color: "#626872" }}>
                  Selected by {scoreInfo?.selection_basis ?? "validation performance"}
                </span>
              </div>
            </div>

            <div style={{ display: "flex", flexWrap: "wrap", alignItems: "center", gap: 10 }}>
              <div className="segmented-toggle" aria-label="Training effort">
                {([
                  { label: "Quick", val: 1 },
                  { label: "Balanced", val: 2 },
                  { label: "Thorough", val: 5 },
                ] as const).map((opt) => (
                  <button key={opt.label} type="button" className={trials === opt.val ? "active" : ""} onClick={() => setTrials(opt.val)}>
                    {opt.label}
                  </button>
                ))}
              </div>
              <button type="button" className="button button-primary" disabled={jobRunning} onClick={() => void retrain()}>
                {jobRunning ? "Training…" : "Retrain models"}
              </button>
            </div>
          </section>

          <section className="two-col-grid">
            <article className="panel">
              <div className="panel-heading"><h2>How the models compare</h2></div>
              <div className="hbar-list">
                {modelsList.map((m) => {
                  const info = modelCompareValue(taskType, m.metrics);
                  return (
                    <div className="hbar-row" key={m.name}>
                      <span className="hbar-row-label" style={{ fontWeight: m.name === activeDashboard.selected_model ? 700 : 500, color: "#1F2328" }}>
                        {m.label || m.name}
                      </span>
                      <div className="hbar-track">
                        <div className="hbar-fill" style={{ width: `${Math.min(100, Math.max(8, info.val * 100))}%` }} />
                      </div>
                      <span className="hbar-val">{info.display}</span>
                    </div>
                  );
                })}
              </div>
              <p style={{ margin: "12px 0 0", fontSize: 11, color: "#8E95A0" }}>
                Metric: {modelCompareValue(taskType, modelsList[0]?.metrics ?? {}).label} ({taskType.replaceAll("_", " ")}) · Last trained {activeDashboard.run_created_at ? new Date(activeDashboard.run_created_at).toLocaleString() : "just now"}
              </p>
            </article>

            <article className="panel">
              <div className="panel-heading">
                <h2>Can you trust it?</h2>
                <Link to="/history" style={{ color: "#FF6B35", fontSize: 12, fontWeight: 600 }}>History →</Link>
              </div>
              <div className="check-list">
                <div className="check-item">
                  <span className="check-badge"><Check size={12} /></span>
                  <div>
                    <strong>Evaluated on held-out split</strong>
                    <div style={{ fontSize: 12, color: "#8E95A0" }}>{activeDashboard.split_summary?.strategy ?? "Separate test fold"}</div>
                  </div>
                </div>
                <div className="check-item">
                  <span className="check-badge"><Check size={12} /></span>
                  <div>
                    <strong>Leakage safeguards applied</strong>
                    <div style={{ fontSize: 12, color: "#8E95A0" }}>IDs and excluded columns kept out of features</div>
                  </div>
                </div>
                <div className="check-item">
                  <span className="check-badge is-warn"><AlertTriangle size={12} /></span>
                  <div>
                    <strong>Fit check: {scoreInfo?.fit_diagnosis?.replaceAll("_", " ") ?? "Evaluated"}</strong>
                    <div style={{ fontSize: 12, color: "#8E95A0" }}>{scoreInfo?.train_vs_validation ?? "Statistical estimate, not causal proof."}</div>
                  </div>
                </div>
              </div>
            </article>
          </section>

          <div className="accordion">
            <button type="button" className="accordion-trigger" aria-expanded={techOpen} onClick={() => setTechOpen((o) => !o)}>
              <span>Technical Details (Full Metrics, Hyperparameters &amp; Split)</span>
              {techOpen ? <ChevronDown size={16} /> : <ChevronRight size={16} />}
            </button>
            {techOpen && (
              <div className="accordion-body">
                <div className="table-scroll">
                  <table>
                    <thead><tr><th>Model</th><th>Primary Score</th><th>Hyperparameters</th><th>Time</th></tr></thead>
                    <tbody>
                      {modelsList.map((m) => (
                        <tr key={m.name}>
                          <td><strong>{m.label || m.name}</strong></td>
                          <td>{m.selection_score}</td>
                          <td><code>{JSON.stringify(m.best_params)}</code></td>
                          <td>{m.metrics.training_time_seconds?.toFixed(2)}s</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            )}
          </div>
        </>
      )}
    </div>
  );
}

export default function Models() {
  const { isDefaultWorkspace } = useWorkspace();
  const [results, setResults] = useState<ModelsResponse | null>(null);
  const [busy, setBusy] = useState(false);
  const [trials, setTrials] = useState<1 | 3 | 5>(3);
  const [techOpen, setTechOpen] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    if (!isDefaultWorkspace) return;
    api.models().then(setResults).catch((cause: Error) => setError(cause.message));
  }, [isDefaultWorkspace]);

  if (!isDefaultWorkspace) return <UniversalModelsPage />;

  async function train() {
    setBusy(true);
    setError("");
    try {
      setResults(await api.train(trials));
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Training failed.");
    } finally {
      setBusy(false);
    }
  }

  const trainingResults = results?.models ?? [];
  const sortedModels = [...trainingResults].sort((a, b) => b.metrics.pr_auc - a.metrics.pr_auc);

  return (
    <div className="page-stack">
      <PageHeading
        title="Models"
        description="We train multiple models and pick the best one for you."
      />

      {error && <div className="alert error">{error}</div>}

      {!results?.trained ? (
        <div className="empty-panel">
          <div className="empty-icon"><Shield size={22} /></div>
          <h2 style={{ margin: 0 }}>Models not trained yet</h2>
          <p style={{ margin: 0, color: "#626872" }}>Train AdaBoost, XGBoost, and CatBoost to inspect results.</p>
          <button type="button" className="button button-primary" disabled={busy || !results?.dataset_available} onClick={train}>
            <Play size={15} /> {busy ? "Training…" : "Train models"}
          </button>
        </div>
      ) : (
        <>
          <section className="panel" style={{ display: "flex", flexWrap: "wrap", alignItems: "center", justifyContent: "space-between", gap: 16 }}>
            <div style={{ display: "flex", alignItems: "center", gap: 14 }}>
              <div className="action-card-icon" style={{ width: 46, height: 46, background: "#FF6B35", color: "#FFFFFF" }}>
                <Shield size={22} />
              </div>
              <div>
                <span className="pill" style={{ marginBottom: 4 }}>Best model</span>
                <strong style={{ display: "block", fontSize: 20 }}>
                  {labels[results.selected_model ?? ""] ?? results.selected_model}
                </strong>
                <span style={{ fontSize: 12, color: "#626872" }}>Best at spotting carts that will be left behind</span>
              </div>
            </div>

            <div style={{ display: "flex", flexWrap: "wrap", alignItems: "center", gap: 10 }}>
              <div className="segmented-toggle" aria-label="Training effort">
                {([
                  { label: "Quick", val: 1 },
                  { label: "Balanced", val: 3 },
                  { label: "Thorough", val: 5 },
                ] as const).map((opt) => (
                  <button key={opt.label} type="button" disabled={busy} className={trials === opt.val ? "active" : ""} onClick={() => setTrials(opt.val)}>
                    {opt.label}
                  </button>
                ))}
              </div>
              <button type="button" className="button button-primary" disabled={busy} onClick={train}>
                {busy ? "Training…" : "Retrain models"}
              </button>
            </div>
          </section>

          <section className="two-col-grid">
            <article className="panel">
              <div className="panel-heading"><h2>How the models compare</h2></div>
              <div className="hbar-list">
                {sortedModels.map(({ name, metrics }) => (
                  <div className="hbar-row" key={name}>
                    <span className="hbar-row-label" style={{ fontWeight: name === results.selected_model ? 700 : 500, color: "#1F2328" }}>
                      {labels[name] ?? name}
                    </span>
                    <div className="hbar-track">
                      <div className="hbar-fill" style={{ width: `${Math.min(100, metrics.pr_auc * 100)}%` }} />
                    </div>
                    <span className="hbar-val">{metrics.pr_auc.toFixed(3)}</span>
                  </div>
                ))}
              </div>
              <p style={{ margin: "12px 0 0", fontSize: 11, color: "#8E95A0" }}>
                Detection score (PR-AUC) on test sessions. Higher is better. Last trained {results.trained_at ? new Date(results.trained_at).toLocaleDateString() : "—"}.
              </p>
            </article>

            <article className="panel">
              <div className="panel-heading">
                <h2>Can you trust it?</h2>
                <Link to="/history" style={{ color: "#FF6B35", fontSize: 12, fontWeight: 600 }}><History size={13} style={{ display: "inline" }} /> History</Link>
              </div>
              <div className="check-list">
                <div className="check-item">
                  <span className="check-badge"><Check size={12} /></span>
                  <div>
                    <strong>Tested on {(trainingResults[0]?.metrics.test_sessions ?? 0).toLocaleString()} sessions</strong>
                    <div style={{ fontSize: 12, color: "#8E95A0" }}>Held-out data, never used for training</div>
                  </div>
                </div>
                <div className="check-item">
                  <span className="check-badge"><Check size={12} /></span>
                  <div>
                    <strong>No customer overlap</strong>
                    <div style={{ fontSize: 12, color: "#8E95A0" }}>{results.split?.customer_overlap_purged ?? 0} overlapping customer rows purged</div>
                  </div>
                </div>
                <div className="check-item">
                  <span className="check-badge is-warn"><AlertTriangle size={12} /></span>
                  <div>
                    <strong>Synthetic data</strong>
                    <div style={{ fontSize: 12, color: "#8E95A0" }}>For demonstration, not real customer results</div>
                  </div>
                </div>
              </div>
            </article>
          </section>

          <div className="accordion">
            <button type="button" className="accordion-trigger" aria-expanded={techOpen} onClick={() => setTechOpen((o) => !o)}>
              <span>Technical Details (F1, ROC-AUC, Precision, Recall &amp; Calibration)</span>
              {techOpen ? <ChevronDown size={16} /> : <ChevronRight size={16} />}
            </button>
            {techOpen && (
              <div className="accordion-body">
                <div className="table-scroll">
                  <table>
                    <thead>
                      <tr><th>Model</th><th>Accuracy</th><th>Precision</th><th>Recall</th><th>F1</th><th>ROC-AUC</th><th>PR-AUC</th><th>Time</th></tr>
                    </thead>
                    <tbody>
                      {trainingResults.map(({ name, metrics }) => (
                        <tr key={name}>
                          <td><strong>{labels[name] ?? name}</strong></td>
                          <td>{fmt(metrics.accuracy)}</td>
                          <td>{fmt(metrics.precision)}</td>
                          <td>{fmt(metrics.recall)}</td>
                          <td>{fmt(metrics.f1_score)}</td>
                          <td>{fmt(metrics.roc_auc)}</td>
                          <td>{fmt(metrics.pr_auc)}</td>
                          <td>{metrics.training_time_seconds.toFixed(1)}s</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            )}
          </div>
        </>
      )}
    </div>
  );
}
