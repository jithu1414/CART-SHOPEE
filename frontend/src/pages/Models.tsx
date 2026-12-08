import { useEffect, useState } from "react";
import { BrainCircuit, Clock3, HardDrive, History, Info, Play, RotateCw, ShieldCheck } from "lucide-react";
import {
  Bar, BarChart, CartesianGrid, Legend, Line, LineChart, ResponsiveContainer,
  Scatter, ScatterChart, Tooltip, XAxis, YAxis,
} from "recharts";
import { Link } from "react-router-dom";
import AutoMLProgressBanner from "../components/AutoMLProgressBanner";
import ChartPanel from "../components/ChartPanel";
import DynamicChartCard from "../components/DynamicChartCard";
import PageHeading from "../components/PageHeading";
import { useWorkspace } from "../context/WorkspaceContext";
import { api, type ModelsResponse } from "../services/api";

const labels: Record<string, string> = { adaboost: "AdaBoost", xgboost: "XGBoost", catboost: "CatBoost" };
const colors: Record<string, string> = { adaboost: "#FF5A1F", xgboost: "#9A9DA5", catboost: "#22B573" };
const fmt = (value: number | null | undefined, digits = 3) => value == null ? "—" : value.toFixed(digits);
const formatNumber = (value: number) => new Intl.NumberFormat("en-IN").format(value);

function UniversalModelLab() {
  const {
    activeDetail,
    activeDashboard,
    activeJob,
    error: workspaceError,
    startOneClickAutoML,
    cancelActiveJob,
  } = useWorkspace();

  const [trials, setTrials] = useState(2);
  const jobRunning = activeJob?.status === "queued" || activeJob?.status === "running";

  if (!activeDetail || !activeDashboard) {
    return <div className="page-loading">Loading Model Lab…</div>;
  }

  const scoreInfo = activeDashboard.score_explanation;
  const residuals = activeDashboard.residual_analysis;
  const taskType = activeDashboard.task_type;
  const modelsList = activeDashboard.models ?? [];

  return (
    <div className="page-stack">
      <PageHeading
        eyebrow={`MODEL LAB  /  ${activeDetail.dataset.name}`}
        title="One-Click AutoML Model Lab"
        description={`Automated training, comparison, generalization diagnosis, and best-model selection for ${taskType.replaceAll("_", " ")}.`}
        action={
          <div className="model-lab-actions">
            <label className="field compact-field">
              <span>Optuna trials</span>
              <select value={trials} onChange={(e) => setTrials(Number(e.target.value))} disabled={jobRunning}>
                {[1, 2, 3, 5].map((v) => <option key={v} value={v}>{v}</option>)}
              </select>
            </label>
            <button
              type="button"
              className="button button-primary"
              disabled={jobRunning}
              onClick={() => void startOneClickAutoML(undefined, { tuning_trials: trials })}
            >
              <Play size={15} /> {jobRunning ? "AutoML Running…" : "Analyze & Train All Models"}
            </button>
          </div>
        }
      />

      {workspaceError && <div className="alert error">{workspaceError}</div>}
      <AutoMLProgressBanner job={activeJob} onCancel={cancelActiveJob} />

      {!activeDashboard.trained ? (
        <div className="empty-panel">
          <div className="empty-icon"><BrainCircuit size={22} /></div>
          <h2>Ready for One-Click AutoML</h2>
          <p>
            Recommended task: <strong>{activeDetail.task_detection.suggested_task ?? taskType}</strong>
            {activeDetail.task_detection.suggested_target ? ` on target '${activeDetail.task_detection.suggested_target}'` : ""}.
            Click &ldquo;Analyze &amp; Train All Models&rdquo; to evaluate compatible algorithms.
          </p>
          <button type="button" className="button button-primary" disabled={jobRunning} onClick={() => void startOneClickAutoML(undefined, { tuning_trials: trials })}>
            <Play size={15} /> Analyze &amp; Train All Models
          </button>
        </div>
      ) : (
        <>
          <section className="model-lab-summary">
            <article className="panel model-best-card">
              <span className="best-icon"><ShieldCheck size={18} /></span>
              <div>
                <small>{scoreInfo?.selection_basis ?? "Selected by validation performance"}</small>
                <strong>{activeDashboard.best_model?.label ?? activeDashboard.selected_model}</strong>
                <span>Run ID: {activeDashboard.active_run_id} · leakage-safe split applied</span>
              </div>
              <span className="best-pill">BEST MODEL</span>
            </article>
            <article className="panel model-mini-stat">
              <span>Task</span>
              <strong>{taskType.replaceAll("_", " ")}</strong>
              <small>{activeDashboard.target_column ?? "Unsupervised"}</small>
            </article>
            <article className="panel model-mini-stat">
              <span>Split Strategy</span>
              <strong>{Object.values(activeDashboard.split_summary ?? {})[1] ?? "Holdout"}</strong>
              <small>{activeDashboard.split_summary?.strategy ?? "Evaluated on held-out partition"}</small>
            </article>
            <article className="panel model-mini-stat">
              <span>Fit Diagnosis</span>
              <strong>{scoreInfo?.fit_diagnosis?.replaceAll("_", " ") ?? "Evaluated"}</strong>
              <small>{scoreInfo?.generalization_gap != null ? `Gap: ${scoreInfo.generalization_gap}` : "Verified run"}</small>
            </article>
          </section>

          <article className="panel table-panel">
            <div className="panel-heading">
              <div>
                <h2>Model Comparison ({taskType.replaceAll("_", " ")})</h2>
                <p>Strictly comparable task-specific metrics · incompatible cross-task metrics are never mixed</p>
              </div>
              <Link className="text-link" to="/history"><History size={14} /> Run History</Link>
            </div>
            <div className="table-scroll">
              <table>
                <thead>
                  {taskType === "classification" ? (
                    <tr><th>Model</th><th>Accuracy</th><th>Precision</th><th>Recall</th><th>F1</th><th>ROC-AUC</th><th>Train / Val F1</th><th>Gap</th><th>Time</th></tr>
                  ) : taskType === "regression" ? (
                    <tr><th>Model</th><th>R²</th><th>RMSE</th><th>MAE</th><th>MSE</th><th>Train / Val R²</th><th>Gap</th><th>Time</th></tr>
                  ) : taskType === "clustering" ? (
                    <tr><th>Model</th><th>Silhouette</th><th>Clusters</th><th>Noise Points</th><th>Davies-Bouldin</th><th>Calinski-Harabasz</th><th>Time</th></tr>
                  ) : taskType === "time_series" ? (
                    <tr><th>Model</th><th>RMSE</th><th>MAE</th><th>MAPE %</th><th>Parameters</th><th>Time</th></tr>
                  ) : (
                    <tr><th>Model</th><th>Anomalies Flagged</th><th>Flag Rate</th><th>Precision</th><th>Recall</th><th>ROC-AUC</th><th>Time</th></tr>
                  )}
                </thead>
                <tbody>
                  {modelsList.map((m) => {
                    const isBest = m.name === activeDashboard.selected_model;
                    const mt = m.metrics;
                    return (
                      <tr key={m.name} className={isBest ? "selected-model" : ""}>
                        <td><strong>{m.label || m.name}</strong> {isBest && <span className="best-pill">BEST</span>}</td>
                        {taskType === "classification" ? (
                          <>
                            <td>{fmt(mt.accuracy, 4)}</td>
                            <td>{fmt(mt.precision, 4)}</td>
                            <td>{fmt(mt.recall, 4)}</td>
                            <td><strong>{fmt(mt.f1_score, 4)}</strong></td>
                            <td>{fmt(mt.roc_auc, 4)}</td>
                            <td>{fmt(mt.train_f1, 3)} / {fmt(mt.validation_f1, 3)}</td>
                            <td>{fmt(mt.generalization_gap, 4)}</td>
                            <td>{mt.training_time_seconds?.toFixed(2)}s</td>
                          </>
                        ) : taskType === "regression" ? (
                          <>
                            <td><strong>{fmt(mt.r2, 4)}</strong></td>
                            <td>{fmt(mt.rmse, 3)}</td>
                            <td>{fmt(mt.mae, 3)}</td>
                            <td>{fmt(mt.mse, 3)}</td>
                            <td>{fmt(mt.train_r2, 3)} / {fmt(mt.validation_r2, 3)}</td>
                            <td>{fmt(mt.generalization_gap, 4)}</td>
                            <td>{mt.training_time_seconds?.toFixed(2)}s</td>
                          </>
                        ) : taskType === "clustering" ? (
                          <>
                            <td><strong>{fmt(mt.silhouette_score, 4)}</strong></td>
                            <td>{mt.n_clusters}</td>
                            <td>{mt.noise_points}</td>
                            <td>{fmt(mt.davies_bouldin, 3)}</td>
                            <td>{fmt(mt.calinski_harabasz, 2)}</td>
                            <td>{mt.training_time_seconds?.toFixed(2)}s</td>
                          </>
                        ) : taskType === "time_series" ? (
                          <>
                            <td><strong>{fmt(mt.rmse, 3)}</strong></td>
                            <td>{fmt(mt.mae, 3)}</td>
                            <td>{fmt(mt.mape, 2)}%</td>
                            <td><code>{JSON.stringify(m.best_params)}</code></td>
                            <td>{mt.training_time_seconds?.toFixed(2)}s</td>
                          </>
                        ) : (
                          <>
                            <td><strong>{mt.anomaly_count}</strong></td>
                            <td>{((mt.anomaly_rate ?? 0) * 100).toFixed(2)}%</td>
                            <td>{fmt(mt.precision, 3)}</td>
                            <td>{fmt(mt.recall, 3)}</td>
                            <td>{fmt(mt.roc_auc, 3)}</td>
                            <td>{mt.training_time_seconds?.toFixed(2)}s</td>
                          </>
                        )}
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </article>

          {scoreInfo?.available && (
            <article className="panel utility-panel">
              <div className="panel-heading">
                <div>
                  <h2>What Drives the Model Score?</h2>
                  <p>Exact metric mechanics, train-vs-validation generalization check, and tuned hyperparameters</p>
                </div>
                <Info size={18} className="muted-icon" />
              </div>
              <ul className="utility-list">
                <li><strong>Metric Formula:</strong> {scoreInfo.metric_formula}</li>
                <li><strong>Train vs. Validation:</strong> {scoreInfo.train_vs_validation} — {scoreInfo.diagnosis_note}</li>
                <li><strong>Best Hyperparameters:</strong> <code>{JSON.stringify(scoreInfo.hyperparameters)}</code></li>
                <li><strong>Caveat:</strong> {scoreInfo.non_causal_note}</li>
              </ul>
            </article>
          )}

          {taskType === "regression" && residuals && (
            <section className="dashboard-grid">
              <ChartPanel title="Residual Error Distribution" description={`Mean residual ${residuals.mean_residual} · Std ${residuals.std_residual}`}>
                <div className="chart-area">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={residuals.histogram} margin={{ top: 10, right: 12, left: -12, bottom: 0 }}>
                      <CartesianGrid vertical={false} stroke="#D8D1C7" />
                      <XAxis dataKey="range" tick={{ fill: "#6E737D", fontSize: 10 }} axisLine={false} tickLine={false} />
                      <YAxis tick={{ fill: "#6E737D", fontSize: 10 }} axisLine={false} tickLine={false} />
                      <Tooltip />
                      <Bar dataKey="count" name="Residuals" fill="#FF5A1F" radius={[6, 6, 0, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </ChartPanel>
              <ChartPanel title="Actual vs. Predicted Scatter" description="Holdout sample agreement along diagonal">
                <div className="chart-area">
                  <ResponsiveContainer width="100%" height="100%">
                    <ScatterChart margin={{ top: 10, right: 12, left: -12, bottom: 0 }}>
                      <CartesianGrid stroke="#D8D1C7" />
                      <XAxis type="number" dataKey="actual" name="Actual" tick={{ fill: "#6E737D", fontSize: 10 }} />
                      <YAxis type="number" dataKey="predicted" name="Predicted" tick={{ fill: "#6E737D", fontSize: 10 }} />
                      <Tooltip cursor={{ strokeDasharray: "3 3" }} />
                      <Scatter data={residuals.sample_points} fill="#22B573" />
                    </ScatterChart>
                  </ResponsiveContainer>
                </div>
              </ChartPanel>
            </section>
          )}

          {taskType !== "regression" && activeDashboard.charts.length > 0 && (
            <section className="dashboard-grid">
              {activeDashboard.charts.map((chart) => (
                <DynamicChartCard key={chart.id} chart={chart} />
              ))}
            </section>
          )}
        </>
      )}
    </div>
  );
}

export default function Models() {
  const { isDefaultWorkspace } = useWorkspace();
  const [results, setResults] = useState<ModelsResponse | null>(null);
  const [busy, setBusy] = useState(false);
  const [trials, setTrials] = useState(3);
  const [error, setError] = useState("");

  async function refresh() {
    try {
      setResults(await api.models());
      setError("");
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Could not load model status.");
    }
  }

  useEffect(() => {
    if (!isDefaultWorkspace) return;
    void refresh();
  }, [isDefaultWorkspace]);

  if (!isDefaultWorkspace) {
    return <UniversalModelLab />;
  }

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
  const comparison = trainingResults.map(({ name, metrics }) => ({
    model: labels[name] ?? name,
    accuracy: metrics.accuracy,
    precision: metrics.precision,
    recall: metrics.recall,
    f1_score: metrics.f1_score,
    pr_auc: metrics.pr_auc,
  }));
  const selected = trainingResults.find((item) => item.name === results?.selected_model);

  return (
    <div className="page-stack">
      <PageHeading
        eyebrow="MACHINE LEARNING  /  MODEL LAB"
        title="Train. Compare. Evaluate."
        description="One workspace for training the three existing classifiers and comparing their held-out performance."
        action={<div className="model-lab-actions"><label className="field compact-field"><span>Optuna trials / model</span><select value={trials} onChange={(event) => setTrials(Number(event.target.value))} disabled={busy}>{[1, 2, 3, 5, 10].map((value) => <option key={value} value={value}>{value}</option>)}</select></label><button className="button button-primary" onClick={train} disabled={busy || !results?.dataset_available}><Play size={15} />{busy ? "Training models…" : results?.trained ? "Retrain all models" : "Train all models"}</button></div>}
      />
      {error && <div className="alert error">{error}</div>}
      <div className="notice notice-amber"><span className="notice-icon"><ShieldCheck size={17} /></span><span><strong>Synthetic evaluation.</strong> Results describe only the supplied synthetic dataset. Optuna selects parameters on chronological validation data; the held-out test partition is reserved for final metrics.</span><span className="notice-tag">TEST SET HELD OUT</span></div>
      {!results?.dataset_available && results && <div className="alert error">Dataset missing: put <code>cartsense_synthetic_cart_sessions_100k.csv</code> in <code>backend\data</code>. Model training and predictions are disabled.</div>}

      {!results?.trained ? (
        <div className="empty-panel">
          <div className="empty-icon"><BrainCircuit size={22} /></div>
          <h2>{results?.dataset_available ? "Train the existing model set" : "Waiting for the synthetic dataset"}</h2>
          <p>{results?.dataset_available ? "The training pipeline will fit AdaBoost, XGBoost, and CatBoost with training-only preprocessing and chronological validation." : "Training remains disabled until the expected CSV is available to the backend."}</p>
          <button className="button button-primary" onClick={train} disabled={busy || !results?.dataset_available}><Play size={15} />{busy ? "Training…" : "Train models"}</button>
        </div>
      ) : (
        <>
          <section className="model-lab-summary">
            <article className="panel model-best-card">
              <span className="best-icon"><ShieldCheck size={18} /></span>
              <div><small>Selected by validation PR-AUC</small><strong>{labels[results.selected_model ?? ""] ?? results.selected_model}</strong><span>Selection is made before evaluating the held-out test set.</span></div>
              <span className="best-pill">BEST MODEL</span>
            </article>
            <article className="panel model-mini-stat"><span>Test sessions</span><strong>{formatNumber(trainingResults[0]?.metrics.test_sessions ?? 0)}</strong><small>Final evaluation partition</small></article>
            <article className="panel model-mini-stat"><span>Chronological split</span><strong>70 / 15 / 15</strong><small>Train · validation · test</small></article>
            <article className="panel model-mini-stat"><span>Customer rows purged</span><strong>{formatNumber(results.split?.customer_overlap_purged ?? 0)}</strong><small>Prevents customer overlap</small></article>
          </section>

          <section className="dashboard-grid dashboard-grid-main">
            <ChartPanel title="Model performance comparison" description="Accuracy, precision, recall and F1 on held-out test data">
              <div className="chart-area model-comparison-chart">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={comparison} margin={{ top: 10, right: 12, left: -18, bottom: 0 }}>
                    <CartesianGrid vertical={false} stroke="#D8D1C7" />
                    <XAxis dataKey="model" axisLine={false} tickLine={false} tick={{ fill: "#777B84", fontSize: 10 }} />
                    <YAxis domain={[0, 1]} axisLine={false} tickLine={false} tickFormatter={(value: number) => value.toFixed(1)} tick={{ fill: "#777B84", fontSize: 10 }} />
                    <Tooltip formatter={(value: number) => value.toFixed(3)} />
                    <Legend />
                    <Bar dataKey="accuracy" name="Accuracy" fill="#FF5A1F" radius={[4, 4, 0, 0]} />
                    <Bar dataKey="precision" name="Precision" fill="#9A9DA5" radius={[4, 4, 0, 0]} />
                    <Bar dataKey="recall" name="Recall" fill="#22B573" radius={[4, 4, 0, 0]} />
                    <Bar dataKey="f1_score" name="F1 score" fill="#E6A23C" radius={[4, 4, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </ChartPanel>
            <ChartPanel title="Precision–recall AUC" description="Held-out test PR-AUC · higher is better for class-imbalanced data">
              <div className="model-pr-list">
                {trainingResults.map(({ name, metrics }) => <div className="model-pr-row" key={name}><div><span className={`model-mark ${name}`} /><strong>{labels[name] ?? name}</strong>{name === results.selected_model && <span className="best-pill">SELECTED</span>}</div><div className="pr-track"><i style={{ width: `${Math.min(100, metrics.pr_auc * 100)}%`, background: colors[name] }} /></div><b>{fmt(metrics.pr_auc)}</b></div>)}
              </div>
              <div className="model-pr-note">Selected model: <strong>{labels[results.selected_model ?? ""] ?? results.selected_model}</strong></div>
            </ChartPanel>
          </section>

          <article className="panel table-panel">
            <div className="panel-heading"><div><h2>Held-out test metrics</h2><p>All values below are measured from test predictions · positive class is cart_abandoned = 1</p></div><button className="icon-button" onClick={() => void refresh()} aria-label="Refresh model results"><RotateCw size={16} /></button></div>
            <div className="table-scroll"><table><thead><tr><th>Model</th><th>Accuracy</th><th>Precision</th><th>Recall</th><th>F1 score</th><th>ROC-AUC</th><th>PR-AUC</th><th>Threshold</th></tr></thead><tbody>
              {trainingResults.map(({ name, metrics }) => <tr key={name}><td><strong className="model-name"><span className={`model-mark ${name}`} />{labels[name] ?? name}{name === results.selected_model && <span className="best-pill">Selected</span>}</strong></td><td>{fmt(metrics.accuracy)}</td><td>{fmt(metrics.precision)}</td><td>{fmt(metrics.recall)}</td><td>{fmt(metrics.f1_score)}</td><td>{fmt(metrics.roc_auc)}</td><td>{fmt(metrics.pr_auc)}</td><td>{metrics.threshold.toFixed(3)}</td></tr>)}
            </tbody></table></div>
            <div className="table-foot">Operating thresholds maximize balanced accuracy on a separate chronological validation subset. Nudge scenarios use independent recovery-rate and cost assumptions.</div>
          </article>

          <section className="dashboard-grid">
            {trainingResults.map(({ name, metrics }) => <ChartPanel key={name} title={`${labels[name] ?? name} confusion matrix`} description="Actual versus predicted at the selected threshold">
              <div className="table-scroll confusion-scroll"><table><thead><tr><th>Actual / predicted</th><th>Purchase</th><th>Abandoned</th></tr></thead><tbody><tr><td>Purchase</td><td>{formatNumber(metrics.confusion_matrix.true_negative)}</td><td>{formatNumber(metrics.confusion_matrix.false_positive)}</td></tr><tr><td>Abandoned</td><td>{formatNumber(metrics.confusion_matrix.false_negative)}</td><td>{formatNumber(metrics.confusion_matrix.true_positive)}</td></tr></tbody></table></div>
              <div className="table-foot">Log loss {fmt(metrics.log_loss)} · Brier score {fmt(metrics.brier_score)} · {metrics.calibration} calibrated</div>
            </ChartPanel>)}
          </section>

          <ChartPanel title="Probability calibration" description="Test-set reliability curves; closer to the ideal diagonal indicates better calibration">
            <div className="calibration-chart"><ResponsiveContainer width="100%" height="100%"><LineChart data={[{ mean_predicted_value: 0, ideal: 0 }, { mean_predicted_value: 1, ideal: 1 }]} margin={{ top: 10, right: 15, left: 0, bottom: 0 }}><CartesianGrid stroke="#D8D1C7" /><XAxis type="number" dataKey="mean_predicted_value" domain={[0, 1]} tickFormatter={(value: number) => value.toFixed(1)} axisLine={false} tickLine={false} tick={{ fill: "#777B84", fontSize: 10 }} /><YAxis type="number" domain={[0, 1]} tickFormatter={(value: number) => value.toFixed(1)} axisLine={false} tickLine={false} tick={{ fill: "#777B84", fontSize: 10 }} /><Tooltip formatter={(value: number) => value.toFixed(3)} /><Legend /><Line dataKey="ideal" name="Ideal" stroke="#9A9DA5" strokeDasharray="4 4" dot={false} />{trainingResults.map(({ name, metrics }) => <Line key={name} data={metrics.calibration_curve} dataKey="fraction_of_positives" name={labels[name] ?? name} type="monotone" stroke={colors[name]} strokeWidth={2} dot={{ r: 3 }} />)}</LineChart></ResponsiveContainer></div>
          </ChartPanel>

          <article className="panel table-panel">
            <div className="panel-heading"><div><h2>Training and artifact details</h2><p>Runtime and persisted artifact information from the latest training response</p></div></div>
            <div className="table-scroll"><table><thead><tr><th>Model</th><th>Training time</th><th>Inference / row</th><th>Artifact size</th><th>Completed trials</th><th>Best parameters</th></tr></thead><tbody>
              {trainingResults.map(({ name, metrics }) => <tr key={name}><td><strong>{labels[name] ?? name}</strong></td><td><Clock3 size={13} className="inline-icon" /> {metrics.training_time_seconds.toFixed(1)} sec</td><td>{metrics.inference_latency_ms.toFixed(3)} ms</td><td><HardDrive size={13} className="inline-icon" /> {(metrics.artifact_size_bytes / 1024 / 1024).toFixed(2)} MB</td><td>{results.optimization_history?.[name]?.filter((trial) => trial.state === "COMPLETE").length ?? "—"}</td><td><code>{JSON.stringify(results.best_parameters?.[name] ?? {})}</code></td></tr>)}
            </tbody></table></div>
            <div className="table-foot">Latest training run: {results.trained_at ? new Date(results.trained_at).toLocaleString() : "timestamp not available"}{selected ? ` · Best model test F1 ${fmt(selected.metrics.f1_score)}` : ""}</div>
          </article>
        </>
      )}
    </div>
  );
}
