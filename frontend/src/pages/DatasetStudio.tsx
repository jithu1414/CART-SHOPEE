import { useEffect, useMemo, useState, type ChangeEvent, type FormEvent } from "react";
import {
  AlertTriangle, CheckCircle2, Cpu, Database, Download, Edit3, FileSpreadsheet,
  Layers, Play, Sparkles, Trash2, UploadCloud,
} from "lucide-react";
import {
  Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis,
} from "recharts";
import AutoMLProgressBanner from "../components/AutoMLProgressBanner";
import ChartPanel from "../components/ChartPanel";
import DynamicChartCard from "../components/DynamicChartCard";
import MetricCard from "../components/MetricCard";
import PageHeading from "../components/PageHeading";
import { DEFAULT_DATASET_ID, useWorkspace } from "../context/WorkspaceContext";
import {
  universalApi,
  type AlgorithmRecommendation,
  type TaskDetection,
} from "../services/universalApi";

type StudioTab = "manager" | "profiling" | "training" | "dashboard" | "predict";

const TASK_LABELS: Record<string, string> = {
  classification: "Classification",
  regression: "Regression",
  clustering: "Clustering",
  time_series: "Time-Series Forecasting",
  anomaly_detection: "Anomaly Detection",
};

export default function DatasetStudio() {
  const {
    activeDatasetId,
    isDefaultWorkspace,
    datasets,
    activeDetail: detail,
    activePreview: preview,
    activeDashboard: dashboard,
    activeJob,
    selectDataset,
    refreshDatasets,
    refreshActiveWorkspace,
    startOneClickAutoML,
    cancelActiveJob,
  } = useWorkspace();

  const [tab, setTab] = useState<StudioTab>("manager");
  const [customName, setCustomName] = useState("");
  const [sheetName, setSheetName] = useState("");
  const [uploading, setUploading] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");

  // Rename state
  const [editingName, setEditingName] = useState("");
  const [savingRename, setSavingRename] = useState(false);

  // Training Studio State
  const [taskType, setTaskType] = useState<string>("classification");
  const [targetCol, setTargetCol] = useState<string>("");
  const [datetimeCol, setDatetimeCol] = useState<string>("");
  const [anomalyLabelCol, setAnomalyLabelCol] = useState<string>("");
  const [excludedCols, setExcludedCols] = useState<string[]>([]);
  const [selectedAlgos, setSelectedAlgos] = useState<string[]>([]);
  const [tuningTrials, setTuningTrials] = useState<number>(2);
  const [forecastHorizon, setForecastHorizon] = useState<number>(12);
  const [recommendations, setRecommendations] = useState<AlgorithmRecommendation[]>([]);
  const [taskDetection, setTaskDetection] = useState<TaskDetection | null>(null);

  // Prediction Studio State
  const [predInputs, setPredInputs] = useState<Record<string, any>>({});
  const [predModel, setPredModel] = useState<string>("");
  const [predResult, setPredResult] = useState<Record<string, any> | null>(null);
  const [predicting, setPredicting] = useState(false);

  useEffect(() => {
    if (!detail) return;
    setEditingName(detail.dataset.name);
    const initialTask = detail.dataset.active_task || detail.task_detection.suggested_task || "classification";
    setTaskType(initialTask);
    setTargetCol(detail.dataset.target_column || detail.task_detection.suggested_target || "");
    setDatetimeCol(detail.dataset.datetime_column || detail.task_detection.suggested_datetime || "");
    setExcludedCols(detail.dataset.excluded_columns || []);
    setTaskDetection(detail.task_detection);
    setRecommendations(detail.recommended_algorithms);
    setSelectedAlgos(detail.recommended_algorithms.filter((a) => a.suitable && a.recommended).map((a) => a.id));
  }, [detail]);

  useEffect(() => {
    if (!dashboard) return;
    const defaults: Record<string, any> = {};
    for (const field of dashboard.feature_schema ?? []) {
      defaults[field.name] = field.default ?? "";
    }
    setPredInputs(defaults);
    setPredModel(dashboard.selected_model ?? "");
    setPredResult(null);
  }, [dashboard?.dataset_id, dashboard?.active_run_id]);

  // Auto-select uploaded dataset on page mount if currently on default and uploaded datasets exist only if user didn't pick one?
  // No — keep current workspace, just let user pick or upload!
  const activeUploadedId = !isDefaultWorkspace ? activeDatasetId : "";
  const jobRunning = activeJob?.status === "queued" || activeJob?.status === "running";

  async function handleFileUpload(event: ChangeEvent<HTMLInputElement>) {
    const file = event.target.files?.[0];
    if (!file) return;
    setUploading(true);
    setError("");
    setNotice("");
    try {
      const res = await universalApi.uploadDataset(file, customName, sheetName);
      setNotice(`Uploaded '${res.dataset.name}' (${res.dataset.row_count.toLocaleString()} rows × ${res.dataset.column_count} columns). Click "Analyze & Train All Models" to run full AutoML.`);
      setCustomName("");
      setSheetName("");
      await refreshDatasets(res.dataset.dataset_id);
      selectDataset(res.dataset.dataset_id);
      setTab("profiling");
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Upload failed.");
    } finally {
      setUploading(false);
      event.target.value = "";
    }
  }

  async function handleRename() {
    if (!activeUploadedId || !editingName.trim()) return;
    setSavingRename(true);
    setError("");
    try {
      await universalApi.patchDataset(activeUploadedId, { name: editingName.trim() });
      setNotice(`Renamed dataset to '${editingName.trim()}'.`);
      await refreshActiveWorkspace();
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Rename failed.");
    } finally {
      setSavingRename(false);
    }
  }

  async function handleAnalyzeTask(nextTask: string, nextTarget: string, nextDt: string) {
    if (!activeUploadedId) return;
    setTaskType(nextTask);
    setTargetCol(nextTarget);
    setDatetimeCol(nextDt);
    try {
      const res = await universalApi.analyzeTasks(activeUploadedId, {
        task_type: nextTask,
        target_column: nextTarget || null,
        datetime_column: nextDt || null,
      });
      setTaskDetection(res.task_detection);
      setRecommendations(res.recommended_algorithms);
      setSelectedAlgos(res.recommended_algorithms.filter((a) => a.suitable && a.recommended).map((a) => a.id));
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Task analysis failed.");
    }
  }

  async function handleOneClickTrain(datasetIdOverride?: string, useCustomConfig = false) {
    const targetDs = datasetIdOverride || activeUploadedId;
    if (!targetDs) return;
    setError("");
    setNotice("");
    const payload = useCustomConfig
      ? {
          task_type: taskType,
          target_column: taskType === "clustering" || taskType === "anomaly_detection" ? null : (targetCol || null),
          datetime_column: datetimeCol || null,
          excluded_columns: excludedCols,
          algorithms: selectedAlgos,
          tuning_trials: tuningTrials,
          forecast_horizon: forecastHorizon,
          anomaly_label_column: taskType === "anomaly_detection" && anomalyLabelCol ? anomalyLabelCol : null,
        }
      : { tuning_trials: tuningTrials };
    const job = await startOneClickAutoML(targetDs, payload);
    if (job) {
      setNotice(`Started One-Click AutoML run ${job.run_id} (${job.task_type}).`);
    }
  }

  async function handlePredict(event: FormEvent) {
    event.preventDefault();
    if (!activeUploadedId) return;
    setPredicting(true);
    setError("");
    try {
      const res = await universalApi.predict(activeUploadedId, predInputs, predModel || undefined);
      setPredResult(res);
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Prediction failed.");
    } finally {
      setPredicting(false);
    }
  }

  async function handleDelete(datasetId: string) {
    setBusy(true);
    setError("");
    try {
      await universalApi.deleteDataset(datasetId);
      setNotice("Dataset and all isolated artifacts were removed.");
      if (activeDatasetId === datasetId) selectDataset(DEFAULT_DATASET_ID);
      await refreshDatasets(DEFAULT_DATASET_ID);
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Delete failed.");
    } finally {
      setBusy(false);
    }
  }

  const columnNames = useMemo(() => detail?.profile.columns.map((c) => c.name) ?? [], [detail]);
  const dtCols = useMemo(() => detail?.profile.datetime_columns ?? [], [detail]);

  return (
    <div className="page-stack">
      <PageHeading
        eyebrow="UNIVERSAL PLATFORM  /  DATASET & ONE-CLICK AUTOML"
        title="Upload, Profile, Train & Predict on Any Dataset."
        description="Every dataset runs in an isolated workspace with automatic schema detection, one-click AutoML training, SHAP explainability, and dynamic dashboards."
        action={
          activeUploadedId ? (
            <div className="model-lab-actions">
              <button
                type="button"
                className="button button-primary"
                disabled={jobRunning}
                onClick={() => void handleOneClickTrain(activeUploadedId, tab === "training")}
              >
                <Sparkles size={15} /> {jobRunning ? "AutoML Running…" : "Analyze & Train All Models"}
              </button>
              <a className="button button-outline" href={universalApi.reportUrl(activeUploadedId)} target="_blank" rel="noreferrer">
                <Download size={15} /> Export JSON Report
              </a>
            </div>
          ) : undefined
        }
      />

      {error && <div className="alert error" role="alert">{error}</div>}
      {notice && (
        <div className="notice" role="status">
          <span className="notice-icon"><CheckCircle2 size={16} /></span>
          <span>{notice}</span>
        </div>
      )}

      <AutoMLProgressBanner job={activeJob} onCancel={cancelActiveJob} />

      {/* Workspace Tabs & Active Dataset Bar */}
      <section className="panel studio-toolbar">
        <div className="studio-tabs" role="tablist">
          {[
            { id: "manager", label: "1. Dataset Manager", icon: Database },
            { id: "profiling", label: "2. Data Profiling", icon: FileSpreadsheet },
            { id: "training", label: "3. Task & ML Studio", icon: Cpu },
            { id: "dashboard", label: "4. Dynamic Dashboard", icon: Layers },
            { id: "predict", label: "5. Prediction Studio", icon: Play },
          ].map(({ id, label, icon: Icon }) => (
            <button
              key={id}
              type="button"
              role="tab"
              aria-selected={tab === id}
              className={`studio-tab${tab === id ? " active" : ""}`}
              disabled={id !== "manager" && !activeUploadedId}
              onClick={() => setTab(id as StudioTab)}
            >
              <Icon size={15} /> {label}
            </button>
          ))}
        </div>

        {datasets.length > 0 && (
          <label className="select-inline studio-dataset-picker">
            <span>Active dataset</span>
            <select
              value={activeUploadedId}
              onChange={(e) => selectDataset(e.target.value || DEFAULT_DATASET_ID)}
            >
              <option value="">-- CartSense 100K Default --</option>
              {datasets.map((d) => (
                <option key={d.dataset_id} value={d.dataset_id}>
                  {d.name} ({d.row_count.toLocaleString()} × {d.column_count})
                </option>
              ))}
            </select>
          </label>
        )}
      </section>

      {/* TAB 1: DATASET MANAGER */}
      {tab === "manager" && (
        <div className="page-stack">
          <section className="panel upload-panel">
            <div className="panel-heading">
              <div>
                <h2>Upload CSV or Excel Dataset</h2>
                <p>Each upload receives an isolated dataset ID, artifact directory, and schema configuration (max 50 MB).</p>
              </div>
              <span className="scenario-tag"><UploadCloud size={14} /> .csv / .xlsx / .xls</span>
            </div>
            <div className="upload-controls-row">
              <label className="field">
                <span>Display name (optional)</span>
                <input
                  type="text"
                  placeholder="e.g. Customer Churn Q4"
                  value={customName}
                  onChange={(e) => setCustomName(e.target.value)}
                />
              </label>
              <label className="field">
                <span>Excel sheet name (optional)</span>
                <input
                  type="text"
                  placeholder="Defaults to first sheet"
                  value={sheetName}
                  onChange={(e) => setSheetName(e.target.value)}
                />
              </label>
              <label className="button button-primary upload-file-btn">
                <UploadCloud size={16} />
                {uploading ? "Uploading & Profiling…" : "Choose CSV / Excel File"}
                <input
                  type="file"
                  accept=".csv,.xlsx,.xls"
                  disabled={uploading}
                  onChange={handleFileUpload}
                  className="sr-only"
                />
              </label>
            </div>
          </section>

          <section className="panel table-panel">
            <div className="panel-heading">
              <div>
                <h2>Uploaded Datasets ({datasets.length})</h2>
                <p>Select any dataset to switch the entire CartSense workspace or click Analyze &amp; Train All Models.</p>
              </div>
              {activeUploadedId && (
                <div className="rename-inline">
                  <input
                    type="text"
                    value={editingName}
                    onChange={(e) => setEditingName(e.target.value)}
                    aria-label="Rename active dataset"
                  />
                  <button
                    type="button"
                    className="button button-outline btn-sm"
                    disabled={savingRename || !editingName.trim()}
                    onClick={() => void handleRename()}
                  >
                    <Edit3 size={13} /> Rename
                  </button>
                </div>
              )}
            </div>
            {datasets.length === 0 ? (
              <div className="empty-panel" style={{ border: "none" }}>
                <div className="empty-icon"><Database size={22} /></div>
                <h2>No uploaded datasets yet</h2>
                <p>Upload any CSV or Excel table above (e.g. churn, sales, housing prices, fraud, or time-series) to launch automatic profiling and AutoML.</p>
              </div>
            ) : (
              <div className="table-scroll">
                <table>
                  <thead>
                    <tr>
                      <th>Dataset</th>
                      <th>Format</th>
                      <th>Shape</th>
                      <th>Task</th>
                      <th>Target</th>
                      <th>Model Status</th>
                      <th>Actions</th>
                    </tr>
                  </thead>
                  <tbody>
                    {datasets.map((ds) => (
                      <tr key={ds.dataset_id} className={ds.dataset_id === activeUploadedId ? "active-dataset-row" : ""}>
                        <td>
                          <strong>{ds.name}</strong>
                          <div><small>{ds.original_filename}</small></div>
                        </td>
                        <td>{ds.file_format.toUpperCase()}</td>
                        <td>{ds.row_count.toLocaleString()} × {ds.column_count}</td>
                        <td>{ds.active_task ? TASK_LABELS[ds.active_task] ?? ds.active_task : "Unassigned"}</td>
                        <td>{ds.target_column ?? "—"}</td>
                        <td>{ds.trained ? <span className="best-pill">{ds.selected_model}</span> : (ds.latest_job_status || "Not trained")}</td>
                        <td>
                          <div className="table-actions-row">
                            <button
                              type="button"
                              className="button button-outline btn-sm"
                              onClick={() => { selectDataset(ds.dataset_id); setTab(ds.trained ? "dashboard" : "profiling"); }}
                            >
                              {ds.dataset_id === activeUploadedId ? "Active" : "Switch"}
                            </button>
                            <button
                              type="button"
                              className="button button-primary btn-sm"
                              disabled={jobRunning}
                              onClick={() => void handleOneClickTrain(ds.dataset_id, false)}
                            >
                              <Sparkles size={12} /> Analyze &amp; Train
                            </button>
                            <button
                              type="button"
                              className="icon-button danger-btn"
                              disabled={busy}
                              aria-label={`Delete ${ds.name}`}
                              onClick={() => void handleDelete(ds.dataset_id)}
                            >
                              <Trash2 size={15} />
                            </button>
                          </div>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </section>

          {preview && (
            <section className="panel table-panel">
              <div className="panel-heading">
                <div>
                  <h2>Dataset Preview · {detail?.dataset.name}</h2>
                  <p>Showing first {preview.rows.length} of {(detail?.dataset.row_count ?? preview.rows.length).toLocaleString()} rows</p>
                </div>
              </div>
              <div className="table-scroll">
                <table>
                  <thead>
                    <tr>{preview.columns.map((col) => <th key={col}>{col}</th>)}</tr>
                  </thead>
                  <tbody>
                    {preview.rows.map((row, idx) => (
                      <tr key={idx}>
                        {preview.columns.map((col) => (
                          <td key={col}>{row[col] == null ? <em>null</em> : String(row[col]).slice(0, 48)}</td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </section>
          )}
        </div>
      )}

      {/* TAB 2: AUTOMATIC PROFILING */}
      {tab === "profiling" && detail && (
        <div className="page-stack">
          <section className="metric-grid">
            <MetricCard label="Total Rows" value={detail.profile.row_count.toLocaleString()} note={`${detail.profile.column_count} columns`} icon={Database} tone="violet" />
            <MetricCard label="Numeric Features" value={String(detail.profile.numeric_columns.length)} note={`${detail.profile.boolean_columns.length} boolean`} icon={Cpu} tone="mint" />
            <MetricCard label="Categorical / Date" value={String(detail.profile.categorical_columns.length)} note={`${detail.profile.datetime_columns.length} datetime cols`} icon={FileSpreadsheet} tone="blue" />
            <MetricCard label="Missing Cells" value={`${detail.profile.missing_cell_pct}%`} note={`${detail.profile.total_missing_cells.toLocaleString()} cells`} icon={AlertTriangle} tone="amber" />
            <MetricCard label="Duplicate Rows" value={detail.profile.duplicate_rows.toLocaleString()} note={`${detail.profile.duplicate_pct}% of rows`} icon={Layers} tone="rose" />
          </section>

          <section className="panel table-panel">
            <div className="panel-heading">
              <div>
                <h2>Column Profiling &amp; Outlier Analysis</h2>
                <p>Automatically inferred data roles, missingness, cardinality, IQR outliers, constant/high-cardinality checks, and statistical summaries.</p>
              </div>
            </div>
            <div className="table-scroll">
              <table>
                <thead>
                  <tr>
                    <th>Column</th>
                    <th>Role</th>
                    <th>Missing</th>
                    <th>Unique</th>
                    <th>IQR Outliers</th>
                    <th>Summary</th>
                  </tr>
                </thead>
                <tbody>
                  {detail.profile.columns.map((col) => (
                    <tr key={col.name}>
                      <td><strong>{col.name}</strong></td>
                      <td><span className="best-pill">{col.inferred_role}</span></td>
                      <td>{col.missing_count} ({col.missing_pct}%)</td>
                      <td>{col.unique_count} ({col.unique_pct}%)</td>
                      <td>{col.outliers_iqr_count} ({col.outliers_iqr_pct}%)</td>
                      <td>
                        {col.inferred_role === "numeric" && col.stats
                          ? `min ${col.stats.min} · med ${col.stats.median} · mean ${col.stats.mean} · max ${col.stats.max}`
                          : col.top_values
                            ? col.top_values.slice(0, 3).map((t) => `${t.value} (${t.count})`).join(", ")
                            : col.sample_values.slice(0, 2).join(", ")}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>

          <section className="dashboard-grid">
            <div className="panel table-panel">
              <div className="panel-heading">
                <div>
                  <h2>Target Column Candidates</h2>
                  <p>Ranked columns suitable for supervised or forecasting objectives</p>
                </div>
              </div>
              <div className="table-scroll">
                <table>
                  <thead><tr><th>Column</th><th>Tasks</th><th>Confidence</th><th>Reason</th></tr></thead>
                  <tbody>
                    {detail.profile.target_candidates.map((cand) => (
                      <tr key={cand.column}>
                        <td><strong>{cand.column}</strong></td>
                        <td>{cand.suitable_tasks.join(", ")}</td>
                        <td>{Math.round(cand.confidence * 100)}%</td>
                        <td style={{ whiteSpace: "normal", minWidth: 220 }}>{cand.reason}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>

            <div className="panel table-panel">
              <div className="panel-heading">
                <div>
                  <h2>Strong Numeric Correlations</h2>
                  <p>Pairs with |Pearson r| &gt;= 0.25</p>
                </div>
              </div>
              <div className="table-scroll">
                <table>
                  <thead><tr><th>Feature A</th><th>Feature B</th><th>Pearson r</th></tr></thead>
                  <tbody>
                    {detail.profile.correlations.strong_pairs.length === 0 ? (
                      <tr><td colSpan={3}>No linear numeric pairs with |r| &gt;= 0.25 found.</td></tr>
                    ) : (
                      detail.profile.correlations.strong_pairs.map((p, idx) => (
                        <tr key={idx}>
                          <td><strong>{p.feature_a}</strong></td>
                          <td>{p.feature_b}</td>
                          <td>{p.correlation.toFixed(3)}</td>
                        </tr>
                      ))
                    )}
                  </tbody>
                </table>
              </div>
            </div>
          </section>
        </div>
      )}

      {/* TAB 3: TASK & ALGORITHM STUDIO */}
      {tab === "training" && detail && (
        <div className="page-stack">
          <section className="dashboard-grid">
            <div className="panel">
              <div className="panel-heading">
                <div>
                  <h2>Confirm ML Task &amp; Target</h2>
                  <p>Review recommended tasks or override target, datetime, and excluded columns before training.</p>
                </div>
              </div>

              <div className="studio-form-stack">
                <label className="field">
                  <span>ML Task</span>
                  <select value={taskType} onChange={(e) => void handleAnalyzeTask(e.target.value, targetCol, datetimeCol)}>
                    {Object.entries(TASK_LABELS).map(([k, lbl]) => (
                      <option key={k} value={k}>{lbl}</option>
                    ))}
                  </select>
                </label>

                {(taskType === "classification" || taskType === "regression" || taskType === "time_series") && (
                  <label className="field">
                    <span>Target Column</span>
                    <select value={targetCol} onChange={(e) => void handleAnalyzeTask(taskType, e.target.value, datetimeCol)}>
                      <option value="">Select target column…</option>
                      {columnNames.map((col) => (
                        <option key={col} value={col}>{col}</option>
                      ))}
                    </select>
                  </label>
                )}

                {(taskType === "time_series" || dtCols.length > 0) && (
                  <label className="field">
                    <span>Datetime Ordering Column {taskType === "time_series" ? "(Required)" : "(Optional chronological split)"}</span>
                    <select value={datetimeCol} onChange={(e) => void handleAnalyzeTask(taskType, targetCol, e.target.value)}>
                      <option value="">None</option>
                      {columnNames.map((col) => (
                        <option key={col} value={col}>{col}</option>
                      ))}
                    </select>
                  </label>
                )}

                {taskType === "anomaly_detection" && (
                  <label className="field">
                    <span>Optional Binary Evaluation Label (not used for training)</span>
                    <select value={anomalyLabelCol} onChange={(e) => setAnomalyLabelCol(e.target.value)}>
                      <option value="">None (unsupervised only)</option>
                      {columnNames.map((col) => (
                        <option key={col} value={col}>{col}</option>
                      ))}
                    </select>
                  </label>
                )}

                {(taskType === "classification" || taskType === "regression") && (
                  <label className="field">
                    <span>Optuna Tuning Trials per Model</span>
                    <select value={tuningTrials} onChange={(e) => setTuningTrials(Number(e.target.value))}>
                      {[1, 2, 3, 5].map((n) => <option key={n} value={n}>{n} trials</option>)}
                    </select>
                  </label>
                )}

                {taskType === "time_series" && (
                  <label className="field">
                    <span>Forecast Horizon (steps ahead)</span>
                    <input type="number" min={1} max={60} value={forecastHorizon} onChange={(e) => setForecastHorizon(Number(e.target.value))} />
                  </label>
                )}

                {taskType !== "time_series" && (
                  <div className="field">
                    <span>Excluded Columns (leakage / IDs)</span>
                    <div className="checkbox-pill-grid">
                      {columnNames.filter((c) => c !== targetCol).map((col) => {
                        const checked = excludedCols.includes(col);
                        return (
                          <label key={col} className={`checkbox-pill${checked ? " active" : ""}`}>
                            <input
                              type="checkbox"
                              checked={checked}
                              onChange={() =>
                                setExcludedCols((prev) =>
                                  prev.includes(col) ? prev.filter((x) => x !== col) : [...prev, col],
                                )
                              }
                            />
                            <span>{col}</span>
                          </label>
                        );
                      })}
                    </div>
                  </div>
                )}
              </div>
            </div>

            <div className="panel">
              <div className="panel-heading">
                <div>
                  <h2>Task Diagnostics &amp; Algorithm Recommender</h2>
                  <p>Explanations for why tasks and algorithms were recommended or skipped.</p>
                </div>
              </div>

              <div className="task-diag-list">
                {taskDetection?.recommended_tasks.map((rec) => (
                  <div key={rec.task} className={`diag-item${rec.task === taskType ? " selected" : ""}`}>
                    <div>
                      <strong>{TASK_LABELS[rec.task] ?? rec.task}</strong>
                      <span className="best-pill">{Math.round(rec.confidence * 100)}% fit</span>
                    </div>
                    <p>{rec.why}</p>
                  </div>
                ))}
                {taskDetection?.unsuitable_tasks.map((un) => (
                  <div key={un.task} className="diag-item unsuitable">
                    <div>
                      <strong>{TASK_LABELS[un.task] ?? un.task}</strong>
                      <small>Not recommended</small>
                    </div>
                    <p>{un.reason}</p>
                  </div>
                ))}
              </div>

              <div className="algo-list">
                <strong className="algo-list-title">Algorithms for {TASK_LABELS[taskType] ?? taskType}</strong>
                {recommendations.map((algo) => {
                  const checked = selectedAlgos.includes(algo.id);
                  return (
                    <label key={algo.id} className={`algo-row${!algo.suitable ? " disabled" : ""}`}>
                      <input
                        type="checkbox"
                        disabled={!algo.suitable}
                        checked={checked}
                        onChange={() =>
                          setSelectedAlgos((prev) =>
                            prev.includes(algo.id) ? prev.filter((x) => x !== algo.id) : [...prev, algo.id],
                          )
                        }
                      />
                      <div>
                        <strong>{algo.label}</strong> {algo.recommended && <span className="best-pill">Recommended</span>}
                        <p>{algo.reason}</p>
                      </div>
                    </label>
                  );
                })}
              </div>

              <button
                type="button"
                className="button button-primary full-button"
                disabled={jobRunning || selectedAlgos.length === 0}
                onClick={() => void handleOneClickTrain(activeUploadedId, true)}
              >
                <Sparkles size={15} /> {jobRunning ? "AutoML Running…" : `Analyze & Train ${selectedAlgos.length} Selected Model(s)`}
              </button>
            </div>
          </section>
        </div>
      )}

      {/* TAB 4: DYNAMIC DASHBOARD */}
      {tab === "dashboard" && dashboard && (
        <div className="page-stack">
          <div className="notice">
            <span className="notice-icon"><Sparkles size={16} /></span>
            <span>
              <strong>{dashboard.domain.label}</strong> · Task: <strong>{TASK_LABELS[dashboard.task_type] ?? dashboard.task_type}</strong>
              {dashboard.target_column ? ` · Target: ${dashboard.target_column}` : ""}
              {dashboard.selected_model ? ` · Best Model: ${dashboard.selected_model}` : ""}
            </span>
          </div>

          <section className="metric-grid">
            {dashboard.kpis.map((kpi, idx) => (
              <MetricCard
                key={idx}
                label={kpi.label}
                value={kpi.value}
                note={kpi.note}
                icon={idx % 2 === 0 ? Layers : Database}
                tone={(kpi.tone as any) || "violet"}
              />
            ))}
          </section>

          {dashboard.charts.length > 0 && (
            <section className="dashboard-grid">
              {dashboard.charts.map((chart) => (
                <DynamicChartCard key={chart.id} chart={chart} />
              ))}
            </section>
          )}

          {dashboard.trained && dashboard.models.length > 0 && (
            <section className="panel table-panel">
              <div className="panel-heading">
                <div>
                  <h2>Model Comparison ({TASK_LABELS[dashboard.task_type] ?? dashboard.task_type})</h2>
                  <p>Task-appropriate evaluation metrics · Split: {dashboard.split_summary?.strategy}</p>
                </div>
              </div>
              <div className="table-scroll">
                <table>
                  <thead>
                    <tr>
                      <th>Algorithm</th>
                      {dashboard.task_type === "classification" && (<><th>Accuracy</th><th>Precision</th><th>Recall</th><th>F1 Score</th><th>ROC-AUC</th><th>PR-AUC</th></>)}
                      {dashboard.task_type === "regression" && (<><th>MAE</th><th>MSE</th><th>RMSE</th><th>R²</th></>)}
                      {dashboard.task_type === "clustering" && (<><th>Clusters</th><th>Silhouette</th><th>Davies-Bouldin</th><th>Calinski-Harabasz</th><th>Noise</th></>)}
                      {dashboard.task_type === "time_series" && (<><th>MAE</th><th>RMSE</th><th>MAPE (%)</th></>)}
                      {dashboard.task_type === "anomaly_detection" && (<><th>Anomalies</th><th>Rate</th><th>Score P95</th><th>Precision</th><th>Recall</th></>)}
                      <th>Time (s)</th>
                    </tr>
                  </thead>
                  <tbody>
                    {dashboard.models.map((m) => (
                      <tr key={m.name} className={m.name === dashboard.selected_model ? "active-dataset-row" : ""}>
                        <td>
                          <strong>{m.label}</strong> {m.name === dashboard.selected_model && <span className="best-pill">Selected</span>}
                        </td>
                        {dashboard.task_type === "classification" && (
                          <>
                            <td>{m.metrics.accuracy}</td>
                            <td>{m.metrics.precision}</td>
                            <td>{m.metrics.recall}</td>
                            <td>{m.metrics.f1_score}</td>
                            <td>{m.metrics.roc_auc ?? "—"}</td>
                            <td>{m.metrics.pr_auc ?? "—"}</td>
                          </>
                        )}
                        {dashboard.task_type === "regression" && (
                          <>
                            <td>{m.metrics.mae}</td>
                            <td>{m.metrics.mse}</td>
                            <td>{m.metrics.rmse}</td>
                            <td>{m.metrics.r2}</td>
                          </>
                        )}
                        {dashboard.task_type === "clustering" && (
                          <>
                            <td>{m.metrics.n_clusters}</td>
                            <td>{m.metrics.silhouette_score}</td>
                            <td>{m.metrics.davies_bouldin ?? "—"}</td>
                            <td>{m.metrics.calinski_harabasz ?? "—"}</td>
                            <td>{m.metrics.noise_points}</td>
                          </>
                        )}
                        {dashboard.task_type === "time_series" && (
                          <>
                            <td>{m.metrics.mae}</td>
                            <td>{m.metrics.rmse}</td>
                            <td>{m.metrics.mape}%</td>
                          </>
                        )}
                        {dashboard.task_type === "anomaly_detection" && (
                          <>
                            <td>{m.metrics.anomaly_count}</td>
                            <td>{(m.metrics.anomaly_rate * 100).toFixed(2)}%</td>
                            <td>{m.metrics.score_p95}</td>
                            <td>{m.metrics.precision ?? "—"}</td>
                            <td>{m.metrics.recall ?? "—"}</td>
                          </>
                        )}
                        <td>{m.metrics.training_time_seconds}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </section>
          )}

          <section className="dashboard-grid">
            {dashboard.feature_importance.length > 0 && (
              <ChartPanel title="Feature Importance" description={`Global drivers for ${dashboard.selected_model}`}>
                <div className="chart-area">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={dashboard.feature_importance.slice(0, 10)} layout="vertical" margin={{ top: 4, right: 18, left: 40, bottom: 0 }}>
                      <CartesianGrid horizontal={false} stroke="#D8D1C7" />
                      <XAxis type="number" tickFormatter={(v: number) => `${Math.round(v * 100)}%`} tick={{ fill: "#6E737D", fontSize: 10 }} />
                      <YAxis type="category" dataKey="feature" width={110} tick={{ fill: "#3D4048", fontSize: 10 }} />
                      <Tooltip formatter={(v: number) => `${(v * 100).toFixed(1)}%`} />
                      <Bar dataKey="importance" fill="#FF5A1F" radius={[0, 6, 6, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </ChartPanel>
            )}

            <div className="panel">
              <div className="panel-heading">
                <div>
                  <h2>Dataset-Grounded AI Insights</h2>
                  <p>Observed statistical patterns, distributions, relationships, and caveats</p>
                </div>
                <span className="insight-badge"><Sparkles size={11} /> Grounded</span>
              </div>
              <div className="grounded-insights-grid">
                {[
                  { title: "Patterns", items: dashboard.insights.patterns },
                  { title: "Distributions & Outliers", items: dashboard.insights.distributions },
                  { title: "Feature Relationships", items: dashboard.insights.relationships },
                  { title: "Model Performance & Limitations", items: [...dashboard.insights.model_performance, ...dashboard.insights.limitations] },
                ].map((sec) => (
                  <div key={sec.title} className="insight-section-box">
                    <strong>{sec.title}</strong>
                    <ul>{sec.items.map((line, i) => <li key={i}>{line}</li>)}</ul>
                  </div>
                ))}
              </div>
            </div>
          </section>
        </div>
      )}

      {/* TAB 5: DYNAMIC PREDICTION STUDIO */}
      {tab === "predict" && dashboard && (
        <div className="simulator-layout">
          <form className="panel simulator-form" onSubmit={handlePredict}>
            <div className="panel-heading">
              <div>
                <h2>Dynamic Prediction Studio · {dashboard.name}</h2>
                <p>Inputs generated directly from the trained model&apos;s feature schema ({TASK_LABELS[dashboard.task_type] ?? dashboard.task_type}).</p>
              </div>
            </div>

            {!dashboard.trained ? (
              <div className="empty-panel" style={{ border: "none" }}>
                <h2>Models Not Trained Yet</h2>
                <p>Click &ldquo;Analyze &amp; Train All Models&rdquo; to build predictive models for this dataset.</p>
                <button type="button" className="button button-primary" disabled={jobRunning} onClick={() => void handleOneClickTrain(activeUploadedId, false)}>Analyze &amp; Train All Models</button>
              </div>
            ) : (
              <>
                <div className="form-grid" style={{ marginBottom: 14 }}>
                  <label className="field">
                    <span>Model</span>
                    <select value={predModel} onChange={(e) => setPredModel(e.target.value)}>
                      {dashboard.models.map((m) => (
                        <option key={m.name} value={m.name}>{m.label}{m.name === dashboard.selected_model ? " (Selected)" : ""}</option>
                      ))}
                    </select>
                  </label>
                </div>

                <div className="form-grid">
                  {dashboard.feature_schema.map((field) => (
                    <label key={field.name} className="field">
                      <span>{field.name}</span>
                      {field.options ? (
                        <select
                          value={String(predInputs[field.name] ?? field.default ?? "")}
                          onChange={(e) => setPredInputs({ ...predInputs, [field.name]: e.target.value })}
                        >
                          {field.options.map((opt) => (
                            <option key={opt} value={opt}>{opt}</option>
                          ))}
                        </select>
                      ) : (
                        <input
                          type={field.kind === "numeric" ? "number" : "text"}
                          step="any"
                          value={predInputs[field.name] ?? ""}
                          onChange={(e) => setPredInputs({ ...predInputs, [field.name]: e.target.value })}
                          required
                        />
                      )}
                    </label>
                  ))}
                </div>

                <div className="simulator-submit-row">
                  <button type="submit" className="button button-primary" disabled={predicting}>
                    <Sparkles size={15} /> {predicting ? "Running Inference…" : "Run Prediction"}
                  </button>
                  <span className="model-chip">Preprocessed with fitted training pipeline</span>
                </div>
              </>
            )}
          </form>

          <aside className="panel result-panel">
            <div className="panel-heading">
              <div>
                <h2>Prediction Output</h2>
                <p>Task-specific inference and local SHAP attribution</p>
              </div>
            </div>
            {!predResult ? (
              <div className="result-empty">
                <div className="result-orb"><Play size={20} /></div>
                <strong>Ready for inference</strong>
                <span>Submit feature inputs to score using the saved model pipeline.</span>
              </div>
            ) : (
              <div className="result-content" style={{ textAlign: "left" }}>
                <span className="result-class positive">{TASK_LABELS[predResult.task_type] ?? predResult.task_type}</span>
                <p style={{ fontWeight: 700, fontSize: 15, marginTop: 10 }}>{predResult.summary}</p>

                {predResult.probabilities && Object.keys(predResult.probabilities).length > 0 && (
                  <div className="explanation-box">
                    <strong>Class Probabilities</strong>
                    <ul>
                      {Object.entries(predResult.probabilities).map(([cls, prob]) => (
                        <li key={cls}><span>{cls}</span><b>{(Number(prob) * 100).toFixed(1)}%</b></li>
                      ))}
                    </ul>
                  </div>
                )}

                {predResult.task_type === "regression" && (
                  <div className="explanation-box">
                    <strong>95% Residual Reference Interval</strong>
                    <p>{predResult.interval_low} to {predResult.interval_high} (std = {predResult.uncertainty_std})</p>
                  </div>
                )}

                {predResult.local_explanation?.available && predResult.local_explanation.contributions?.length > 0 && (
                  <div className="explanation-box">
                    <strong>Local Attributions ({predResult.local_explanation.method})</strong>
                    <ul>
                      {predResult.local_explanation.contributions.map((c: { feature: string; contribution: number }) => (
                        <li key={c.feature}><span>{c.feature}</span><b>{c.contribution >= 0 ? "+" : ""}{c.contribution.toFixed(4)}</b></li>
                      ))}
                    </ul>
                  </div>
                )}

                <small className="prediction-id">
                  Prediction #{predResult.prediction_id} · {predResult.model} · {predResult.inference_latency_ms} ms
                </small>
              </div>
            )}
          </aside>
        </div>
      )}
    </div>
  );
}
