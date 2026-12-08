import { useEffect, useMemo, useState, type ChangeEvent, type DragEvent } from "react";
import {
  CheckCircle2, ChevronDown, ChevronRight, Database, FileSpreadsheet,
  Play, Sparkles, Trash2, UploadCloud,
} from "lucide-react";
import { useNavigate } from "react-router-dom";
import PageHeading from "../components/PageHeading";
import { DEFAULT_DATASET_ID, useWorkspace } from "../context/WorkspaceContext";
import {
  universalApi,
  type AlgorithmRecommendation,
  type TaskDetection,
} from "../services/universalApi";

const TASK_LABELS: Record<string, string> = {
  classification: "Classification",
  regression: "Regression",
  clustering: "Clustering",
  time_series: "Time-Series Forecasting",
  anomaly_detection: "Anomaly Detection",
};

function formatFileSize(bytes: number) {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

export default function DatasetStudio() {
  const navigate = useNavigate();
  const {
    activeDatasetId,
    isDefaultWorkspace,
    datasets,
    activeDetail: detail,
    activePreview: preview,
    activeJob,
    selectDataset,
    refreshDatasets,
    refreshActiveWorkspace,
    startOneClickAutoML,
  } = useWorkspace();

  const [dragging, setDragging] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  const [advancedOpen, setAdvancedOpen] = useState(false);

  // Advanced manual overrides
  const [editingName, setEditingName] = useState("");
  const [taskType, setTaskType] = useState<string>("classification");
  const [targetCol, setTargetCol] = useState<string>("");
  const [datetimeCol, setDatetimeCol] = useState<string>("");
  const [excludedCols, setExcludedCols] = useState<string[]>([]);
  const [selectedAlgos, setSelectedAlgos] = useState<string[]>([]);
  const [tuningTrials, setTuningTrials] = useState<number>(2);
  const [recommendations, setRecommendations] = useState<AlgorithmRecommendation[]>([]);
  const [taskDetection, setTaskDetection] = useState<TaskDetection | null>(null);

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

  const activeUploadedId = !isDefaultWorkspace ? activeDatasetId : "";
  const jobRunning = activeJob?.status === "queued" || activeJob?.status === "running";

  async function uploadFile(file: File) {
    setUploading(true);
    setError("");
    setNotice("");
    try {
      const res = await universalApi.uploadDataset(file);
      setNotice(`Uploaded "${res.dataset.name}" (${res.dataset.row_count.toLocaleString()} rows × ${res.dataset.column_count} columns).`);
      await refreshDatasets(res.dataset.dataset_id);
      selectDataset(res.dataset.dataset_id);
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Upload failed.");
    } finally {
      setUploading(false);
    }
  }

  function handleFileInput(event: ChangeEvent<HTMLInputElement>) {
    const file = event.target.files?.[0];
    if (file) void uploadFile(file);
    event.target.value = "";
  }

  function handleDrop(event: DragEvent<HTMLDivElement>) {
    event.preventDefault();
    setDragging(false);
    const file = event.dataTransfer.files?.[0];
    if (file) void uploadFile(file);
  }

  async function handleStartTraining(datasetIdOverride?: string, useCustom = false) {
    const targetId = datasetIdOverride || activeUploadedId;
    if (!targetId) return;
    setError("");
    const payload = useCustom
      ? {
          task_type: taskType,
          target_column: taskType === "clustering" || taskType === "anomaly_detection" ? null : (targetCol || null),
          datetime_column: datetimeCol || null,
          excluded_columns: excludedCols,
          algorithms: selectedAlgos,
          tuning_trials: tuningTrials,
        }
      : { tuning_trials: tuningTrials };
    const job = await startOneClickAutoML(targetId, payload);
    if (job) navigate("/training-progress");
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
      setError(cause instanceof Error ? cause.message : "Could not analyze task.");
    }
  }

  async function handleRename() {
    if (!activeUploadedId || !editingName.trim()) return;
    setBusy(true);
    setError("");
    try {
      await universalApi.patchDataset(activeUploadedId, { name: editingName.trim() });
      setNotice(`Renamed dataset to "${editingName.trim()}".`);
      await refreshActiveWorkspace();
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Rename failed.");
    } finally {
      setBusy(false);
    }
  }

  async function handleDelete(datasetId: string) {
    setBusy(true);
    setError("");
    try {
      await universalApi.deleteDataset(datasetId);
      setNotice("Dataset removed.");
      if (activeDatasetId === datasetId) selectDataset(DEFAULT_DATASET_ID);
      await refreshDatasets(DEFAULT_DATASET_ID);
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Delete failed.");
    } finally {
      setBusy(false);
    }
  }

  const columnNames = useMemo(() => detail?.profile.columns.map((c) => c.name) ?? [], [detail]);

  return (
    <div className="page-stack">
      <PageHeading
        title="Add your data"
        description="Upload a file and we'll prepare, analyse and train the best models for you."
      />

      {error && <div className="alert error" role="alert">{error}</div>}
      {notice && (
        <div className="callout callout-green" role="status">
          <CheckCircle2 size={17} />
          <span>{notice}</span>
        </div>
      )}

      {/* Main 2-Column Clean Layout Matching Reference */}
      <div className="add-data-layout">
        <div className="form-stack">
          <section className="panel" style={{ padding: 16 }}>
            <div
              className={`dropzone${dragging ? " dragging" : ""}`}
              onDragOver={(e) => { e.preventDefault(); setDragging(true); }}
              onDragLeave={() => setDragging(false)}
              onDrop={handleDrop}
            >
              <div className="dropzone-icon"><UploadCloud size={22} /></div>
              <strong style={{ fontSize: 16 }}>Drop your file here</strong>
              <p style={{ margin: 0, color: "#8E95A0", fontSize: 12 }}>
                CSV, Excel (.xlsx, .xls) - up to 50 MB
              </p>
              <label className="button button-primary" style={{ marginTop: 4, cursor: "pointer" }}>
                {uploading ? "Checking your file…" : "Choose a file"}
                <input
                  type="file"
                  accept=".csv,.xlsx,.xls"
                  disabled={uploading}
                  onChange={handleFileInput}
                  className="sr-only"
                />
              </label>
            </div>
          </section>

          <section className="panel" style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 14, padding: "14px 18px" }}>
            <div style={{ display: "flex", alignItems: "center", gap: 12 }}>
              <div className="action-card-icon"><Database size={18} /></div>
              <div>
                <strong style={{ display: "block", fontSize: 13 }}>Want to try it?</strong>
                <span style={{ fontSize: 12, color: "#626872" }}>Use the demo dataset (100,000 sessions).</span>
              </div>
            </div>
            <button
              type="button"
              className={`button ${isDefaultWorkspace ? "button-primary" : "button-outline"} btn-sm`}
              onClick={() => {
                selectDataset(DEFAULT_DATASET_ID);
                setNotice("Switched to Demo Data (100,000 synthetic sessions).");
              }}
            >
              {isDefaultWorkspace ? "Using Demo Data" : "Use Demo Data"}
            </button>
          </section>
        </div>

        <section className="panel">
          <div className="panel-heading">
            <h2>What happens after you upload?</h2>
          </div>
          <div className="numbered-steps">
            <div className="numbered-step">
              <span className="step-num">1</span>
              <div>
                <strong>We check your data</strong>
                <p>Missing values, duplicates, and column types.</p>
              </div>
            </div>
            <div className="numbered-step">
              <span className="step-num">2</span>
              <div>
                <strong>We identify the task</strong>
                <p>Classification, regression, clustering, and more.</p>
              </div>
            </div>
            <div className="numbered-step">
              <span className="step-num">3</span>
              <div>
                <strong>We train suitable models</strong>
                <p>XGBoost, CatBoost, AdaBoost, and others.</p>
              </div>
            </div>
            <div className="numbered-step">
              <span className="step-num">4</span>
              <div>
                <strong>We show your results</strong>
                <p>Dashboard, predictions, and simple insights.</p>
              </div>
            </div>
          </div>
        </section>
      </div>

      {/* Selected Uploaded Dataset Ready Banner */}
      {detail && (
        <section className="panel" style={{ display: "flex", flexWrap: "wrap", alignItems: "center", justifyContent: "space-between", gap: 16 }}>
          <div style={{ display: "flex", alignItems: "center", gap: 12 }}>
            <div className="action-card-icon"><FileSpreadsheet size={18} /></div>
            <div>
              <strong style={{ display: "block", fontSize: 15 }}>{detail.dataset.name}</strong>
              <span style={{ fontSize: 12, color: "#626872" }}>
                {formatFileSize(detail.dataset.file_size_bytes)} · {detail.profile.row_count.toLocaleString()} rows × {detail.profile.column_count} columns · Target: {detail.dataset.target_column ?? detail.task_detection.suggested_target ?? "Auto"} · {detail.profile.missing_cell_pct}% missing
              </span>
            </div>
          </div>
          <button
            type="button"
            className="button button-primary"
            disabled={jobRunning}
            onClick={() => void handleStartTraining(detail.dataset.dataset_id, false)}
          >
            <Play size={15} /> {jobRunning ? "Training…" : "Start training"}
          </button>
        </section>
      )}

      {/* Expandable Saved Datasets + Advanced Overrides */}
      <div className="accordion">
        <button
          type="button"
          className="accordion-trigger"
          aria-expanded={advancedOpen}
          onClick={() => setAdvancedOpen((o) => !o)}
        >
          <span>Manage Uploaded Datasets ({datasets.length}) &amp; Advanced Settings</span>
          {advancedOpen ? <ChevronDown size={16} /> : <ChevronRight size={16} />}
        </button>
        {advancedOpen && (
          <div className="accordion-body">
            {datasets.length === 0 ? (
              <p style={{ margin: 0, color: "#8E95A0", fontSize: 13 }}>No custom datasets uploaded yet.</p>
            ) : (
              <div className="table-scroll">
                <table>
                  <thead>
                    <tr><th>Dataset</th><th>Shape</th><th>Target</th><th>Status</th><th>Actions</th></tr>
                  </thead>
                  <tbody>
                    {datasets.map((ds) => (
                      <tr key={ds.dataset_id} className={ds.dataset_id === activeUploadedId ? "active-dataset-row" : ""}>
                        <td><strong>{ds.name}</strong></td>
                        <td>{ds.row_count.toLocaleString()} × {ds.column_count}</td>
                        <td>{ds.target_column ?? "—"}</td>
                        <td>{ds.trained ? <span className="pill pill-green">{ds.selected_model}</span> : "Not trained"}</td>
                        <td>
                          <div className="table-actions-row">
                            <button type="button" className="button button-outline btn-sm" onClick={() => selectDataset(ds.dataset_id)}>
                              {ds.dataset_id === activeUploadedId ? "Active" : "Select"}
                            </button>
                            <button type="button" className="button button-primary btn-sm" disabled={jobRunning} onClick={() => void handleStartTraining(ds.dataset_id, false)}>
                              <Sparkles size={12} /> Train
                            </button>
                            <button type="button" className="icon-button" disabled={busy} aria-label={`Delete ${ds.name}`} onClick={() => void handleDelete(ds.dataset_id)}>
                              <Trash2 size={14} />
                            </button>
                          </div>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}

            {detail && (
              <>
                <div className="two-col-grid">
                  <div className="form-stack">
                    <div className="field">
                      <span>Rename Dataset</span>
                      <div className="table-actions-row">
                        <input type="text" value={editingName} onChange={(e) => setEditingName(e.target.value)} />
                        <button type="button" className="button button-outline btn-sm" disabled={busy} onClick={() => void handleRename()}>Save</button>
                      </div>
                    </div>

                    <label className="field">
                      <span>Prediction Task</span>
                      <select value={taskType} onChange={(e) => void handleAnalyzeTask(e.target.value, targetCol, datetimeCol)}>
                        {Object.entries(TASK_LABELS).map(([k, lbl]) => <option key={k} value={k}>{lbl}</option>)}
                      </select>
                    </label>

                    {(taskType === "classification" || taskType === "regression" || taskType === "time_series") && (
                      <label className="field">
                        <span>Target Column</span>
                        <select value={targetCol} onChange={(e) => void handleAnalyzeTask(taskType, e.target.value, datetimeCol)}>
                          <option value="">Select target…</option>
                          {columnNames.map((c) => <option key={c} value={c}>{c}</option>)}
                        </select>
                      </label>
                    )}

                    {(taskType === "classification" || taskType === "regression") && (
                      <label className="field">
                        <span>Tuning Trials</span>
                        <select value={tuningTrials} onChange={(e) => setTuningTrials(Number(e.target.value))}>
                          {[1, 2, 3, 5].map((n) => <option key={n} value={n}>{n} trials</option>)}
                        </select>
                      </label>
                    )}
                  </div>

                  <div className="form-stack">
                    <div className="algo-list">
                      <strong style={{ fontSize: 13 }}>Algorithms ({selectedAlgos.length} selected)</strong>
                      {recommendations.map((algo) => (
                        <label key={algo.id} className="algo-row">
                          <input
                            type="checkbox"
                            disabled={!algo.suitable}
                            checked={selectedAlgos.includes(algo.id)}
                            onChange={() =>
                              setSelectedAlgos((prev) =>
                                prev.includes(algo.id) ? prev.filter((x) => x !== algo.id) : [...prev, algo.id],
                              )
                            }
                          />
                          <div>
                            <strong>{algo.label}</strong>
                            <p>{algo.reason}</p>
                          </div>
                        </label>
                      ))}
                    </div>

                    {taskDetection?.unsuitable_tasks.map((un) => (
                      <p key={un.task} style={{ margin: 0, fontSize: 12, color: "#8E95A0" }}>
                        <strong>{TASK_LABELS[un.task] ?? un.task}:</strong> {un.reason}
                      </p>
                    ))}

                    <button
                      type="button"
                      className="button button-primary full-button"
                      disabled={jobRunning || selectedAlgos.length === 0}
                      onClick={() => void handleStartTraining(detail.dataset.dataset_id, true)}
                    >
                      Train Selected Models
                    </button>
                  </div>
                </div>

                {preview && (
                  <div className="table-scroll" style={{ border: "1px solid #ECE6DC", borderRadius: 10 }}>
                    <table>
                      <thead><tr>{preview.columns.map((c) => <th key={c}>{c}</th>)}</tr></thead>
                      <tbody>
                        {preview.rows.slice(0, 8).map((row, i) => (
                          <tr key={i}>{preview.columns.map((c) => <td key={c}>{row[c] == null ? "—" : String(row[c]).slice(0, 36)}</td>)}</tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
              </>
            )}
          </div>
        )}
      </div>
    </div>
  );
}
