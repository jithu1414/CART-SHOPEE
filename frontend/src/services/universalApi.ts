const API_BASE = import.meta.env.VITE_API_BASE_URL ?? "http://localhost:8000";

export interface UniversalDatasetSummary {
  dataset_id: string;
  name: string;
  original_filename: string;
  file_format: string;
  file_size_bytes: number;
  sha256?: string;
  row_count: number;
  column_count: number;
  sheet_name: string | null;
  available_sheets?: string[];
  active_task: string | null;
  target_column: string | null;
  datetime_column: string | null;
  excluded_columns: string[];
  active_run_id?: string | null;
  trained?: boolean;
  selected_model?: string | null;
  latest_job_status?: string | null;
  created_at: string;
}

export interface ColumnProfile {
  name: string;
  dtype: string;
  inferred_role: string;
  missing_count: number;
  missing_pct: number;
  unique_count: number;
  unique_pct: number;
  sample_values: string[];
  outliers_iqr_count: number;
  outliers_iqr_pct: number;
  stats: Record<string, any> | null;
  top_values: Array<{ value: string; count: number; share: number }> | null;
  histogram: Array<{ range: string; from: number; to: number; count: number }> | null;
}

export interface ImbalanceSummary {
  column: string;
  is_imbalanced: boolean;
  imbalance_ratio: number;
  majority_class: string;
  minority_class: string;
  classes: Array<{ label: string; count: number; pct: number }>;
}

export interface DatasetProfile {
  row_count: number;
  column_count: number;
  duplicate_rows: number;
  duplicate_pct: number;
  total_missing_cells: number;
  missing_cell_pct: number;
  numeric_columns: string[];
  categorical_columns: string[];
  datetime_columns: string[];
  boolean_columns: string[];
  identifier_candidates: string[];
  constant_columns?: string[];
  high_cardinality_columns?: string[];
  imbalance_summary?: ImbalanceSummary | null;
  columns: ColumnProfile[];
  correlations: {
    labels: string[];
    matrix: number[][];
    strong_pairs: Array<{ feature_a: string; feature_b: string; correlation: number }>;
  };
  target_candidates: Array<{
    column: string;
    inferred_role: string;
    unique_count: number;
    missing_pct: number;
    suitable_tasks: string[];
    confidence: number;
    reason: string;
  }>;
  domain_hints: { domain: string; label: string };
}

export interface TaskDetection {
  recommended_tasks: Array<{
    task: string;
    task_subtype?: string | null;
    confidence: number;
    target_column?: string | null;
    datetime_column?: string | null;
    why: string;
  }>;
  unsuitable_tasks: Array<{ task: string; reason: string }>;
  suggested_task: string | null;
  suggested_target: string | null;
  suggested_datetime: string | null;
  requires_user_confirmation: boolean;
  usable_feature_count: number;
  excluded_id_candidates: string[];
}

export interface AlgorithmRecommendation {
  id: string;
  label: string;
  suitable: boolean;
  recommended: boolean;
  reason: string;
  skipped_reason: string | null;
}

export interface FeatureSchemaField {
  name: string;
  kind: "numeric" | "categorical" | "boolean" | "datetime";
  default: any;
  min: any;
  max: any;
  options: string[] | null;
}

export interface ExplainabilityPayload {
  available?: boolean;
  method?: string;
  sample_size?: number;
  global_shap?: Array<{ feature: string; mean_abs_shap: number }>;
  dependence?: Array<{
    feature: string;
    points: Array<{ x: number; shap: number }>;
  }>;
  note?: string;
}

export interface ScoreExplanation {
  available: boolean;
  summary?: string;
  selected_model?: string;
  selection_basis?: string;
  metric_formula?: string | null;
  train_vs_validation?: string;
  generalization_gap?: number | null;
  fit_diagnosis?: string | null;
  diagnosis_note?: string;
  hyperparameters?: Record<string, any>;
  non_causal_note?: string;
}

export interface ResidualAnalysis {
  mean_residual: number;
  std_residual: number;
  histogram: Array<{ range: string; count: number }>;
  sample_points: Array<{ actual: number; predicted: number; residual: number }>;
}

export interface UniversalDashboard {
  dataset_id: string;
  name: string;
  domain: { domain: string; label: string };
  task_type: string;
  target_column: string | null;
  datetime_column: string | null;
  active_run_id?: string | null;
  run_created_at?: string | null;
  kpis: Array<{ label: string; value: string; note: string; tone: string }>;
  charts: Array<{
    id: string;
    title: string;
    subtitle: string;
    kind: "bar" | "scatter" | "cluster_scatter" | "area" | "forecast";
    data: Array<Record<string, any>>;
    x_key: string;
    y_keys: string[];
    x_label?: string;
    y_label?: string;
  }>;
  correlations: DatasetProfile["correlations"];
  imbalance_summary?: ImbalanceSummary | null;
  constant_columns?: string[];
  high_cardinality_columns?: string[];
  trained: boolean;
  selected_model: string | null;
  best_model: any;
  models: Array<{
    name: string;
    label: string;
    selection_score: number;
    best_params: Record<string, any>;
    feature_importance: Array<{ feature: string; importance: number }>;
    metrics: Record<string, any>;
  }>;
  split_summary: Record<string, any>;
  feature_importance: Array<{ feature: string; importance: number }>;
  feature_schema: FeatureSchemaField[];
  explainability?: ExplainabilityPayload;
  residual_analysis?: ResidualAnalysis | null;
  score_explanation?: ScoreExplanation;
  insights: {
    patterns: string[];
    distributions: string[];
    relationships: string[];
    model_performance: string[];
    limitations: string[];
  };
  recent_predictions: Array<{
    id: number;
    model: string;
    task_type: string;
    output: Record<string, any>;
    latency_ms: number;
    created_at: string;
  }>;
}

export interface AutoMLJobStatus {
  dataset_id: string;
  run_id: string;
  status: "queued" | "running" | "completed" | "failed" | "cancelled";
  task_type: string;
  target_column: string | null;
  datetime_column: string | null;
  selected_model?: string | null;
  error_message?: string | null;
  progress: {
    stage?: string;
    percent?: number;
    message?: string;
    steps?: Array<{ id: string; label: string; status: "pending" | "in_progress" | "completed" }>;
    model_statuses?: Record<string, string>;
    cancel_requested?: boolean;
  };
  created_at?: string;
}

export interface TrainingRunHistoryItem {
  run_id: string;
  is_active: boolean;
  status: string;
  task_type: string;
  target_column: string | null;
  datetime_column: string | null;
  selected_model: string | null;
  dataset_sha256?: string | null;
  error_message?: string | null;
  progress?: AutoMLJobStatus["progress"];
  split_summary?: Record<string, any>;
  models_summary: Array<{
    name: string;
    label: string;
    selection_score: number;
    metrics: Record<string, any>;
  }>;
  created_at: string;
}

async function req<T>(path: string, init?: RequestInit): Promise<T> {
  const isFormData = init?.body instanceof FormData;
  const response = await fetch(`${API_BASE}${path}`, {
    ...init,
    headers: isFormData
      ? init?.headers
      : { "Content-Type": "application/json", ...init?.headers },
  });
  if (!response.ok) {
    const body = await response.json().catch(() => null);
    throw new Error(body?.detail ?? `Request failed (${response.status})`);
  }
  return response.json() as Promise<T>;
}

export const universalApi = {
  listDatasets: () => req<{ datasets: UniversalDatasetSummary[] }>("/api/datasets"),
  uploadDataset: (file: File, name?: string, sheetName?: string) => {
    const form = new FormData();
    form.append("file", file);
    if (name?.trim()) form.append("name", name.trim());
    if (sheetName?.trim()) form.append("sheet_name", sheetName.trim());
    return req<{
      dataset: UniversalDatasetSummary;
      profile: DatasetProfile;
      task_detection: TaskDetection;
      recommended_algorithms: AlgorithmRecommendation[];
      preview: { columns: string[]; rows: Array<Record<string, any>> };
    }>("/api/datasets/upload", { method: "POST", body: form });
  },
  getDataset: (datasetId: string) =>
    req<{
      dataset: UniversalDatasetSummary;
      profile: DatasetProfile;
      task_detection: TaskDetection;
      recommended_algorithms: AlgorithmRecommendation[];
      latest_run: Record<string, any> | null;
    }>(`/api/datasets/${encodeURIComponent(datasetId)}`),
  patchDataset: (
    datasetId: string,
    payload: {
      name?: string;
      active_task?: string | null;
      target_column?: string | null;
      datetime_column?: string | null;
      excluded_columns?: string[];
    },
  ) =>
    req<{
      dataset: UniversalDatasetSummary;
      profile: DatasetProfile;
      task_detection: TaskDetection;
      recommended_algorithms: AlgorithmRecommendation[];
    }>(`/api/datasets/${encodeURIComponent(datasetId)}`, {
      method: "PATCH",
      body: JSON.stringify(payload),
    }),
  previewDataset: (datasetId: string, limit = 50) =>
    req<{ columns: string[]; rows: Array<Record<string, any>>; row_count: number; column_count: number }>(
      `/api/datasets/${encodeURIComponent(datasetId)}/preview?limit=${limit}`,
    ),
  analyzeTasks: (
    datasetId: string,
    payload: { task_type?: string | null; target_column?: string | null; datetime_column?: string | null },
  ) =>
    req<{
      task_detection: TaskDetection;
      selected_task: string | null;
      target_column: string | null;
      datetime_column: string | null;
      recommended_algorithms: AlgorithmRecommendation[];
    }>(`/api/datasets/${encodeURIComponent(datasetId)}/tasks/analyze`, {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  train: (
    datasetId: string,
    payload: {
      task_type: string;
      target_column?: string | null;
      datetime_column?: string | null;
      excluded_columns?: string[];
      algorithms?: string[];
      tuning_trials?: number;
      forecast_horizon?: number;
      anomaly_label_column?: string | null;
    },
  ) =>
    req<{ dataset: UniversalDatasetSummary; run: Record<string, any> }>(
      `/api/datasets/${encodeURIComponent(datasetId)}/train`,
      { method: "POST", body: JSON.stringify(payload) },
    ),
  analyzeTrain: (
    datasetId: string,
    payload?: {
      task_type?: string | null;
      target_column?: string | null;
      datetime_column?: string | null;
      excluded_columns?: string[];
      algorithms?: string[];
      tuning_trials?: number;
      forecast_horizon?: number;
      anomaly_label_column?: string | null;
    },
  ) =>
    req<AutoMLJobStatus>(`/api/datasets/${encodeURIComponent(datasetId)}/analyze-train`, {
      method: "POST",
      body: JSON.stringify(payload ?? {}),
    }),
  getLatestJob: (datasetId: string) =>
    req<{ job: AutoMLJobStatus | null }>(`/api/datasets/${encodeURIComponent(datasetId)}/jobs/latest`),
  getJobStatus: (datasetId: string, runId: string) =>
    req<AutoMLJobStatus>(
      `/api/datasets/${encodeURIComponent(datasetId)}/jobs/${encodeURIComponent(runId)}`,
    ),
  cancelJob: (datasetId: string, runId: string) =>
    req<AutoMLJobStatus>(
      `/api/datasets/${encodeURIComponent(datasetId)}/jobs/${encodeURIComponent(runId)}/cancel`,
      { method: "POST" },
    ),
  listRuns: (datasetId: string) =>
    req<{ dataset_id: string; active_run_id: string | null; runs: TrainingRunHistoryItem[] }>(
      `/api/datasets/${encodeURIComponent(datasetId)}/runs`,
    ),
  getExplain: (datasetId: string) =>
    req<{
      dataset_id: string;
      run_id: string;
      task_type: string;
      selected_model: string;
      feature_importance: Array<{ feature: string; importance: number }>;
      explainability: ExplainabilityPayload;
      score_explanation: ScoreExplanation;
      residual_analysis?: ResidualAnalysis | null;
    }>(`/api/datasets/${encodeURIComponent(datasetId)}/explain`),
  getDashboard: (datasetId: string) =>
    req<UniversalDashboard>(`/api/datasets/${encodeURIComponent(datasetId)}/dashboard`),
  predict: (datasetId: string, features: Record<string, any>, model?: string) =>
    req<Record<string, any>>(`/api/datasets/${encodeURIComponent(datasetId)}/predict`, {
      method: "POST",
      body: JSON.stringify({ model, features }),
    }),
  listPredictions: (datasetId: string) =>
    req<{
      predictions: Array<{
        id: number;
        model: string;
        task_type: string;
        input_features: Record<string, any>;
        output: Record<string, any>;
        latency_ms: number;
        created_at: string;
      }>;
    }>(`/api/datasets/${encodeURIComponent(datasetId)}/predictions`),
  deleteDataset: (datasetId: string) =>
    req<{ deleted: boolean; dataset_id: string }>(`/api/datasets/${encodeURIComponent(datasetId)}`, {
      method: "DELETE",
    }),
  reportUrl: (datasetId: string) => `${API_BASE}/api/datasets/${encodeURIComponent(datasetId)}/report`,
};
