const API_BASE = import.meta.env.VITE_API_BASE_URL ?? "http://localhost:8000";

export interface DatasetOverview {
  dataset_name: string;
  dataset_type: "synthetic";
  total_sessions: number;
  abandoned_sessions: number;
  completed_purchases: number;
  abandonment_rate: number;
  purchase_completion_rate: number;
  average_cart_value_inr: number | null;
  duplicate_rows: number;
  missing_cells: number;
  invalid_timestamps: number;
  timestamp_start: string | null;
  timestamp_end: string | null;
  column_count: number;
  dataset_note: string;
  high_risk_sessions?: number;
  potential_nudge_opportunities?: number;
  estimated_profit_inr?: number | null;
  model_trained?: boolean;
  model_metrics?: ModelMetrics | null;
  prediction_count?: number;
  risk_cutoffs?: { low_below: number; high_at_or_above: number };
}

export interface RateRow {
  name: string;
  sessions: number;
  abandonment_rate: number;
}

export interface EdaCharts {
  target_distribution: Array<{ name: string; value: number }>;
  abandonment_by_device: RateRow[];
  abandonment_by_product_category: RateRow[];
  abandonment_by_visitor_type: RateRow[];
  abandonment_by_traffic_source: RateRow[];
  abandonment_by_month: RateRow[];
  abandonment_by_payment_method: RateRow[];
  weekend_analysis: Array<{
    name: string;
    sessions: number;
    completed_purchases: number;
    abandonment_rate: number;
  }>;
  session_activity: {
    single_page_sessions: number;
    single_page_rate: number | null;
    average_session_duration_sec: number | null;
    average_pages_viewed: number | null;
  };
  cart_value_distribution: Array<{ from: number; to: number; count: number }>;
  synthetic_nudge_response_distribution: Array<{ name: string; value: number }>;
  nudge_response_note: string;
}

export interface EdaSummary {
  numeric_summary: Record<string, Record<string, number | null>>;
  categorical_cardinality: Record<string, number>;
  duplicate_session_ids: number;
  duplicate_customer_ids: number;
}

export interface ModelMetrics {
  accuracy: number;
  precision: number;
  recall: number;
  f1_score: number;
  roc_auc: number;
  pr_auc: number;
  log_loss: number;
  brier_score: number;
  confusion_matrix: {
    true_negative: number;
    false_positive: number;
    false_negative: number;
    true_positive: number;
  };
  training_time_seconds: number;
  inference_latency_ms: number;
  artifact_size_bytes: number;
  threshold: number;
  calibration: string;
  calibration_curve: Array<{ mean_predicted_value: number; fraction_of_positives: number }>;
  uncalibrated_brier_score: number;
  calibrated_brier_score: number;
  uncalibrated_log_loss: number;
  calibrated_log_loss: number;
  test_sessions: number;
}

export interface ModelResult {
  name: string;
  metrics: ModelMetrics;
  validation_pr_auc: number;
}

export interface ModelsResponse {
  trained: boolean;
  dataset_available: boolean;
  dataset_is_synthetic?: boolean;
  selected_model: string | null;
  models: ModelResult[];
  split?: {
    strategy: string;
    rows_after_customer_purge: Record<string, number>;
    customer_overlap_purged: number;
  };
  trained_at?: string;
  best_parameters?: Record<string, Record<string, number>>;
  optimization_history?: Record<string, Array<{ trial: number; value: number | null; state: string }>>;
  message?: string;
}

export interface SessionInput {
  state: string;
  city: string;
  product_category: string;
  device_type: string;
  traffic_source: string;
  visitor_type: string;
  items_in_cart: number;
  cart_value_inr: number;
  discount_percent: number;
  coupon_used: string | boolean;
  pages_viewed: number;
  product_views: number;
  session_duration_sec: number;
  time_to_checkout_sec: number;
  previous_purchases: number;
  days_since_last_visit: number;
  payment_method_selected: string;
  delivery_fee_inr: number;
  stock_available: string | boolean;
  hour_of_day: number;
  day_of_week: string;
  month: string;
  is_weekend: boolean;
}

export interface Prediction {
  prediction_id: number;
  model: string;
  abandonment_probability: number;
  risk_category: "low" | "medium" | "high";
  predicted_cart_abandoned: boolean;
  decision_threshold: number;
  recommended_next_action: string;
  inference_latency_ms: number;
  synthetic_data_warning: string;
}

export interface ThresholdRow {
  threshold: number;
  true_positives: number;
  false_positives: number;
  estimated_profit: number;
  validation_sessions: number;
}

export interface NudgeOptimization {
  model: string;
  threshold: number;
  recommended_threshold: number;
  estimated_profit: number;
  true_positives: number;
  false_positives: number;
  recovery_rate: number;
  nudge_cost_inr: number;
  recovered_order_margin_inr: number;
  scenario_estimate: boolean;
  evaluation_split: string;
  formula: string;
  actual_recovered_purchases: number | null;
  realized_profit: number | null;
  warning: string;
  rows: ThresholdRow[];
}

export interface ABTestResult {
  experiment_id: number;
  randomized_assignment_required: boolean;
  control_purchase_rate: number;
  treatment_purchase_rate: number;
  absolute_uplift: number;
  two_sided_p_value_approx: number;
  estimated_incremental_profit: number;
  interpretation: string;
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API_BASE}${path}`, {
    ...init,
    headers: { "Content-Type": "application/json", ...init?.headers },
  });
  if (!response.ok) {
    const body = await response.json().catch(() => null);
    throw new Error(body?.detail ?? `Request failed (${response.status})`);
  }
  return response.json() as Promise<T>;
}

export const api = {
  health: () => request<{ status: string; dataset_available: boolean; models_trained: boolean; dataset_type: string }>("/api/health"),
  dashboard: () => request<DatasetOverview>("/api/dashboard/summary"),
  overview: () => request<DatasetOverview>("/api/dataset/overview"),
  columns: () => request<{ feature_count: number; excluded_columns: string[]; columns: Array<{ name: string; dtype: string; missing: number; unique: number; used_for_training: boolean; excluded_reason: string | null }> }>("/api/dataset/columns"),
  edaSummary: () => request<EdaSummary>("/api/eda/summary"),
  charts: () => request<EdaCharts>("/api/eda/charts"),
  simulatorDefaults: () => request<{ features: SessionInput }>("/api/simulator/defaults"),
  recentPredictions: () => request<{ high_risk_count: number; risk_distribution: { low: number; medium: number; high: number }; predictions: Array<{ id: number; model: string; abandonment_probability: number; risk_category: string; predicted_cart_abandoned: boolean; created_at: string }> }>("/analytics/recent-predictions"),
  models: () => request<ModelsResponse>("/api/models"),
  train: (tuningTrials = 3) => request<ModelsResponse>("/api/models/train", { method: "POST", body: JSON.stringify({ tuning_trials: tuningTrials }) }),
  predict: (features: SessionInput, model?: string) =>
    request<Prediction>("/api/predict", { method: "POST", body: JSON.stringify({ model, features }) }),
  explain: (features: SessionInput, model?: string) =>
    request<{ available: boolean; method: string | null; message: string; contributions: Array<{ feature: string; contribution: number }> }>("/api/shap/explain", { method: "POST", body: JSON.stringify({ model, features }) }),
  globalShap: (model?: string) => request<{ model: string; method: string; available: boolean; message?: string; warning?: string; features: Array<{ feature: string; mean_absolute_shap?: number; importance?: number }> }>(`/api/shap/global${model ? `?model=${encodeURIComponent(model)}` : ""}`),
  optimizeNudges: (payload: { model?: string; threshold?: number; recovery_rate: number; nudge_cost?: number; recovered_order_margin?: number }) =>
    request<NudgeOptimization>("/api/nudge/optimize", { method: "POST", body: JSON.stringify(payload) }),
  monitoring: () => request<Record<string, unknown>>("/api/monitoring/status"),
  evaluateExperiment: (payload: { randomized_assignment: boolean; control_sessions: number; control_purchases: number; treatment_sessions: number; treatment_purchases: number }) =>
    request<ABTestResult>("/experiments/nudges/evaluate", { method: "POST", body: JSON.stringify(payload) }),
  reportUrl: `${API_BASE}/api/eda/report`,
};
