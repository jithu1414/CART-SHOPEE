import { useEffect, useMemo, useState, type FormEvent } from "react";
import {
  Activity, ArrowRight, BarChart3, Boxes, Check, CheckCircle2,
  CircleDollarSign, Clock3, Coins, Database, FileText, Gauge,
  History, Layers, Percent, Play, ShieldAlert, ShoppingBag,
  ShoppingCart, Sparkles, Tag, Target, TrendingUp, Users, Zap,
} from "lucide-react";
import {
  Area, CartesianGrid, Cell, ComposedChart, Pie, PieChart,
  ResponsiveContainer, Tooltip, XAxis, YAxis,
} from "recharts";
import { Link } from "react-router-dom";
import AutoMLProgressBanner from "../components/AutoMLProgressBanner";
import DynamicChartCard from "../components/DynamicChartCard";
import MetricCard from "../components/MetricCard";
import { useWorkspace } from "../context/WorkspaceContext";
import { api, type DatasetOverview, type EdaCharts, type ModelsResponse, type Prediction, type SessionInput } from "../services/api";
import { universalApi } from "../services/universalApi";

type TrendRange = "6" | "12" | "all";

const countFormat = new Intl.NumberFormat("en-IN");
const modelLabels: Record<string, string> = { adaboost: "AdaBoost", xgboost: "XGBoost", catboost: "CatBoost" };

function formatCount(value: number | null | undefined) {
  return typeof value === "number" && Number.isFinite(value) ? countFormat.format(value) : "—";
}

function formatPercent(value: number | null | undefined) {
  return typeof value === "number" && Number.isFinite(value) ? `${(value * 100).toFixed(1)}%` : "—";
}

function formatMetric(value: number | null | undefined) {
  return typeof value === "number" && Number.isFinite(value) ? value.toFixed(2) : "—";
}

function formatCurrency(value: number | null | undefined) {
  return typeof value === "number" && Number.isFinite(value)
    ? `₹${Math.round(value).toLocaleString("en-IN")}`
    : "—";
}

function HeroCartVisual({ headline, label }: { headline: string; label: string }) {
  return (
    <div className="hero-visual-wrap" aria-hidden="true">
      <div className="hero-visual">
        <img src="/cart-growth-hero-orange.png" alt="" />
      </div>
      <div className="hero-stat-card">
        <div className="hero-stat-head">
          <TrendingUp size={16} />
          <strong>{headline}</strong>
        </div>
        <span>{label}</span>
        <svg className="hero-stat-wave" viewBox="0 0 180 54" fill="none">
          <defs>
            <linearGradient id="heroWaveFill" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor="#FF5A1F" stopOpacity="0.45" />
              <stop offset="100%" stopColor="#FF5A1F" stopOpacity="0" />
            </linearGradient>
          </defs>
          <path
            d="M4 44 C26 42, 42 22, 64 26 C88 30, 102 10, 126 14 C146 17, 160 6, 176 4 L176 54 L4 54 Z"
            fill="url(#heroWaveFill)"
          />
          <path
            d="M4 44 C26 42, 42 22, 64 26 C88 30, 102 10, 126 14 C146 17, 160 6, 176 4"
            stroke="#FF7847"
            strokeWidth="2.5"
            strokeLinecap="round"
          />
        </svg>
      </div>
    </div>
  );
}

function UniversalDatasetDashboard() {
  const {
    activeDatasetId,
    activeDetail,
    activeDashboard,
    activeJob,
    loading,
    error: workspaceError,
    startOneClickAutoML,
    cancelActiveJob,
    refreshActiveWorkspace,
  } = useWorkspace();

  const [quickInputs, setQuickInputs] = useState<Record<string, any>>({});
  const [quickPred, setQuickPred] = useState<Record<string, any> | null>(null);
  const [quickError, setQuickError] = useState("");
  const [quickBusy, setQuickBusy] = useState(false);

  useEffect(() => {
    const schema = activeDashboard?.feature_schema ?? [];
    const next: Record<string, any> = {};
    for (const f of schema.slice(0, 5)) {
      next[f.name] = f.default ?? "";
    }
    setQuickInputs(next);
    setQuickPred(null);
    setQuickError("");
  }, [activeDatasetId, activeDashboard?.active_run_id]);

  async function runQuickPredict(event: FormEvent) {
    event.preventDefault();
    if (!activeDashboard?.trained) return;
    setQuickBusy(true);
    setQuickError("");
    try {
      const payload: Record<string, any> = {};
      for (const field of activeDashboard.feature_schema ?? []) {
        const val = quickInputs[field.name] ?? field.default;
        payload[field.name] = field.kind === "numeric" && val !== "" ? Number(val) : val;
      }
      const res = await universalApi.predict(activeDatasetId, payload, activeDashboard.selected_model ?? undefined);
      setQuickPred(res);
      await refreshActiveWorkspace();
      setQuickPred(res);
    } catch (cause) {
      setQuickError(cause instanceof Error ? cause.message : "Prediction failed.");
    } finally {
      setQuickBusy(false);
    }
  }

  const jobRunning = activeJob?.status === "queued" || activeJob?.status === "running";
  const heroMetric = useMemo(() => {
    const best = activeDashboard?.best_model?.metrics;
    if (!best) {
      const completeness = activeDetail ? `${(100 - activeDetail.profile.missing_cell_pct).toFixed(1)}%` : "—";
      return { value: completeness, label: "Data Completeness" };
    }
    if (activeDashboard?.task_type === "classification") return { value: `${(best.f1_score * 100).toFixed(1)}%`, label: "Best F1 Score" };
    if (activeDashboard?.task_type === "regression") return { value: `${best.r2.toFixed(3)}`, label: "Test R² Score" };
    if (activeDashboard?.task_type === "clustering") return { value: `${best.silhouette_score.toFixed(3)}`, label: "Silhouette Score" };
    if (activeDashboard?.task_type === "time_series") return { value: `${best.rmse.toFixed(1)}`, label: "Holdout RMSE" };
    return { value: `${best.anomaly_count ?? 0}`, label: "Flagged Anomalies" };
  }, [activeDashboard, activeDetail]);

  if (loading && !activeDashboard) {
    return <div className="page-loading">Profiling dataset &amp; loading dynamic workspace…</div>;
  }

  if (!activeDashboard) {
    return (
      <div className="page-stack">
        {workspaceError && <div className="alert error">{workspaceError}</div>}
        <div className="empty-panel">
          <Database size={24} />
          <h2>Dataset workspace unavailable</h2>
          <p>Select or upload a CSV/Excel dataset in Dataset Studio.</p>
          <Link className="button button-primary" to="/datasets">Open Dataset &amp; AutoML Studio</Link>
        </div>
      </div>
    );
  }

  return (
    <div className="page-stack dashboard-home">
      {workspaceError && <div className="alert error" role="alert">{workspaceError}</div>}

      <section className="hero-panel" aria-labelledby="dynamic-hero-title">
        <div className="hero-content">
          <span className="hero-kicker">{activeDashboard.domain.label.toUpperCase()} · ONE-CLICK AUTOML</span>
          <h2 id="dynamic-hero-title">
            {activeDashboard.name}
            <br />
            <span>{activeDashboard.task_type.replaceAll("_", " ")} Intelligence</span>
          </h2>
          <p>
            {activeDashboard.trained
              ? `Active best model: ${activeDashboard.selected_model}. Target: ${activeDashboard.target_column ?? "Unsupervised"}. Dynamically computed from uploaded records.`
              : `Dataset profiled cleanly. Click Analyze & Train All Models to automatically run task detection, preprocessing, model tuning, SHAP, and insights.`}
          </p>
          <div className="hero-actions">
            <button
              type="button"
              className="button button-primary"
              disabled={jobRunning}
              onClick={() => void startOneClickAutoML()}
            >
              <Play size={15} /> {jobRunning ? "AutoML Running…" : "Analyze & Train All Models"}
            </button>
            <Link className="button button-outline hero-secondary-btn" to="/models">
              <Layers size={15} /> Open Model Lab
            </Link>
          </div>
          <div className="hero-data-note">
            <span />
            {activeDetail
              ? `${activeDetail.profile.row_count.toLocaleString()} rows × ${activeDetail.profile.column_count} cols · Run ID: ${activeDashboard.active_run_id ?? "not trained yet"}`
              : "Isolated dataset pipeline"}
          </div>
        </div>
        <HeroCartVisual headline={heroMetric.value} label={heroMetric.label} />
      </section>

      <AutoMLProgressBanner job={activeJob} onCancel={cancelActiveJob} />

      <section className="metric-grid" aria-label="Dataset key performance indicators">
        {activeDashboard.kpis.map((kpi, idx) => (
          <MetricCard
            key={`${kpi.label}-${idx}`}
            label={kpi.label}
            value={kpi.value}
            note={kpi.note}
            icon={idx === 0 ? Database : idx === 1 ? Layers : idx === 2 ? Target : idx === 3 ? Activity : Gauge}
            tone={(kpi.tone as any) || "violet"}
            spark={idx % 2 === 0 ? "up" : "wave"}
          />
        ))}
      </section>

      <section className="dashboard-analytics-grid">
        {activeDashboard.charts.slice(0, 2).map((chart) => (
          <DynamicChartCard key={chart.id} chart={chart} />
        ))}

        <article className="panel ai-insights-panel">
          <div className="panel-heading">
            <div className="panel-title-with-icon">
              <span className="title-orange-icon dark"><Sparkles size={15} /></span>
              <div><h2>AI Insights</h2></div>
            </div>
            <span className="insight-badge"><Sparkles size={11} /> Dataset Derived</span>
          </div>
          <div className="ai-insight-list">
            {[
              ...activeDashboard.insights.model_performance.slice(0, 1),
              ...activeDashboard.insights.patterns.slice(0, 1),
              ...activeDashboard.insights.relationships.slice(0, 1),
              ...activeDashboard.insights.distributions.slice(0, 1),
            ].slice(0, 3).map((txt, idx) => (
              <div className="ai-insight-item" key={idx}>
                <span className="ai-insight-icon"><Activity size={15} /></span>
                <div>
                  <strong>{idx === 0 ? "Model & Task Summary" : idx === 1 ? "Dataset Pattern" : "Feature Signal"}</strong>
                  <p>{txt}</p>
                </div>
              </div>
            ))}
          </div>
          <Link className="text-link" to="/sessions">Explore profiling &amp; EDA <ArrowRight size={13} /></Link>
        </article>
      </section>

      <section className="dashboard-bottom-grid">
        <article className="panel model-comparison-panel">
          <div className="panel-heading">
            <div className="panel-title-with-icon">
              <span className="title-orange-icon"><Layers size={15} /></span>
              <div><h2>Model Performance</h2></div>
            </div>
            <Link className="text-link" to="/models">Model Lab <ArrowRight size={13} /></Link>
          </div>
          {activeDashboard.trained && activeDashboard.models.length > 0 ? (
            <div className="dashboard-table-wrap">
              <table className="dashboard-model-table">
                <thead>
                  <tr>
                    <th>Model</th>
                    <th>Score</th>
                    <th>Detail</th>
                    <th>Time</th>
                  </tr>
                </thead>
                <tbody>
                  {activeDashboard.models.map((m) => {
                    const isSelected = m.name === activeDashboard.selected_model;
                    const primary = activeDashboard.task_type === "classification"
                      ? `F1 ${m.metrics.f1_score?.toFixed(3) ?? "—"}`
                      : activeDashboard.task_type === "regression"
                        ? `R² ${m.metrics.r2?.toFixed(3) ?? "—"}`
                        : activeDashboard.task_type === "clustering"
                          ? `Sil ${m.metrics.silhouette_score?.toFixed(3) ?? "—"}`
                          : activeDashboard.task_type === "time_series"
                            ? `RMSE ${m.metrics.rmse?.toFixed(2) ?? "—"}`
                            : `${m.metrics.anomaly_count ?? 0} flagged`;
                    const secondary = activeDashboard.task_type === "classification"
                      ? `Acc ${m.metrics.accuracy?.toFixed(3) ?? "—"}`
                      : activeDashboard.task_type === "regression"
                        ? `RMSE ${m.metrics.rmse?.toFixed(2) ?? "—"}`
                        : activeDashboard.task_type === "clustering"
                          ? `${m.metrics.n_clusters} clusters`
                          : activeDashboard.task_type === "time_series"
                            ? `MAE ${m.metrics.mae?.toFixed(2) ?? "—"}`
                            : `${((m.metrics.anomaly_rate ?? 0) * 100).toFixed(1)}% rate`;
                    return (
                      <tr key={m.name} className={isSelected ? "selected-model" : ""}>
                        <td>
                          <span className="model-name">
                            {isSelected && <Check size={13} strokeWidth={2.5} />}
                            {m.label || m.name}
                          </span>
                        </td>
                        <td><span className={isSelected ? "f1-pill-selected" : "f1-cell"}>{primary}</span></td>
                        <td>{secondary}</td>
                        <td>{m.metrics.training_time_seconds?.toFixed(2) ?? "—"}s</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          ) : (
            <p className="empty-note">Click &ldquo;Analyze &amp; Train All Models&rdquo; above to evaluate suitable algorithms.</p>
          )}
        </article>

        <article className="panel quick-simulator-panel">
          <div className="panel-heading">
            <div className="panel-title-with-icon">
              <span className="title-orange-icon"><Sparkles size={15} /></span>
              <div><h2>Prediction Studio</h2></div>
            </div>
            <Link className="text-link" to="/simulator">Full simulator <ArrowRight size={13} /></Link>
          </div>
          {activeDashboard.trained && (activeDashboard.feature_schema ?? []).length > 0 ? (
            <form className="quick-simulator-form" onSubmit={runQuickPredict}>
              {activeDashboard.feature_schema.slice(0, 5).map((field) => (
                <label key={field.name}>
                  <span>{field.name}</span>
                  {field.options && field.options.length > 0 ? (
                    <select
                      value={String(quickInputs[field.name] ?? field.default ?? "")}
                      onChange={(e) => setQuickInputs((p) => ({ ...p, [field.name]: e.target.value }))}
                    >
                      {field.options.map((opt) => <option key={opt} value={opt}>{opt}</option>)}
                    </select>
                  ) : (
                    <input
                      type={field.kind === "numeric" ? "number" : "text"}
                      step="any"
                      value={quickInputs[field.name] ?? ""}
                      onChange={(e) => setQuickInputs((p) => ({ ...p, [field.name]: e.target.value }))}
                    />
                  )}
                </label>
              ))}
              <button className="button button-primary simulator-submit" type="submit" disabled={quickBusy}>
                <Sparkles size={14} /> {quickBusy ? "Scoring…" : "Run Prediction"} <ArrowRight size={14} />
              </button>
            </form>
          ) : (
            <p className="empty-note">Dynamic prediction inputs generate automatically from your dataset schema after training.</p>
          )}
          {quickError && <p className="prediction-error" role="alert">{quickError}</p>}
          {quickPred && (
            <div className="prediction-result" role="status">
              {quickPred.predicted_class !== undefined && (
                <div><span>Predicted Class</span><strong>{quickPred.predicted_class} ({((quickPred.confidence ?? 0) * 100).toFixed(1)}%)</strong></div>
              )}
              {quickPred.predicted_value !== undefined && (
                <div><span>Predicted {activeDashboard.target_column}</span><strong>{Number(quickPred.predicted_value).toLocaleString()}</strong></div>
              )}
              {quickPred.cluster_id !== undefined && (
                <div><span>Assigned Cluster</span><strong>Cluster {quickPred.cluster_id}</strong></div>
              )}
              {quickPred.forecast && (
                <div><span>Next Forecast</span><strong>{quickPred.forecast[0]?.forecast ?? "Ready"}</strong></div>
              )}
              {quickPred.is_anomaly !== undefined && (
                <div><span>Anomaly Status</span><strong>{quickPred.is_anomaly ? "Anomaly Flagged" : "Normal"}</strong></div>
              )}
            </div>
          )}
        </article>

        <article className="panel quick-actions-panel">
          <div className="panel-heading">
            <div className="panel-title-with-icon">
              <span className="title-orange-icon"><Zap size={15} /></span>
              <div><h2>Quick Actions</h2></div>
            </div>
          </div>
          <div className="quick-actions-grid">
            <button type="button" onClick={() => void startOneClickAutoML()} disabled={jobRunning} className="quick-action-tile">
              <span className="qa-icon"><Play size={17} /></span>
              <strong>{jobRunning ? "AutoML Running" : "Analyze & Train"}</strong>
            </button>
            <Link to="/datasets" className="quick-action-tile">
              <span className="qa-icon"><Database size={17} /></span>
              <strong>Upload Data</strong>
            </Link>
            <a href={universalApi.reportUrl(activeDatasetId)} target="_blank" rel="noreferrer" className="quick-action-tile">
              <span className="qa-icon"><FileText size={17} /></span>
              <strong>Export Report</strong>
            </a>
            <Link to="/history" className="quick-action-tile">
              <span className="qa-icon"><History size={17} /></span>
              <strong>Training History</strong>
            </Link>
          </div>
        </article>
      </section>
    </div>
  );
}

export default function DashboardHome() {
  const { isDefaultWorkspace } = useWorkspace();
  const [summary, setSummary] = useState<DatasetOverview | null>(null);
  const [charts, setCharts] = useState<EdaCharts | null>(null);
  const [models, setModels] = useState<ModelsResponse | null>(null);
  const [health, setHealth] = useState<{ status: string; dataset_available: boolean; models_trained: boolean; dataset_type: string } | null>(null);
  const [recent, setRecent] = useState<Awaited<ReturnType<typeof api.recentPredictions>> | null>(null);
  const [defaults, setDefaults] = useState<SessionInput | null>(null);
  const [loadErrors, setLoadErrors] = useState<string[]>([]);
  const [range, setRange] = useState<TrendRange>("6");
  const [cartValue, setCartValue] = useState("");
  const [itemCount, setItemCount] = useState("");
  const [category, setCategory] = useState("");
  const [visitorType, setVisitorType] = useState("");
  const [couponUsed, setCouponUsed] = useState("false");
  const [prediction, setPrediction] = useState<Prediction | null>(null);
  const [predictionError, setPredictionError] = useState("");
  const [predicting, setPredicting] = useState(false);

  useEffect(() => {
    if (!isDefaultWorkspace) return;
    let active = true;
    const load = async () => {
      const results = await Promise.allSettled([
        api.dashboard(),
        api.charts(),
        api.models(),
        api.health(),
        api.recentPredictions(),
        api.simulatorDefaults(),
      ]);
      if (!active) return;

      const errors: string[] = [];
      const [summaryResult, chartsResult, modelsResult, healthResult, recentResult, defaultsResult] = results;
      if (summaryResult.status === "fulfilled") setSummary(summaryResult.value);
      else errors.push(`Dashboard summary unavailable: ${summaryResult.reason instanceof Error ? summaryResult.reason.message : "request failed"}`);
      if (chartsResult.status === "fulfilled") setCharts(chartsResult.value);
      else errors.push(`Analytics unavailable: ${chartsResult.reason instanceof Error ? chartsResult.reason.message : "request failed"}`);
      if (modelsResult.status === "fulfilled") setModels(modelsResult.value);
      else errors.push(`Model comparison unavailable: ${modelsResult.reason instanceof Error ? modelsResult.reason.message : "request failed"}`);
      if (healthResult.status === "fulfilled") setHealth(healthResult.value);
      else errors.push(`System status unavailable: ${healthResult.reason instanceof Error ? healthResult.reason.message : "request failed"}`);
      if (recentResult.status === "fulfilled") setRecent(recentResult.value);
      else errors.push(`Recent predictions unavailable: ${recentResult.reason instanceof Error ? recentResult.reason.message : "request failed"}`);
      if (defaultsResult.status === "fulfilled") {
        const features = defaultsResult.value.features;
        setDefaults(features);
        setCartValue(String(features.cart_value_inr));
        setItemCount(String(features.items_in_cart));
        setCategory(features.product_category);
        setVisitorType(features.visitor_type);
        setCouponUsed(String(features.coupon_used).toLowerCase() === "true" ? "true" : "false");
      } else {
        errors.push(`Prediction defaults unavailable: ${defaultsResult.reason instanceof Error ? defaultsResult.reason.message : "request failed"}`);
      }
      setLoadErrors(errors);
    };
    void load();
    return () => { active = false; };
  }, [isDefaultWorkspace]);

  const trendData = useMemo(() => {
    const rows = charts?.abandonment_by_month ?? [];
    const visibleRows = range === "all" ? rows : rows.slice(-Number(range));
    return visibleRows.map((row) => ({
      month: row.name,
      purchased: Math.max(0, 1 - row.abandonment_rate),
      abandoned: row.abandonment_rate,
    }));
  }, [charts, range]);

  const categoryOptions = useMemo(() => {
    const names = charts?.abandonment_by_product_category.map((row) => row.name) ?? [];
    return Array.from(new Set([category, ...names].filter(Boolean)));
  }, [charts, category]);

  const visitorOptions = useMemo(() => {
    const names = charts?.abandonment_by_visitor_type.map((row) => row.name) ?? [];
    return Array.from(new Set([visitorType, ...names].filter(Boolean)));
  }, [charts, visitorType]);

  const insights = useMemo(() => {
    if (!summary || !charts) return [];
    const highestCategory = [...charts.abandonment_by_product_category].sort((a, b) => b.abandonment_rate - a.abandonment_rate)[0];
    const highestVisitor = [...charts.abandonment_by_visitor_type].sort((a, b) => b.abandonment_rate - a.abandonment_rate)[0];
    return [
      {
        icon: Activity,
        title: `Abandonment rate (${formatPercent(summary.abandonment_rate)}) detected`,
        detail: `${formatCount(summary.abandoned_sessions)} synthetic sessions labeled abandoned.`,
      },
      highestCategory && highestVisitor && {
        icon: Tag,
        title: `${highestCategory.name} & ${highestVisitor.name.replaceAll("_", " ")}`,
        detail: `${formatPercent(highestCategory.abandonment_rate)} category · ${formatPercent(highestVisitor.abandonment_rate)} visitor abandonment.`,
      },
      {
        icon: TrendingUp,
        title: "Randomized nudge validation",
        detail: "Measure recovery uplift with randomized control vs. treatment cohorts.",
      },
    ].filter((item): item is NonNullable<typeof item> => Boolean(item));
  }, [summary, charts]);

  if (!isDefaultWorkspace) {
    return <UniversalDatasetDashboard />;
  }

  async function submitPrediction(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!defaults) {
      setPredictionError("Prediction defaults have not loaded. Check the API connection and try again.");
      return;
    }
    setPredicting(true);
    setPredictionError("");
    setPrediction(null);
    const features: SessionInput = {
      ...defaults,
      cart_value_inr: Number(cartValue),
      items_in_cart: Number(itemCount),
      product_category: category,
      visitor_type: visitorType,
      coupon_used: couponUsed === "true",
    };
    try {
      const result = await api.predict(features, models?.selected_model ?? undefined);
      setPrediction(result);
    } catch (error) {
      setPredictionError(error instanceof Error ? error.message : "Prediction request failed.");
    } finally {
      setPredicting(false);
    }
  }

  const outcomeData = charts?.target_distribution ?? [];

  return (
    <div className="page-stack dashboard-home">
      {loadErrors.length > 0 && (
        <div className="notice notice-amber" role="status">
          <span className="notice-icon"><Database size={16} /></span>
          <span>{loadErrors.join(" · ")}</span>
        </div>
      )}

      <section className="hero-panel" aria-labelledby="dashboard-hero-title">
        <div className="hero-content">
          <span className="hero-kicker">CARTSENSE AI</span>
          <h2 id="dashboard-hero-title">
            E-Commerce Intelligence
            <br />
            for <span>Higher Conversions</span>
          </h2>
          <p>
            Predict cart abandonment, understand customer behavior, and recover lost revenue — or upload any dataset for One-Click AutoML &amp; SHAP.
          </p>
          <div className="hero-actions">
            <Link className="button button-primary" to="/datasets">
              One-Click AutoML Studio <ArrowRight size={15} />
            </Link>
            <Link className="button button-outline hero-secondary-btn" to="/models">
              <BarChart3 size={15} /> Model Lab
            </Link>
          </div>
          <div className="hero-data-note">
            <span />
            {summary
              ? `${formatCount(summary.total_sessions)} synthetic dataset sessions analyzed`
              : "Connecting to dataset…"}
          </div>
        </div>
        <HeroCartVisual headline={formatPercent(summary?.purchase_completion_rate)} label="Purchase Conversion" />
      </section>

      <section className="metric-grid" aria-label="Dataset key performance indicators">
        <MetricCard
          label="Total Sessions"
          value={formatCount(summary?.total_sessions)}
          note="100K synthetic cart sessions"
          icon={ShoppingBag}
          tone="violet"
          spark="up"
        />
        <MetricCard
          label="Cart Abandonment"
          value={formatPercent(summary?.abandonment_rate)}
          note={`${formatCount(summary?.abandoned_sessions)} labeled abandoned`}
          icon={ShoppingCart}
          tone="rose"
          spark="wave"
        />
        <MetricCard
          label="Conversion Rate"
          value={formatPercent(summary?.purchase_completion_rate)}
          note={`${formatCount(summary?.completed_purchases)} completed purchases`}
          icon={Target}
          tone="violet"
          spark="up"
        />
        <MetricCard
          label="At-Risk Sessions"
          value={formatCount(summary?.high_risk_sessions)}
          note="Persisted high-risk predictions"
          icon={Users}
          tone="mint"
          spark="down"
        />
        <MetricCard
          label="Avg. Cart Value"
          value={formatCurrency(summary?.average_cart_value_inr)}
          note="Observed mean cart value"
          icon={Coins}
          tone="violet"
          spark="up"
        />
      </section>

      <section className="dashboard-analytics-grid">
        <article className="panel dashboard-trend-panel">
          <div className="panel-heading">
            <div className="trend-title-row">
              <span className="trend-heading-icon"><TrendingUp size={15} /></span>
              <div>
                <h2>Purchase vs Abandonment Trend</h2>
                <p>Monthly rates from labeled dataset outcomes</p>
              </div>
            </div>
            <div className="trend-controls">
              <div className="chart-legend inline-legend">
                <span><i className="legend-orange" /> Purchased</span>
                <span><i className="legend-muted" /> Abandoned</span>
              </div>
              <label className="compact-field trend-range">
                <span className="sr-only">Trend date range</span>
                <select value={range} onChange={(event) => setRange(event.target.value as TrendRange)}>
                  <option value="6">Last 6 months</option>
                  <option value="12">Last 12 months</option>
                  <option value="all">All available</option>
                </select>
              </label>
            </div>
          </div>
          <div className="dashboard-line-chart">
            <ResponsiveContainer width="100%" height="100%">
              <ComposedChart data={trendData} margin={{ top: 10, right: 12, left: -16, bottom: 0 }}>
                <defs>
                  <linearGradient id="purchase-rate-fill" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="0%" stopColor="#FF5A1F" stopOpacity="0.55" />
                    <stop offset="100%" stopColor="#FF5A1F" stopOpacity="0.02" />
                  </linearGradient>
                  <linearGradient id="abandon-rate-fill" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="0%" stopColor="#9A9DA5" stopOpacity="0.32" />
                    <stop offset="100%" stopColor="#9A9DA5" stopOpacity="0.02" />
                  </linearGradient>
                </defs>
                <CartesianGrid vertical={false} stroke="#2B303A" strokeDasharray="3 4" />
                <XAxis dataKey="month" tickLine={false} axisLine={false} tick={{ fill: "#8E939D", fontSize: 11 }} />
                <YAxis
                  domain={[0, 1]}
                  tickLine={false}
                  axisLine={false}
                  tick={{ fill: "#8E939D", fontSize: 11 }}
                  tickFormatter={(value: number) => `${Math.round(value * 100)}%`}
                />
                <Tooltip
                  contentStyle={{ borderRadius: 10, border: "1px solid #373B43", background: "#17191F", color: "#ECE8E1", fontSize: 12 }}
                  formatter={(value: number, name: string) => [formatPercent(value), name === "purchased" ? "Purchased" : "Abandoned"]}
                />
                <Area
                  type="monotone"
                  dataKey="abandoned"
                  name="abandoned"
                  stroke="#B4B8C2"
                  strokeWidth={2}
                  fill="url(#abandon-rate-fill)"
                  dot={{ r: 3, fill: "#D4D7DF", strokeWidth: 0 }}
                  activeDot={{ r: 5 }}
                />
                <Area
                  type="monotone"
                  dataKey="purchased"
                  name="purchased"
                  stroke="#FF5A1F"
                  strokeWidth={2.5}
                  fill="url(#purchase-rate-fill)"
                  dot={{ r: 3.5, fill: "#FF7847", strokeWidth: 0 }}
                  activeDot={{ r: 5.5 }}
                />
              </ComposedChart>
            </ResponsiveContainer>
          </div>
        </article>

        <article className="panel outcome-panel">
          <div className="panel-heading">
            <div className="panel-title-with-icon">
              <span className="title-orange-icon"><Gauge size={16} /></span>
              <div>
                <h2>Session Outcome</h2>
                <p>Observed dataset labels</p>
              </div>
            </div>
          </div>
          <div className="outcome-body">
            <div className="outcome-chart-wrap">
              <ResponsiveContainer width="100%" height="100%">
                <PieChart>
                  <Pie data={outcomeData} dataKey="value" nameKey="name" innerRadius={50} outerRadius={70} paddingAngle={2} stroke="none">
                    {outcomeData.map((item, index) => (
                      <Cell
                        key={`${item.name}-${index}`}
                        fill={item.name.toLowerCase().includes("purchase") ? "#FF5A1F" : "#2D3139"}
                      />
                    ))}
                  </Pie>
                  <Tooltip
                    contentStyle={{ borderRadius: 10, border: "1px solid #D8D1C7", background: "#F5F1EA", color: "#17181B", fontSize: 12 }}
                    formatter={(value: number) => [formatCount(value), "Sessions"]}
                  />
                </PieChart>
              </ResponsiveContainer>
              <div className="outcome-center">
                <strong>{formatPercent(summary?.abandonment_rate)}</strong>
                <span>Abandoned</span>
              </div>
            </div>
            <div className="outcome-stats">
              <div>
                <span><i className="legend-orange" /> Purchased</span>
                <strong>{formatPercent(summary?.purchase_completion_rate)}</strong>
              </div>
              <div>
                <span><i className="legend-dark" /> Abandoned</span>
                <strong>{formatPercent(summary?.abandonment_rate)}</strong>
              </div>
            </div>
          </div>
        </article>

        <article className="panel ai-insights-panel">
          <div className="panel-heading">
            <div className="panel-title-with-icon">
              <span className="title-orange-icon dark"><Sparkles size={15} /></span>
              <div>
                <h2>AI Insights</h2>
              </div>
            </div>
            <span className="insight-badge"><Sparkles size={11} /> Dataset Derived</span>
          </div>
          <div className="ai-insight-list">
            {insights.length > 0 ? insights.map(({ icon: Icon, title, detail }) => (
              <div className="ai-insight-item" key={title}>
                <span className="ai-insight-icon"><Icon size={15} /></span>
                <div>
                  <strong>{title}</strong>
                  <p>{detail}</p>
                </div>
              </div>
            )) : <p className="empty-note">Insights appear when dataset analytics are available.</p>}
          </div>
          <Link className="text-link" to="/insights">Explore customer insights <ArrowRight size={13} /></Link>
        </article>
      </section>

      <section className="dashboard-bottom-grid">
        <article className="panel model-comparison-panel">
          <div className="panel-heading">
            <div className="panel-title-with-icon">
              <span className="title-orange-icon"><Layers size={15} /></span>
              <div>
                <h2>Model Performance</h2>
              </div>
            </div>
            <Link className="text-link" to="/models">Model Lab <ArrowRight size={13} /></Link>
          </div>
          {models?.models.length ? (
            <>
              <div className="dashboard-table-wrap">
                <table className="dashboard-model-table">
                  <thead>
                    <tr>
                      <th>Model</th>
                      <th>Accuracy</th>
                      <th>Precision</th>
                      <th>Recall</th>
                      <th>F1 Score</th>
                    </tr>
                  </thead>
                  <tbody>
                    {models.models.map((model) => {
                      const isSelected = model.name === models.selected_model;
                      return (
                        <tr key={model.name} className={isSelected ? "selected-model" : ""}>
                          <td>
                            <span className="model-name">
                              {isSelected && <Check size={13} strokeWidth={2.5} />}
                              {modelLabels[model.name] ?? model.name}
                            </span>
                          </td>
                          <td>{formatMetric(model.metrics.accuracy)}</td>
                          <td>{formatMetric(model.metrics.precision)}</td>
                          <td>{formatMetric(model.metrics.recall)}</td>
                          <td>
                            <span className={isSelected ? "f1-pill-selected" : "f1-cell"}>
                              {formatMetric(model.metrics.f1_score)}
                            </span>
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
              <p className="table-footnote">Held-out 15K test metrics · selected by validation PR-AUC.</p>
            </>
          ) : (
            <p className="empty-note">No trained model evaluation is available yet. Open Model Lab to review dataset and training status.</p>
          )}
        </article>

        <article className="panel quick-simulator-panel">
          <div className="panel-heading">
            <div className="panel-title-with-icon">
              <span className="title-orange-icon"><Sparkles size={15} /></span>
              <div>
                <h2>Prediction Simulator</h2>
              </div>
            </div>
            <Link className="text-link" to="/simulator">Full simulator <ArrowRight size={13} /></Link>
          </div>
          <form className="quick-simulator-form" onSubmit={submitPrediction}>
            <label>
              <span>Cart Value (₹)</span>
              <input type="number" min="0" step="any" required value={cartValue} onChange={(event) => setCartValue(event.target.value)} />
            </label>
            <label>
              <span>Items</span>
              <input type="number" min="0" step="1" required value={itemCount} onChange={(event) => setItemCount(event.target.value)} />
            </label>
            <label>
              <span>Category</span>
              <select required value={category} onChange={(event) => setCategory(event.target.value)}>
                {categoryOptions.map((option) => <option key={option} value={option}>{option}</option>)}
              </select>
            </label>
            <label>
              <span>Visitor Type</span>
              <select required value={visitorType} onChange={(event) => setVisitorType(event.target.value)}>
                {visitorOptions.map((option) => <option key={option} value={option}>{option}</option>)}
              </select>
            </label>
            <label>
              <span>Coupon Used</span>
              <select value={couponUsed} onChange={(event) => setCouponUsed(event.target.value)}>
                <option value="false">No</option>
                <option value="true">Yes</option>
              </select>
            </label>
            <button className="button button-primary simulator-submit" type="submit" disabled={predicting || !defaults}>
              <Sparkles size={14} /> {predicting ? "Predicting…" : "Predict Purchase"} <ArrowRight size={14} />
            </button>
          </form>
          {predictionError && <p className="prediction-error" role="alert">{predictionError}</p>}
          {prediction && (
            <div className={`prediction-result${prediction.predicted_cart_abandoned ? " risk-result" : ""}`} role="status">
              <div><span>Purchase probability</span><strong>{formatPercent(1 - prediction.abandonment_probability)}</strong></div>
              <div><span>Abandonment risk</span><strong>{prediction.risk_category} ({formatPercent(prediction.abandonment_probability)})</strong></div>
              <div><span>Prediction result</span><strong>{prediction.predicted_cart_abandoned ? "Abandon" : "Purchase"}</strong></div>
              <p>{prediction.recommended_next_action}</p>
            </div>
          )}
          <p className="form-disclaimer">Remaining 18 model inputs use backend dataset medians &amp; modes.</p>
        </article>

        <article className="panel quick-actions-panel">
          <div className="panel-heading">
            <div className="panel-title-with-icon">
              <span className="title-orange-icon"><Zap size={15} /></span>
              <div>
                <h2>Quick Actions</h2>
              </div>
            </div>
          </div>
          <div className="quick-actions-grid">
            <Link to="/models" className="quick-action-tile">
              <span className="qa-icon"><Layers size={17} /></span>
              <strong>Train Models</strong>
            </Link>
            <Link to="/datasets" className="quick-action-tile">
              <span className="qa-icon"><Database size={17} /></span>
              <strong>Upload Data</strong>
            </Link>
            <a href={api.reportUrl} target="_blank" rel="noreferrer" className="quick-action-tile">
              <span className="qa-icon"><FileText size={17} /></span>
              <strong>Generate Report</strong>
            </a>
            <Link to="/insights" className="quick-action-tile">
              <span className="qa-icon"><BarChart3 size={17} /></span>
              <strong>View Analysis</strong>
            </Link>
          </div>
        </article>
      </section>

      <section className="dashboard-lower-grid">
        <article className="panel recent-predictions-panel">
          <div className="panel-heading">
            <div><h2>Recent Predictions</h2><p>Persisted model results · not session outcomes</p></div>
            <Link className="text-link" to="/simulator">Open simulator <ArrowRight size={13} /></Link>
          </div>
          {recent?.predictions.length ? (
            <div className="recent-predictions-list">
              {recent.predictions.slice(0, 4).map((item) => (
                <div className="recent-prediction-row" key={item.id}>
                  <span className={`risk-indicator risk-${item.risk_category}`}><ShieldAlert size={14} /></span>
                  <span className="recent-prediction-label"><strong>{item.model}</strong><small>{new Date(item.created_at).toLocaleString()}</small></span>
                  <span className="recent-prediction-risk">{formatPercent(item.abandonment_probability)} risk</span>
                  <span className="recent-prediction-outcome">{item.predicted_cart_abandoned ? "Predicted abandon" : "Predicted purchase"}</span>
                </div>
              ))}
            </div>
          ) : <p className="empty-note">No persisted predictions are available.</p>}
        </article>

        <article className="panel data-integrity-panel">
          <div className="panel-heading"><div><h2>Data &amp; Model Status</h2><p>Current backend readiness</p></div><span className="panel-icon"><CheckCircle2 size={17} /></span></div>
          <div className="integrity-status-list">
            <div><Database size={15} /><span>Dataset</span><strong>{health?.dataset_available ? "Available (100K)" : "Unavailable"}</strong></div>
            <div><Boxes size={15} /><span>Trained models</span><strong>{health?.models_trained ? "Available (3/3)" : "Not trained"}</strong></div>
            <div><Clock3 size={15} /><span>Training artifact</span><strong>{models?.trained_at ? new Date(models.trained_at).toLocaleDateString() : "No timestamp"}</strong></div>
            <div><Percent size={15} /><span>Selected model</span><strong>{models?.selected_model ? (modelLabels[models.selected_model] ?? models.selected_model) : "None"}</strong></div>
            <div><CircleDollarSign size={15} /><span>Campaign revenue</span><strong>Requires A/B test</strong></div>
          </div>
          <div className="integrity-links"><Link to="/settings">System settings <ArrowRight size={13} /></Link><Link to="/models">Model Lab <ArrowRight size={13} /></Link></div>
        </article>
      </section>
    </div>
  );
}
