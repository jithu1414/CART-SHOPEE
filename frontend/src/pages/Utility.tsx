import { useEffect, useState } from "react";
import { Activity, CircleHelp, Database, Download, FileText, Lightbulb } from "lucide-react";
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { useWorkspace } from "../context/WorkspaceContext";
import { api } from "../services/api";
import { universalApi } from "../services/universalApi";
import { UniversalExplainabilityView } from "./FeatureImportance";

const pageText: Record<string, { title: string; eyebrow: string; description: string; icon: typeof Activity; details: string[] }> = {
  "/insights": { title: "Customer insights", eyebrow: "AUDIENCE", description: "Explore session behavior using the recorded visitor, device and traffic attributes.", icon: Activity, details: ["Visitor-type purchase rates are available in Session analysis.", "No customer identities or personally identifying fields are included in this dataset.", "Behavioral associations should not be interpreted as causal effects."] },
  "/features": { title: "Feature importance", eyebrow: "MODEL INTERPRETABILITY", description: "Global contribution summaries from the active model and synthetic dataset.", icon: Lightbulb, details: ["Global TreeSHAP is calculated for XGBoost and CatBoost.", "AdaBoost reports its native feature importance, not SHAP values.", "Associations are not causal effects."] },
  "/explain": { title: "SHAP explainability", eyebrow: "MODEL INTERPRETABILITY", description: "Understand which observed session features influenced a model score.", icon: Lightbulb, details: ["Use the prediction simulator for an individual local explanation.", "Positive SHAP values push toward cart abandonment; negative values push toward purchase completion.", "Contributions describe model associations, not causal effects."] },
  "/reports": { title: "Report Center", eyebrow: "REPORTING", description: "Preview and download complete JSON intelligence reports generated directly from real backend metrics.", icon: FileText, details: ["Includes dataset profiling quality checks, split details, model metrics, and explainability summaries.", "Every metric is sourced directly from the active workspace without placeholder values.", "Download the full JSON report for audit or documentation."] },
  "/api": { title: "API monitoring", eyebrow: "SYSTEM", description: "CartSense exposes documented endpoints through FastAPI.", icon: Activity, details: ["Health check: GET /api/health", "Universal One-Click AutoML: POST /api/datasets/{id}/analyze-train", "Interactive API schema: /docs on the backend host"] },
  "/monitoring": { title: "Model monitoring", eyebrow: "SYSTEM", description: "Review measured model metrics, prediction volume, latency and available drift data.", icon: Activity, details: ["Prediction volume and inference latency use persisted simulator requests.", "PSI drift is not reported until a representative post-training data stream exists.", "Retraining should follow verified performance degradation or material drift, not an arbitrary calendar."] },
  "/settings": { title: "Workspace settings", eyebrow: "SYSTEM", description: "Runtime configuration is provided through environment variables.", icon: Database, details: ["VITE_API_BASE_URL configures the frontend API origin.", "DATABASE_URL configures PostgreSQL; local development defaults to SQLite.", "ALLOWED_ORIGINS controls backend CORS origins."] },
};

export default function Utility({ path }: { path: string }) {
  const { isDefaultWorkspace, activeDatasetId, activeDetail, activeDashboard } = useWorkspace();
  const [health, setHealth] = useState<{ status: string; dataset_available: boolean; models_trained: boolean } | null>(null);
  const [importance, setImportance] = useState<Awaited<ReturnType<typeof api.globalShap>> | null>(null);
  const [monitoring, setMonitoring] = useState<Record<string, unknown> | null>(null);
  const [error, setError] = useState("");

  useEffect(() => {
    api.health().then(setHealth).catch((cause: Error) => setError(cause.message));
    if (isDefaultWorkspace && path === "/features") api.globalShap().then(setImportance).catch((cause: Error) => setError(cause.message));
    if (path === "/monitoring") api.monitoring().then(setMonitoring).catch((cause: Error) => setError(cause.message));
  }, [path, isDefaultWorkspace]);

  if (!isDefaultWorkspace && path === "/explain") {
    return <UniversalExplainabilityView />;
  }

  const page = pageText[path] ?? pageText["/insights"];
  const Icon = page.icon;
  const reportDownloadUrl = isDefaultWorkspace ? api.reportUrl : universalApi.reportUrl(activeDatasetId);

  return (
    <div className="page-stack">
      <div className="page-heading">
        <div>
          <p className="eyebrow">{page.eyebrow} <span>·</span> {isDefaultWorkspace ? "CARTSENSE WORKSPACE" : activeDetail?.dataset.name ?? "UPLOADED DATASET"}</p>
          <h1>{page.title}</h1>
          <p className="subheading">{page.description}</p>
        </div>
        {path === "/reports" && (
          <a className="button button-primary" href={reportDownloadUrl} target="_blank" rel="noreferrer">
            <Download size={15} /> Download Full JSON Report
          </a>
        )}
      </div>

      {error && <div className="alert error">{error}</div>}
      <div className="notice"><span className="notice-icon"><CircleHelp size={17} /></span><span>Application capabilities are shown accurately; unavailable monitoring or experiment data is not filled with sample values.</span></div>

      <section className="system-status-grid">
        <article className="panel status-panel"><div className="metric-icon green"><Icon size={18} /></div><span>API status</span><strong>{health?.status ?? (error ? "Unavailable" : "Checking…")}</strong><small>FastAPI service health endpoint</small></article>
        <article className="panel status-panel"><div className="metric-icon mint"><Database size={18} /></div><span>Active Dataset</span><strong>{isDefaultWorkspace ? (health?.dataset_available ? "100K Synthetic" : "Missing") : (activeDetail?.dataset.name ?? "Uploaded")}</strong><small>{isDefaultWorkspace ? "Source CSV present on backend" : `${activeDetail?.profile.row_count.toLocaleString() ?? 0} rows × ${activeDetail?.profile.column_count ?? 0} cols`}</small></article>
        <article className="panel status-panel"><div className="metric-icon amber"><Activity size={18} /></div><span>Model Artifacts</span><strong>{isDefaultWorkspace ? (health?.models_trained ? "Trained" : "Not trained") : (activeDashboard?.trained ? activeDashboard.selected_model ?? "Trained" : "Not trained")}</strong><small>Persisted per-dataset run artifacts</small></article>
      </section>

      {path === "/reports" && !isDefaultWorkspace && activeDashboard && (
        <article className="panel utility-panel">
          <div className="panel-heading">
            <div>
              <h2>Executive Intelligence Report Preview · {activeDashboard.name}</h2>
              <p>Generated live from dataset profiling and active training run {activeDashboard.active_run_id ?? "—"}</p>
            </div>
          </div>
          <div className="grounded-insights-grid">
            {[
              { title: "Patterns", items: activeDashboard.insights.patterns },
              { title: "Distributions & Outliers", items: activeDashboard.insights.distributions },
              { title: "Relationships", items: activeDashboard.insights.relationships },
              { title: "Models & Caveats", items: [...activeDashboard.insights.model_performance, ...activeDashboard.insights.limitations] },
            ].map((sec) => (
              <div key={sec.title} className="insight-section-box">
                <strong>{sec.title}</strong>
                <ul>{sec.items.map((line, i) => <li key={i}>{line}</li>)}</ul>
              </div>
            ))}
          </div>
        </article>
      )}

      <article className="panel utility-panel"><div className="panel-heading"><div><h2>Workspace details</h2><p>Current capability and operational notes</p></div></div><ul className="utility-list">{page.details.map((detail) => <li key={detail}>{detail}</li>)}</ul></article>

      {path === "/features" && isDefaultWorkspace && <article className="panel analysis-chart">
        <div className="panel-heading"><div><h2>{importance?.method ?? "Global explanation"}</h2><p>{importance?.warning ?? importance?.message ?? "Train the models to calculate feature contributions."}</p></div></div>
        {importance?.features.length ? <div className="chart-area"><ResponsiveContainer width="100%" height="100%"><BarChart data={importance.features.slice(0, 15)} layout="vertical" margin={{ top: 0, right: 20, left: 90, bottom: 0 }}><CartesianGrid horizontal={false} stroke="#D8D1C7" /><XAxis type="number" axisLine={false} tickLine={false} /><YAxis type="category" dataKey="feature" width={90} axisLine={false} tickLine={false} tick={{ fill: "#777B84", fontSize: 10 }} /><Tooltip /><Bar dataKey={importance.method === "TreeSHAP" ? "mean_absolute_shap" : "importance"} name="Importance" fill="#22B573" radius={[0, 4, 4, 0]} /></BarChart></ResponsiveContainer></div> : <div className="chart-empty">{importance?.available === false ? importance.message : "Global SHAP values are not available yet."}</div>}
      </article>}

      {path === "/monitoring" && <article className="panel table-panel">
        <div className="panel-heading"><div><h2>Measured monitoring status</h2><p>Values are sourced from the active artifacts and persisted simulator predictions.</p></div></div>
        {monitoring ? <div className="table-scroll"><table><tbody>{Object.entries(monitoring).filter(([key]) => key !== "metrics" && key !== "data_quality" && key !== "risk_distribution" && key !== "split" && key !== "drift").map(([key, value]) => <tr key={key}><th>{key.replaceAll("_", " ")}</th><td>{typeof value === "object" ? JSON.stringify(value) : String(value ?? "—")}</td></tr>)}</tbody></table>
          {Object.prototype.hasOwnProperty.call(monitoring, "data_quality") && <pre className="monitor-json">{JSON.stringify(monitoring.data_quality, null, 2)}</pre>}
          {Object.prototype.hasOwnProperty.call(monitoring, "risk_distribution") && <pre className="monitor-json">{JSON.stringify(monitoring.risk_distribution, null, 2)}</pre>}
          {Object.prototype.hasOwnProperty.call(monitoring, "metrics") && <pre className="monitor-json">{JSON.stringify(monitoring.metrics, null, 2)}</pre>}
          {Object.prototype.hasOwnProperty.call(monitoring, "drift") && <pre className="monitor-json">{JSON.stringify(monitoring.drift, null, 2)}</pre>}
        </div> : <div className="chart-empty">Loading monitoring data…</div>}
      </article>}
    </div>
  );
}
