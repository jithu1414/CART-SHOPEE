import { useEffect, useMemo, useState } from "react";
import { ChartNoAxesCombined, CircleHelp, Info, Play, Sparkles } from "lucide-react";
import {
  Bar, BarChart, CartesianGrid, ResponsiveContainer, Scatter, ScatterChart, Tooltip, XAxis, YAxis,
} from "recharts";
import { Link } from "react-router-dom";
import ChartPanel from "../components/ChartPanel";
import PageHeading from "../components/PageHeading";
import { useWorkspace } from "../context/WorkspaceContext";
import { api, type ModelsResponse } from "../services/api";
import { universalApi } from "../services/universalApi";

const descriptions: Record<string, string> = {
  cart_value_inr: "Observed basket value used by the abandonment classifier.",
  items_in_cart: "Number of items recorded in the session cart.",
  session_duration_sec: "Session duration captured in seconds.",
  pages_viewed: "Number of pages viewed during the current session.",
  product_views: "Recorded product-view count for the session.",
  visitor_type: "Dataset visitor cohort label (such as new or returning).",
  product_category: "Recorded product category for the current cart.",
  discount_percent: "Discount percentage associated with the session.",
  coupon_used: "Whether the session record indicates coupon use.",
  previous_purchases: "Prior-purchase count in the synthetic session record.",
  days_since_last_visit: "Elapsed days since the recorded previous visit.",
  device_type: "Device label recorded for the session.",
  traffic_source: "Traffic source label recorded for the session.",
};

const displayName = (value: string) => value.replaceAll("_", " ");

export function UniversalExplainabilityView() {
  const { activeDatasetId, activeDetail, activeDashboard, activeJob, startOneClickAutoML } = useWorkspace();
  const [explainData, setExplainData] = useState<Awaited<ReturnType<typeof universalApi.getExplain>> | null>(null);
  const [error, setError] = useState("");

  useEffect(() => {
    if (!activeDashboard?.trained) {
      setExplainData(null);
      return;
    }
    universalApi.getExplain(activeDatasetId)
      .then((res) => { setExplainData(res); setError(""); })
      .catch((cause: Error) => setError(cause.message));
  }, [activeDatasetId, activeDashboard?.trained, activeDashboard?.active_run_id]);

  const jobRunning = activeJob?.status === "queued" || activeJob?.status === "running";
  if (!activeDetail || !activeDashboard) {
    return <div className="page-loading">Loading explainability workspace…</div>;
  }

  const shapRows = explainData?.explainability?.global_shap ?? [];
  const dependencePlots = explainData?.explainability?.dependence ?? [];
  const scoreInfo = explainData?.score_explanation ?? activeDashboard.score_explanation;

  return (
    <div className="page-stack">
      <PageHeading
        eyebrow={`EXPLAINABILITY & SHAP  /  ${activeDetail.dataset.name}`}
        title="What Drives the Model Score?"
        description="Global SHAP attributions, feature dependence plots, native feature importance, and metric generalization analysis."
        action={
          <button
            type="button"
            className="button button-primary"
            disabled={jobRunning}
            onClick={() => void startOneClickAutoML()}
          >
            <Play size={15} /> {jobRunning ? "AutoML Running…" : "Analyze & Train All Models"}
          </button>
        }
      />

      {error && <div className="alert error">{error}</div>}
      <div className="notice notice-amber">
        <span className="notice-icon"><CircleHelp size={17} /></span>
        <span>{explainData?.explainability?.note ?? "Feature importance and SHAP values quantify association with model predictions, not causal proof."}</span>
        <span className="notice-tag">{explainData?.explainability?.method ?? "SHAP / IMPORTANCE"}</span>
      </div>

      {!activeDashboard.trained ? (
        <div className="empty-panel">
          <div className="empty-icon"><ChartNoAxesCombined size={22} /></div>
          <h2>Train Models to Compute SHAP &amp; Importance</h2>
          <p>Run One-Click AutoML to evaluate models and generate global SHAP + dependence plots.</p>
          <button type="button" className="button button-primary" disabled={jobRunning} onClick={() => void startOneClickAutoML()}>
            <Play size={15} /> Analyze &amp; Train All Models
          </button>
        </div>
      ) : (
        <>
          {scoreInfo?.available && (
            <section className="panel importance-summary">
              <div className="importance-summary-icon"><Sparkles size={20} /></div>
              <div>
                <span>{explainData?.explainability?.method ?? "Model Driver Summary"}</span>
                <strong>{scoreInfo.selected_model} · {scoreInfo.fit_diagnosis?.replaceAll("_", " ") ?? "Evaluated"}</strong>
                <small>{scoreInfo.metric_formula} ({scoreInfo.train_vs_validation})</small>
              </div>
              <span className="importance-note"><Info size={14} /> Run {explainData?.run_id}</span>
            </section>
          )}

          <section className="dashboard-grid">
            <ChartPanel
              title={`Global SHAP / Importance (${explainData?.selected_model ?? ""})`}
              description={explainData?.explainability?.available ? `Mean |SHAP| magnitude across ${explainData.explainability.sample_size} rows` : "Relative feature importance weights"}
            >
              {shapRows.length > 0 ? (
                <div className="chart-area importance-chart">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={shapRows.slice(0, 10)} layout="vertical" margin={{ top: 4, right: 20, left: 28, bottom: 0 }}>
                      <CartesianGrid horizontal={false} stroke="#D8D1C7" />
                      <XAxis type="number" tick={{ fill: "#777B84", fontSize: 10 }} axisLine={false} tickLine={false} />
                      <YAxis type="category" dataKey="feature" width={120} tick={{ fill: "#3D4048", fontSize: 10 }} axisLine={false} tickLine={false} />
                      <Tooltip />
                      <Bar dataKey="mean_abs_shap" name="Mean |SHAP| / Weight" fill="#FF5A1F" radius={[0, 6, 6, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              ) : (
                <div className="chart-empty">Native importance / SHAP is not defined for unsupervised cluster or time-series baseline models.</div>
              )}
            </ChartPanel>

            {scoreInfo?.available && (
              <article className="panel utility-panel">
                <div className="panel-heading">
                  <div>
                    <h2>Generalization &amp; Hyperparameter Diagnostics</h2>
                    <p>Overfitting/underfitting analysis and tuned parameters</p>
                  </div>
                </div>
                <ul className="utility-list">
                  <li><strong>Selection Basis:</strong> {scoreInfo.selection_basis}</li>
                  <li><strong>Train vs Validation:</strong> {scoreInfo.train_vs_validation}</li>
                  <li><strong>Diagnosis:</strong> {scoreInfo.diagnosis_note}</li>
                  <li><strong>Best Parameters:</strong> <code>{JSON.stringify(scoreInfo.hyperparameters)}</code></li>
                </ul>
              </article>
            )}
          </section>

          {dependencePlots.length > 0 && (
            <section className="dashboard-grid">
              {dependencePlots.map((dep) => (
                <ChartPanel
                  key={dep.feature}
                  title={`SHAP Dependence: ${dep.feature}`}
                  description="Feature value (X) vs. SHAP impact on prediction (Y)"
                >
                  <div className="chart-area">
                    <ResponsiveContainer width="100%" height="100%">
                      <ScatterChart margin={{ top: 10, right: 12, left: -12, bottom: 0 }}>
                        <CartesianGrid stroke="#D8D1C7" />
                        <XAxis type="number" dataKey="x" name={dep.feature} tick={{ fill: "#6E737D", fontSize: 10 }} />
                        <YAxis type="number" dataKey="shap" name="SHAP impact" tick={{ fill: "#6E737D", fontSize: 10 }} />
                        <Tooltip cursor={{ strokeDasharray: "3 3" }} />
                        <Scatter data={dep.points} fill="#FF5A1F" />
                      </ScatterChart>
                    </ResponsiveContainer>
                  </div>
                </ChartPanel>
              ))}
            </section>
          )}
        </>
      )}
    </div>
  );
}

export default function FeatureImportance() {
  const { isDefaultWorkspace } = useWorkspace();
  const [models, setModels] = useState<ModelsResponse | null>(null);
  const [model, setModel] = useState("");
  const [result, setResult] = useState<Awaited<ReturnType<typeof api.globalShap>> | null>(null);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    if (!isDefaultWorkspace) return;
    api.models().then((response) => {
      setModels(response);
      setModel(response.selected_model ?? response.models[0]?.name ?? "");
    }).catch((cause: Error) => setError(cause.message));
  }, [isDefaultWorkspace]);

  useEffect(() => {
    if (!isDefaultWorkspace || !model || !models?.trained) return;
    let active = true;
    setBusy(true);
    setError("");
    api.globalShap(model)
      .then((value) => { if (active) setResult(value); })
      .catch((cause: Error) => { if (active) setError(cause.message); })
      .finally(() => { if (active) setBusy(false); });
    return () => { active = false; };
  }, [isDefaultWorkspace, model, models?.trained]);

  const topFeatures = useMemo(() => {
    const rows = result?.features ?? [];
    const values = rows.map((row) => ({
      feature: row.feature,
      importance: result?.method === "TreeSHAP"
        ? row.mean_absolute_shap ?? row.importance ?? 0
        : row.importance ?? row.mean_absolute_shap ?? 0,
    })).sort((a, b) => b.importance - a.importance).slice(0, 5);
    const total = values.reduce((sum, row) => sum + row.importance, 0);
    return values.map((row) => ({ ...row, share: total ? row.importance / total : 0 }));
  }, [result]);

  if (!isDefaultWorkspace) {
    return <UniversalExplainabilityView />;
  }

  return (
    <div className="page-stack">
      <PageHeading
        eyebrow="MACHINE LEARNING  /  INTERPRETABILITY"
        title="What drives the model score?"
        description="Inspect global feature contribution summaries from the selected trained CartSense model."
        action={<label className="select-inline model-select"><span>Model</span><select value={model} onChange={(event) => setModel(event.target.value)} disabled={!models?.trained}>{(models?.models ?? []).map((item) => <option key={item.name} value={item.name}>{item.name}</option>)}</select></label>}
      />
      {error && <div className="alert error">{error}</div>}
      <div className="notice notice-amber"><span className="notice-icon"><CircleHelp size={17} /></span><span>Feature contribution is model behavior, not causation. Scores are computed for synthetic records and do not establish which customer action would change an outcome.</span><span className="notice-tag">MODEL ASSOCIATION</span></div>

      {!models?.trained ? (
        <div className="empty-panel">
          <div className="empty-icon"><ChartNoAxesCombined size={22} /></div>
          <h2>{models?.dataset_available ? "Train models to inspect features" : "Dataset not available"}</h2>
          <p>Global SHAP or native model importance becomes available after the existing models have been trained.</p>
          <Link className="button button-primary" to="/models">Open Model Lab</Link>
        </div>
      ) : (
        <>
          <section className="panel importance-summary">
            <div className="importance-summary-icon"><Sparkles size={20} /></div>
            <div><span>{result?.method ?? "Model explanation"}</span><strong>{model.toUpperCase()} · Top five</strong><small>{result?.warning ?? result?.message ?? "Loading feature contributions…"}</small></div>
            <span className="importance-note"><Info size={14} /> Relative share of displayed values</span>
          </section>

          <section className="dashboard-grid dashboard-grid-main">
            <ChartPanel title="Top 5 important features" description={busy ? "Calculating model explanation…" : "Ordered by global contribution magnitude"}>
              {topFeatures.length ? <div className="chart-area importance-chart">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={topFeatures} layout="vertical" margin={{ top: 2, right: 20, left: 18, bottom: 0 }}>
                    <CartesianGrid horizontal={false} stroke="#D8D1C7" />
                    <XAxis type="number" tickFormatter={(value: number) => `${Math.round(value * 100)}%`} axisLine={false} tickLine={false} tick={{ fill: "#777B84", fontSize: 9 }} />
                    <YAxis type="category" dataKey="feature" width={130} tickFormatter={displayName} axisLine={false} tickLine={false} tick={{ fill: "#55575B", fontSize: 10 }} />
                    <Tooltip formatter={(value: number) => [`${(value * 100).toFixed(1)}%`, "Displayed-share"]} />
                    <Bar dataKey="share" name="Relative share" fill="#FF5A1F" radius={[0, 6, 6, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div> : <div className="chart-empty">{result?.message ?? "Feature importance is unavailable for this model."}</div>}
            </ChartPanel>
            <ChartPanel title="Feature notes" description="What each recorded input represents">
              <div className="feature-note-list">
                {topFeatures.map((item, index) => <div className="feature-note" key={item.feature}><span className="feature-rank">{String(index + 1).padStart(2, "0")}</span><div><strong>{displayName(item.feature)}</strong><p>{descriptions[item.feature] ?? "A session attribute provided to the model's preprocessing pipeline."}</p></div><b>{(item.share * 100).toFixed(1)}%</b></div>)}
              </div>
            </ChartPanel>
          </section>
          <article className="panel note-panel"><strong>SHAP functionality preserved</strong><p>{result?.method === "TreeSHAP" ? "TreeSHAP global contributions are available for this model. Use the prediction simulator for a per-session explanation when supported." : "This model reports native feature importance rather than SHAP values. Use the prediction simulator for local explanations where supported."} Importance percentages above are normalized only within the displayed top five; they are not outcome probabilities.</p></article>
        </>
      )}
    </div>
  );
}
