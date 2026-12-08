import { useEffect, useMemo, useState } from "react";
import { ArrowDown, ArrowUp, ChevronDown, ChevronRight, Lightbulb, Sparkles } from "lucide-react";
import { CartesianGrid, ResponsiveContainer, Scatter, ScatterChart, Tooltip, XAxis, YAxis } from "recharts";
import { Link } from "react-router-dom";
import ChartPanel from "../components/ChartPanel";
import PageHeading from "../components/PageHeading";
import { useWorkspace } from "../context/WorkspaceContext";
import { api, type ModelsResponse } from "../services/api";
import { universalApi } from "../services/universalApi";

const plainNotes: Array<{ key: string; increases: boolean; text: string }> = [
  { key: "cart_value_inr", increases: true, text: "Higher cart value may increase abandonment risk." },
  { key: "items_in_cart", increases: true, text: "More items can sometimes lead to checkout hesitation." },
  { key: "coupon_used", increases: false, text: "Using a coupon generally reduces checkout drop-off." },
  { key: "session_duration_sec", increases: false, text: "Longer session duration often reflects higher purchase interest." },
];

const displayName = (value: string) => value.replaceAll("_", " ").replace(/\b\w/g, (c) => c.toUpperCase());

function UniversalWhyView() {
  const { activeDatasetId, activeDetail, activeDashboard, startOneClickAutoML, activeJob } = useWorkspace();
  const [explainData, setExplainData] = useState<Awaited<ReturnType<typeof universalApi.getExplain>> | null>(null);
  const [advancedOpen, setAdvancedOpen] = useState(false);

  useEffect(() => {
    if (!activeDashboard?.trained) { setExplainData(null); return; }
    universalApi.getExplain(activeDatasetId).then(setExplainData).catch(() => {});
  }, [activeDatasetId, activeDashboard?.trained, activeDashboard?.active_run_id]);

  if (!activeDetail || !activeDashboard) return <div className="page-loading">Loading…</div>;

  const jobRunning = activeJob?.status === "queued" || activeJob?.status === "running";
  const shapRows = explainData?.explainability?.global_shap ?? [];
  const maxVal = Math.max(...shapRows.map((r) => r.mean_abs_shap), 0.0001);
  const dependence = explainData?.explainability?.dependence ?? [];

  return (
    <div className="page-stack">
      <PageHeading
        title={`Why outcomes happen in ${activeDetail.dataset.name}`}
        description="Understand which dataset features carry the strongest influence in your trained model."
      />

      {!activeDashboard.trained ? (
        <div className="empty-panel">
          <div className="empty-icon"><Sparkles size={20} /></div>
          <h2 style={{ margin: 0 }}>Train models first</h2>
          <p style={{ margin: 0, color: "#626872" }}>Run training to uncover key drivers in your dataset.</p>
          <button type="button" className="button button-primary" disabled={jobRunning} onClick={() => void startOneClickAutoML()}>
            {jobRunning ? "Training…" : "Start training"}
          </button>
        </div>
      ) : (
        <>
          <div className="two-col-grid">
            <article className="panel">
              <div className="panel-heading"><h2>Top influencing factors</h2></div>
              {shapRows.length > 0 ? (
                <div className="hbar-list">
                  {shapRows.slice(0, 6).map((item) => (
                    <div className="hbar-row" key={item.feature}>
                      <span className="hbar-row-label">{displayName(item.feature)}</span>
                      <div className="hbar-track">
                        <div className="hbar-fill" style={{ width: `${Math.min(100, (item.mean_abs_shap / maxVal) * 100)}%` }} />
                      </div>
                      <span className="hbar-val">{item.mean_abs_shap.toFixed(2)}</span>
                    </div>
                  ))}
                </div>
              ) : (
                <p style={{ color: "#8E95A0", fontSize: 13 }}>Global factor weights are not available for unsupervised or univariate models.</p>
              )}
            </article>

            <article className="panel">
              <div className="panel-heading"><h2>In simple words</h2></div>
              <div className="check-list">
                {shapRows.slice(0, 4).map((item) => (
                  <div className="check-item" key={item.feature}>
                    <span className="check-badge"><ArrowUp size={11} /></span>
                    <span><strong>{displayName(item.feature)}</strong> strongly shapes predictions in this dataset.</span>
                  </div>
                ))}
              </div>
            </article>
          </div>

          <div className="callout callout-peach">
            <Lightbulb size={18} color="#FF6B35" style={{ flexShrink: 0 }} />
            <div>
              <strong>Key takeaway:</strong> {explainData?.explainability?.note ?? "Importance scores measure predictive association in your dataset, not cause-and-effect."}
            </div>
          </div>

          {dependence.length > 0 && (
            <div className="accordion">
              <button type="button" className="accordion-trigger" aria-expanded={advancedOpen} onClick={() => setAdvancedOpen((o) => !o)}>
                <span>Advanced Details (SHAP Dependence Plots)</span>
                {advancedOpen ? <ChevronDown size={16} /> : <ChevronRight size={16} />}
              </button>
              {advancedOpen && (
                <div className="accordion-body">
                  <div className="two-col-grid">
                    {dependence.map((dep) => (
                      <ChartPanel key={dep.feature} title={`SHAP Dependence: ${dep.feature}`} description="Feature value vs prediction impact">
                        <div className="chart-area">
                          <ResponsiveContainer width="100%" height="100%">
                            <ScatterChart>
                              <CartesianGrid stroke="#E8E1D7" />
                              <XAxis type="number" dataKey="x" name={dep.feature} tick={{ fill: "#8E95A0", fontSize: 10 }} />
                              <YAxis type="number" dataKey="shap" name="SHAP" tick={{ fill: "#8E95A0", fontSize: 10 }} />
                              <Tooltip />
                              <Scatter data={dep.points} fill="#FF6B35" />
                            </ScatterChart>
                          </ResponsiveContainer>
                        </div>
                      </ChartPanel>
                    ))}
                  </div>
                </div>
              )}
            </div>
          )}
        </>
      )}
    </div>
  );
}

export default function FeatureImportance({ mode: _mode = "why" }: { mode?: "why" | "importance" }) {
  const { isDefaultWorkspace } = useWorkspace();
  const [models, setModels] = useState<ModelsResponse | null>(null);
  const [result, setResult] = useState<Awaited<ReturnType<typeof api.globalShap>> | null>(null);
  const [advancedOpen, setAdvancedOpen] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    if (!isDefaultWorkspace) return;
    api.models()
      .then((res) => {
        setModels(res);
        if (res.trained && res.selected_model) {
          return api.globalShap(res.selected_model).then(setResult);
        }
      })
      .catch((cause: Error) => setError(cause.message));
  }, [isDefaultWorkspace]);

  const topReasons = useMemo(() => {
    const rows = result?.features ?? [];
    const values = rows
      .map((row) => ({
        feature: row.feature,
        score: result?.method === "TreeSHAP"
          ? row.mean_absolute_shap ?? row.importance ?? 0
          : row.importance ?? row.mean_absolute_shap ?? 0,
      }))
      .sort((a, b) => b.score - a.score)
      .slice(0, 5);
    const total = values.reduce((s, r) => s + r.score, 0) || 1;
    return values.map((v) => ({ feature: v.feature, share: v.score / total }));
  }, [result]);

  if (!isDefaultWorkspace) return <UniversalWhyView />;

  const maxShare = Math.max(...topReasons.map((r) => r.share), 0.01);

  return (
    <div className="page-stack">
      <PageHeading
        title="Why carts are left"
        description="Understand the main factors that increase the chance of abandonment."
      />

      {error && <div className="alert error">{error}</div>}

      {!models?.trained ? (
        <div className="empty-panel">
          <div className="empty-icon"><Sparkles size={20} /></div>
          <h2 style={{ margin: 0 }}>Train models first</h2>
          <p style={{ margin: 0, color: "#626872" }}>Go to Models to train and calculate top abandonment reasons.</p>
          <Link className="button button-primary" to="/models">Open Models</Link>
        </div>
      ) : (
        <>
          <div className="two-col-grid">
            <article className="panel">
              <div className="panel-heading">
                <h2>Top influencing factors</h2>
              </div>
              <div className="hbar-list">
                {topReasons.map((item) => (
                  <div className="hbar-row" key={item.feature}>
                    <span className="hbar-row-label">{displayName(item.feature)}</span>
                    <div className="hbar-track">
                      <div className="hbar-fill" style={{ width: `${Math.min(100, (item.share / maxShare) * 100)}%` }} />
                    </div>
                    <span className="hbar-val">{item.share.toFixed(2)}</span>
                  </div>
                ))}
              </div>
            </article>

            <article className="panel">
              <div className="panel-heading">
                <h2>In simple words</h2>
              </div>
              <div className="check-list">
                {plainNotes.map((item) => (
                  <div className="check-item" key={item.key}>
                    <span className={`check-badge${item.increases ? " is-risk" : ""}`}>
                      {item.increases ? <ArrowUp size={11} /> : <ArrowDown size={11} />}
                    </span>
                    <span>{item.text}</span>
                  </div>
                ))}
              </div>
            </article>
          </div>

          <div className="callout callout-peach">
            <Lightbulb size={18} color="#FF6B35" style={{ flexShrink: 0 }} />
            <div>
              <strong>Key takeaway:</strong> Focus on high-value carts where no coupon was applied — small targeted incentives should be tested carefully via Plan a Nudge.
            </div>
          </div>

          <div className="accordion">
            <button type="button" className="accordion-trigger" aria-expanded={advancedOpen} onClick={() => setAdvancedOpen((o) => !o)}>
              <span>Advanced Details ({result?.method ?? "SHAP"} &amp; Limitations)</span>
              {advancedOpen ? <ChevronDown size={16} /> : <ChevronRight size={16} />}
            </button>
            {advancedOpen && (
              <div className="accordion-body">
                <p style={{ margin: 0, fontSize: 13, color: "#626872" }}>
                  {result?.warning ?? result?.message ?? "Scores reflect synthetic model associations, not verified causal impact."}
                </p>
              </div>
            )}
          </div>
        </>
      )}
    </div>
  );
}
