import { useEffect, useMemo, useState, type FormEvent } from "react";
import { ArrowRight, CircleHelp, LoaderCircle, Play, ShieldCheck, Sparkles } from "lucide-react";
import PageHeading from "../components/PageHeading";
import { useWorkspace } from "../context/WorkspaceContext";
import { api, type EdaCharts, type ModelsResponse, type Prediction, type SessionInput } from "../services/api";
import { universalApi } from "../services/universalApi";

const percent = (value: number) => `${(value * 100).toFixed(1)}%`;
const modelNames: Record<string, string> = { adaboost: "AdaBoost", xgboost: "XGBoost", catboost: "CatBoost" };

function UniversalPredictionStudio() {
  const { activeDatasetId, activeDetail, activeDashboard, startOneClickAutoML, activeJob } = useWorkspace();
  const [modelName, setModelName] = useState("");
  const [inputs, setInputs] = useState<Record<string, any>>({});
  const [result, setResult] = useState<Record<string, any> | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    const schema = activeDashboard?.feature_schema ?? [];
    const next: Record<string, any> = {};
    for (const field of schema) {
      next[field.name] = field.default ?? "";
    }
    setInputs(next);
    setModelName(activeDashboard?.selected_model ?? activeDashboard?.models[0]?.name ?? "");
    setResult(null);
    setError("");
  }, [activeDatasetId, activeDashboard?.active_run_id]);

  async function submit(event: FormEvent) {
    event.preventDefault();
    if (!activeDashboard?.trained) return;
    setBusy(true);
    setError("");
    try {
      const payload: Record<string, any> = {};
      for (const field of activeDashboard.feature_schema) {
        const raw = inputs[field.name] ?? field.default;
        payload[field.name] = field.kind === "numeric" && raw !== "" ? Number(raw) : raw;
      }
      const res = await universalApi.predict(activeDatasetId, payload, modelName || undefined);
      setResult(res);
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Prediction failed.");
    } finally {
      setBusy(false);
    }
  }

  if (!activeDashboard || !activeDetail) {
    return <div className="page-loading">Loading prediction studio…</div>;
  }

  const jobRunning = activeJob?.status === "queued" || activeJob?.status === "running";

  return (
    <div className="page-stack">
      <PageHeading
        eyebrow={`PREDICTION STUDIO  /  ${activeDetail.dataset.name}`}
        title="Live Inference & Local Explainability"
        description={`Auto-generated feature inputs from the trained ${activeDashboard.task_type.replaceAll("_", " ")} pipeline with local SHAP feature attributions.`}
        action={<span className="live-tag"><span /> {activeDashboard.selected_model ?? "Not trained"}</span>}
      />

      {error && <div className="alert error">{error}</div>}

      {!activeDashboard.trained ? (
        <div className="empty-panel">
          <h2>Models Not Trained Yet</h2>
          <p>Run One-Click AutoML to fit a prediction pipeline and generate the interactive input schema.</p>
          <button
            type="button"
            className="button button-primary"
            disabled={jobRunning}
            onClick={() => void startOneClickAutoML()}
          >
            <Play size={15} /> {jobRunning ? "AutoML Running…" : "Analyze & Train All Models"}
          </button>
        </div>
      ) : (
        <div className="simulator-layout">
          <form className="panel simulator-form" onSubmit={submit}>
            <div className="panel-heading">
              <div>
                <h2>{activeDashboard.name} Inputs</h2>
                <p>Missing values fall back to training medians and modes automatically.</p>
              </div>
              <span className="scenario-tag"><Sparkles size={14} /> {activeDashboard.feature_schema.length} features</span>
            </div>

            <div className="form-grid" style={{ marginBottom: 14 }}>
              <label className="field">
                <span>Model</span>
                <select value={modelName} onChange={(e) => setModelName(e.target.value)}>
                  {activeDashboard.models.map((m) => (
                    <option key={m.name} value={m.name}>
                      {m.label || m.name}{m.name === activeDashboard.selected_model ? " (Best)" : ""}
                    </option>
                  ))}
                </select>
              </label>
            </div>

            <div className="form-grid">
              {activeDashboard.feature_schema.map((field) => (
                <label key={field.name} className="field">
                  <span>{field.name}</span>
                  {field.options && field.options.length > 0 ? (
                    <select
                      value={String(inputs[field.name] ?? field.default ?? "")}
                      onChange={(e) => setInputs((prev) => ({ ...prev, [field.name]: e.target.value }))}
                    >
                      {field.options.map((opt) => <option key={opt} value={opt}>{opt}</option>)}
                    </select>
                  ) : (
                    <input
                      type={field.kind === "numeric" ? "number" : "text"}
                      step="any"
                      value={inputs[field.name] ?? ""}
                      onChange={(e) => setInputs((prev) => ({ ...prev, [field.name]: e.target.value }))}
                      required
                    />
                  )}
                </label>
              ))}
            </div>

            <div className="simulator-submit-row">
              <button type="submit" className="button button-primary" disabled={busy}>
                {busy ? <><LoaderCircle className="spin" size={16} /> Scoring…</> : <><Sparkles size={16} /> Run Prediction <ArrowRight size={15} /></>}
              </button>
              <span className="model-chip">Isolated artifact pipeline</span>
            </div>
          </form>

          <aside className="panel result-panel simulator-result-panel">
            <div className="panel-heading">
              <div><h2>Prediction Output</h2><p>Model result + local feature contributions</p></div>
              <span className="result-spark"><Sparkles size={16} /></span>
            </div>
            {!result ? (
              <div className="result-empty">
                <div className="result-orb"><Sparkles size={20} /></div>
                <strong>Ready for inference</strong>
                <span>Submit inputs to run prediction and inspect per-feature SHAP drivers.</span>
              </div>
            ) : (
              <div className="result-content" style={{ textAlign: "left" }}>
                <span className="result-class positive">{result.task_type.replaceAll("_", " ").toUpperCase()}</span>
                <p style={{ fontWeight: 700, fontSize: 15, marginTop: 10 }}>{result.summary}</p>

                {result.probabilities && Object.keys(result.probabilities).length > 0 && (
                  <div className="explanation-box">
                    <strong>Class Probabilities</strong>
                    <ul>
                      {Object.entries(result.probabilities).map(([cls, prob]) => (
                        <li key={cls}><span>{cls}</span><b>{(Number(prob) * 100).toFixed(1)}%</b></li>
                      ))}
                    </ul>
                  </div>
                )}

                {result.task_type === "regression" && (
                  <div className="explanation-box">
                    <strong>95% Residual Reference Interval</strong>
                    <p>{result.interval_low} to {result.interval_high} (std = {result.uncertainty_std})</p>
                  </div>
                )}

                {result.cluster_distances && (
                  <div className="explanation-box">
                    <strong>Distance to Cluster Centroids</strong>
                    <ul>
                      {Object.entries(result.cluster_distances).map(([c, d]) => (
                        <li key={c}><span>{c}</span><b>{String(d)}</b></li>
                      ))}
                    </ul>
                  </div>
                )}

                {result.forecast && (
                  <div className="explanation-box">
                    <strong>Multi-Step Forecast</strong>
                    <ul>
                      {result.forecast.slice(0, 10).map((pt: any) => (
                        <li key={pt.step}><span>{pt.date}</span><b>{pt.forecast} ({pt.lower}–{pt.upper})</b></li>
                      ))}
                    </ul>
                  </div>
                )}

                {result.local_explanation?.available && result.local_explanation.contributions?.length > 0 && (
                  <div className="explanation-box">
                    <strong>Local Feature Attributions ({result.local_explanation.method})</strong>
                    <ul>
                      {result.local_explanation.contributions.map((item: { feature: string; contribution: number }) => (
                        <li key={item.feature}>
                          <span>{item.feature}</span>
                          <b className={item.contribution >= 0 ? "contrib-positive" : "contrib-negative"}>
                            {item.contribution >= 0 ? "+" : ""}{item.contribution.toFixed(4)}
                          </b>
                        </li>
                      ))}
                    </ul>
                  </div>
                )}

                <small className="prediction-id">
                  Prediction #{result.prediction_id} · {result.model} · {result.inference_latency_ms} ms
                </small>
              </div>
            )}
          </aside>
        </div>
      )}
    </div>
  );
}

export default function Simulator() {
  const { isDefaultWorkspace } = useWorkspace();
  const [defaults, setDefaults] = useState<SessionInput | null>(null);
  const [charts, setCharts] = useState<EdaCharts | null>(null);
  const [models, setModels] = useState<ModelsResponse | null>(null);
  const [cartValue, setCartValue] = useState("");
  const [items, setItems] = useState("");
  const [category, setCategory] = useState("");
  const [visitorType, setVisitorType] = useState("");
  const [couponUsed, setCouponUsed] = useState("false");
  const [prediction, setPrediction] = useState<Prediction | null>(null);
  const [explanation, setExplanation] = useState<Awaited<ReturnType<typeof api.explain>> | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    if (!isDefaultWorkspace) return;
    let active = true;
    Promise.all([api.simulatorDefaults(), api.charts(), api.models()])
      .then(([source, chartData, modelData]) => {
        if (!active) return;
        setDefaults(source.features);
        setCharts(chartData);
        setModels(modelData);
        setCartValue(String(source.features.cart_value_inr));
        setItems(String(source.features.items_in_cart));
        setCategory(source.features.product_category);
        setVisitorType(source.features.visitor_type);
        setCouponUsed(String(Boolean(source.features.coupon_used)));
      })
      .catch((cause: Error) => { if (active) setError(cause.message); });
    return () => { active = false; };
  }, [isDefaultWorkspace]);

  const effectiveFeatures = useMemo((): SessionInput | null => {
    if (!defaults) return null;
    return {
      ...defaults,
      cart_value_inr: Number(cartValue),
      items_in_cart: Number(items),
      product_category: category,
      visitor_type: visitorType,
      coupon_used: couponUsed === "true",
    };
  }, [defaults, cartValue, items, category, visitorType, couponUsed]);

  const categories = useMemo(() => {
    const values = (charts?.abandonment_by_product_category ?? []).map((row) => row.name);
    if (category && !values.includes(category)) values.unshift(category);
    return values;
  }, [charts, category]);
  const visitorTypes = useMemo(() => {
    const values = (charts?.abandonment_by_visitor_type ?? []).map((row) => row.name);
    if (visitorType && !values.includes(visitorType)) values.unshift(visitorType);
    return values;
  }, [charts, visitorType]);
  const selectedModel = models?.selected_model ?? "";

  if (!isDefaultWorkspace) {
    return <UniversalPredictionStudio />;
  }

  async function submit(event: FormEvent) {
    event.preventDefault();
    if (!effectiveFeatures || !selectedModel) return;
    setBusy(true);
    setError("");
    setPrediction(null);
    setExplanation(null);
    try {
      const result = await api.predict(effectiveFeatures, selectedModel);
      setPrediction(result);
      try {
        setExplanation(await api.explain(effectiveFeatures, selectedModel));
      } catch (cause) {
        setExplanation({
          available: false,
          method: null,
          message: cause instanceof Error ? cause.message : "Model explanation is unavailable.",
          contributions: [],
        });
      }
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Prediction failed.");
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="page-stack">
      <PageHeading
        eyebrow="MACHINE LEARNING  /  LIVE INFERENCE"
        title="Try a cart scenario."
        description="Five controls in, one model-backed abandonment estimate out. Remaining session context comes from dataset-derived defaults."
        action={<span className="live-tag"><span /> API-connected</span>}
      />
      <div className="notice notice-amber"><span className="notice-icon"><CircleHelp size={17} /></span><span>Inputs are scenario values and the model predicts abandonment, not customer intent or nudge response. Unshown features use median and most-common values from the loaded synthetic dataset.</span><span className="notice-tag">MODEL OUTPUT</span></div>
      {error && <div className="alert error">{error}</div>}
      {!models?.dataset_available && models && <div className="alert error">The synthetic CSV is missing from backend/data. Predictions are disabled until it is restored.</div>}

      <div className="simulator-layout simulator-layout-simple">
        <form className="panel simulator-form" onSubmit={submit}>
          <div className="panel-heading"><div><h2>Cart scenario</h2><p>Enter the five attributes you want to test.</p></div><span className="scenario-tag"><Sparkles size={14} /> 5 inputs</span></div>
          <div className="form-grid simulator-five-fields">
            <label className="field"><span>Cart value (₹)</span><input type="number" min="0" max="100000000" step="any" value={cartValue} onChange={(event) => setCartValue(event.target.value)} required disabled={!defaults} /></label>
            <label className="field"><span>Number of items</span><input type="number" min="0" max="1000" step="1" value={items} onChange={(event) => setItems(event.target.value)} required disabled={!defaults} /></label>
            <label className="field"><span>Product category</span><select value={category} onChange={(event) => setCategory(event.target.value)} required disabled={!defaults}><option value="" disabled>Select category</option>{categories.map((value) => <option value={value} key={value}>{value}</option>)}</select></label>
            <label className="field"><span>Visitor type</span><select value={visitorType} onChange={(event) => setVisitorType(event.target.value)} required disabled={!defaults}><option value="" disabled>Select visitor type</option>{visitorTypes.map((value) => <option value={value} key={value}>{value}</option>)}</select></label>
            <label className="field"><span>Coupon used</span><select value={couponUsed} onChange={(event) => setCouponUsed(event.target.value)} disabled={!defaults}><option value="false">No</option><option value="true">Yes</option></select></label>
          </div>
          <div className="defaults-note"><ShieldCheck size={15} /><span>Context fields are filled from backend dataset medians and most-common categories. No random values are sent.</span></div>
          <div className="simulator-submit-row">
            <button type="submit" className="button button-primary" disabled={busy || !models?.trained || !effectiveFeatures || !selectedModel}>
              {busy ? <><LoaderCircle className="spin" size={16} /> Predicting…</> : <><Sparkles size={16} /> Predict purchase <ArrowRight size={15} /></>}
            </button>
            <span className="model-chip">{selectedModel ? `${modelNames[selectedModel] ?? selectedModel} · selected model` : "Train a model to begin"}</span>
          </div>
          {!models?.trained && <p className="form-hint">Train AdaBoost, XGBoost, or CatBoost in Model Lab before making predictions.</p>}
        </form>

        <aside className="panel result-panel simulator-result-panel">
          <div className="panel-heading"><div><h2>Prediction result</h2><p>Probability from the selected trained model</p></div><span className="result-spark"><Sparkles size={16} /></span></div>
          {!prediction ? <div className="result-empty"><div className="result-orb"><Sparkles size={20} /></div><strong>{models?.trained ? "Ready for a scenario" : "Ready when the model is trained"}</strong><span>Enter the five inputs to see a model-backed prediction.</span></div> :
            <div className="result-content">
              <span className={`result-class ${prediction.predicted_cart_abandoned ? "caution" : "positive"}`}>{prediction.risk_category.toUpperCase()} ABANDONMENT RISK</span>
              <div className="probability-pair">
                <div><small>Cart abandonment risk</small><strong>{percent(prediction.abandonment_probability)}</strong></div>
                <div><small>Purchase probability</small><strong>{percent(1 - prediction.abandonment_probability)}</strong></div>
              </div>
              <div className="risk-meter"><div><span>Abandonment risk</span><strong>{percent(prediction.abandonment_probability)}</strong></div><i><b style={{ width: `${prediction.abandonment_probability * 100}%` }} /></i></div>
              <div className="prediction-verdict"><span>Prediction result</span><strong>{prediction.predicted_cart_abandoned ? "Abandonment predicted" : "Purchase predicted"}</strong></div>
              <div className="explanation-box"><strong>Recommended action</strong><p>{prediction.recommended_next_action}</p><strong>Model explanation</strong><p>{explanation?.message ?? "Generating model explanation…"}</p>{explanation?.available && <ul>{explanation.contributions.slice(0, 5).map((item) => <li key={item.feature}><span>{item.feature.replaceAll("_", " ")}</span><b className={item.contribution >= 0 ? "contrib-positive" : "contrib-negative"}>{item.contribution >= 0 ? "+" : ""}{item.contribution.toFixed(3)}</b></li>)}</ul>}</div>
              <small className="prediction-id">Prediction #{prediction.prediction_id} · {modelNames[prediction.model] ?? prediction.model} · {prediction.inference_latency_ms.toFixed(2)} ms</small>
              <small className="form-hint">{prediction.synthetic_data_warning}</small>
            </div>}
        </aside>
      </div>
    </div>
  );
}
