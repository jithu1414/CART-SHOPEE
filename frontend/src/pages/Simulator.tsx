import { useEffect, useMemo, useState, type FormEvent } from "react";
import { ArrowDown, ArrowRight, ArrowUp, Gift, LoaderCircle, Play, Sparkles } from "lucide-react";
import { Link } from "react-router-dom";
import PageHeading from "../components/PageHeading";
import { useWorkspace } from "../context/WorkspaceContext";
import { api, type EdaCharts, type ModelsResponse, type Prediction, type SessionInput } from "../services/api";
import { universalApi } from "../services/universalApi";

const percent = (value: number) => `${Math.round(value * 100)}%`;

function SemiCircularGauge({
  probability,
  riskCategory,
}: {
  probability: number | null;
  riskCategory?: "low" | "medium" | "high";
}) {
  const clamped = probability == null ? 0 : Math.max(0, Math.min(1, probability));
  const radius = 84;
  const circumference = Math.PI * radius;
  const dashOffset = circumference * (1 - clamped);
  const strokeColor =
    probability == null
      ? "#E8E1D7"
      : riskCategory === "high"
        ? "#FF6B35"
        : riskCategory === "medium"
          ? "#E59F22"
          : "#16985F";

  return (
    <div className="arc-gauge-wrap">
      <svg className="arc-svg" viewBox="0 0 220 120" aria-hidden="true">
        <path
          d="M 26 106 A 84 84 0 0 1 194 106"
          fill="none"
          stroke="#EFE8DF"
          strokeWidth="16"
          strokeLinecap="round"
        />
        <path
          d="M 26 106 A 84 84 0 0 1 194 106"
          fill="none"
          stroke={strokeColor}
          strokeWidth="16"
          strokeLinecap="round"
          strokeDasharray={circumference}
          strokeDashoffset={dashOffset}
          style={{ transition: "stroke-dashoffset 0.4s ease, stroke 0.3s ease" }}
        />
        <text x="110" y="92" textAnchor="middle" className="arc-pct">
          {probability == null ? "—" : percent(probability)}
        </text>
      </svg>
      <span style={{ fontSize: 12, color: "#626872" }}>Chance this shopper leaves without buying</span>
      {probability != null && riskCategory && (
        <span
          className={`pill ${riskCategory === "high" ? "pill-red" : riskCategory === "medium" ? "pill-amber" : "pill-green"}`}
          style={{ marginTop: 8, textTransform: "capitalize" }}
        >
          {riskCategory} risk
        </span>
      )}
    </div>
  );
}

function UniversalCheckRecord() {
  const { activeDatasetId, activeDetail, activeDashboard, startOneClickAutoML, activeJob } = useWorkspace();
  const [modelName, setModelName] = useState("");
  const [inputs, setInputs] = useState<Record<string, any>>({});
  const [result, setResult] = useState<Record<string, any> | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    const schema = activeDashboard?.feature_schema ?? [];
    const next: Record<string, any> = {};
    for (const field of schema) next[field.name] = field.default ?? "";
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
      setResult(await universalApi.predict(activeDatasetId, payload, modelName || undefined));
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Prediction failed.");
    } finally {
      setBusy(false);
    }
  }

  if (!activeDashboard || !activeDetail) return <div className="page-loading">Loading…</div>;
  const jobRunning = activeJob?.status === "queued" || activeJob?.status === "running";

  return (
    <div className="page-stack">
      <PageHeading
        title="Check a record"
        description={`Custom columns from ${activeDetail.dataset.name}. Your active ${activeDashboard.task_type.replaceAll("_", " ")} model calculates the prediction below.`}
      />
      {error && <div className="alert error">{error}</div>}

      {!activeDashboard.trained ? (
        <div className="empty-panel">
          <div className="empty-icon"><Play size={20} /></div>
          <h2 style={{ margin: 0 }}>Train models first</h2>
          <p style={{ margin: 0, color: "#626872" }}>Train your uploaded dataset to enable live predictions.</p>
          <button type="button" className="button button-primary" disabled={jobRunning} onClick={() => void startOneClickAutoML()}>
            {jobRunning ? "Training…" : "Start training"}
          </button>
        </div>
      ) : (
        <div className="check-cart-layout">
          <form className="panel form-stack" onSubmit={submit}>
            <div className="field">
              <span>Model</span>
              <select value={modelName} onChange={(e) => setModelName(e.target.value)}>
                {activeDashboard.models.map((m) => (
                  <option key={m.name} value={m.name}>{m.label || m.name}</option>
                ))}
              </select>
            </div>

            {activeDashboard.feature_schema.map((field) => (
              <label key={field.name} className="field">
                <span style={{ textTransform: "capitalize" }}>{field.name.replaceAll("_", " ")}</span>
                {field.options && field.options.length > 0 ? (
                  <select value={String(inputs[field.name] ?? field.default ?? "")} onChange={(e) => setInputs((p) => ({ ...p, [field.name]: e.target.value }))}>
                    {field.options.map((opt) => <option key={opt} value={opt}>{opt}</option>)}
                  </select>
                ) : (
                  <input
                    type={field.kind === "numeric" ? "number" : "text"}
                    step="any"
                    value={inputs[field.name] ?? ""}
                    onChange={(e) => setInputs((p) => ({ ...p, [field.name]: e.target.value }))}
                    required
                  />
                )}
              </label>
            ))}

            <button type="submit" className="button button-primary full-button" disabled={busy}>
              {busy ? <><LoaderCircle className="spin" size={16} /> Checking…</> : <>Check prediction <ArrowRight size={15} /></>}
            </button>
          </form>

          <aside className="panel form-stack">
            <div className="panel-heading"><h2>Result</h2></div>
            {!result ? (
              <div style={{ padding: "36px 12px", textAlign: "center", color: "#8E95A0" }}>
                <Sparkles size={22} color="#FF6B35" style={{ marginBottom: 8 }} />
                <div>Submit details on the left to see the prediction.</div>
              </div>
            ) : (
              <>
                <div style={{ textAlign: "center", padding: "12px 0" }}>
                  <span className="pill">{result.task_type.replaceAll("_", " ")}</span>
                  <div style={{ fontSize: 26, fontWeight: 700, marginTop: 10 }}>{result.summary}</div>
                </div>
                {result.local_explanation?.available && result.local_explanation.contributions?.length > 0 && (
                  <div className="check-list">
                    <strong style={{ fontSize: 13 }}>Why this result?</strong>
                    {result.local_explanation.contributions.slice(0, 4).map((c: { feature: string; contribution: number }) => (
                      <div className="check-item" key={c.feature} style={{ justifyContent: "space-between" }}>
                        <span>{c.feature.replaceAll("_", " ")}</span>
                        <span style={{ color: c.contribution >= 0 ? "#D6453A" : "#16985F", fontSize: 12, fontWeight: 600 }}>
                          {c.contribution >= 0 ? "+" : ""}{c.contribution.toFixed(3)}
                        </span>
                      </div>
                    ))}
                  </div>
                )}
              </>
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

  const [cartValue, setCartValue] = useState(2499);
  const [items, setItems] = useState(3);
  const [category, setCategory] = useState("");
  const [visitorType, setVisitorType] = useState("");
  const [couponUsed, setCouponUsed] = useState(false);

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
        setCartValue(Number(source.features.cart_value_inr) || 2499);
        setItems(Number(source.features.items_in_cart) || 3);
        setCategory(source.features.product_category);
        setVisitorType(source.features.visitor_type);
        setCouponUsed(String(source.features.coupon_used).toLowerCase() === "true");
      })
      .catch((cause: Error) => { if (active) setError(cause.message); });
    return () => { active = false; };
  }, [isDefaultWorkspace]);

  const categories = useMemo(() => {
    const values = (charts?.abandonment_by_product_category ?? []).map((row) => row.name);
    if (category && !values.includes(category)) values.unshift(category);
    return values;
  }, [charts, category]);

  const visitorOptions = useMemo(() => {
    const values = (charts?.abandonment_by_visitor_type ?? []).map((row) => row.name);
    if (visitorType && !values.includes(visitorType)) values.unshift(visitorType);
    return values.length ? values : ["new_visitor", "returning_visitor"];
  }, [charts, visitorType]);

  if (!isDefaultWorkspace) return <UniversalCheckRecord />;

  const selectedModel = models?.selected_model ?? "";

  async function submit(event: FormEvent) {
    event.preventDefault();
    if (!defaults || !selectedModel) return;
    setBusy(true);
    setError("");
    const effectiveFeatures: SessionInput = {
      ...defaults,
      cart_value_inr: Math.max(0, Number(cartValue) || 0),
      items_in_cart: Math.max(0, Math.round(Number(items) || 0)),
      product_category: category,
      visitor_type: visitorType,
      coupon_used: couponUsed,
    };

    try {
      const result = await api.predict(effectiveFeatures, selectedModel);
      setPrediction(result);
      try {
        setExplanation(await api.explain(effectiveFeatures, selectedModel));
      } catch (cause) {
        setExplanation({
          available: false,
          method: null,
          message: cause instanceof Error ? cause.message : "Explanation unavailable.",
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
        title="Check a cart"
        description="Fill in 5 details, we'll estimate the chance this shopper leaves without buying."
      />

      {error && <div className="alert error">{error}</div>}

      <div className="check-cart-layout">
        <form className="panel form-stack" onSubmit={submit}>
          <div className="field">
            <span>Cart value</span>
            <input
              type="number"
              min={0}
              max={100000}
              step={50}
              value={cartValue}
              onChange={(e) => setCartValue(Number(e.target.value))}
              disabled={!defaults}
              required
              style={{ fontSize: 18, fontWeight: 700 }}
            />
            <input
              type="range"
              min={0}
              max={10000}
              step={50}
              value={Math.min(10000, Math.max(0, cartValue))}
              onChange={(e) => setCartValue(Number(e.target.value))}
              disabled={!defaults}
              aria-label="Cart value slider"
            />
            <div className="range-labels">
              <span>₹0</span>
              <span>₹5,000</span>
              <span>₹10,000+</span>
            </div>
          </div>

          <div className="field">
            <span>Number of items</span>
            <div className="stepper-control">
              <button type="button" className="stepper-btn" aria-label="Decrease items" disabled={!defaults || items <= 1} onClick={() => setItems((n) => Math.max(1, n - 1))}>−</button>
              <span className="stepper-value">{items}</span>
              <button type="button" className="stepper-btn" aria-label="Increase items" disabled={!defaults} onClick={() => setItems((n) => n + 1)}>+</button>
            </div>
          </div>

          <div className="field">
            <span>Product category</span>
            <div className="pill-selector" role="group" aria-label="Product category">
              {categories.map((cat) => (
                <button
                  type="button"
                  key={cat}
                  disabled={!defaults}
                  className={`choice-pill${category === cat ? " active" : ""}`}
                  onClick={() => setCategory(cat)}
                >
                  {cat}
                </button>
              ))}
            </div>
          </div>

          <div className="two-col-grid">
            <div className="field">
              <span>Visitor type</span>
              <div className="segmented-toggle" role="group" aria-label="Visitor type">
                {visitorOptions.slice(0, 2).map((opt) => (
                  <button
                    type="button"
                    key={opt}
                    disabled={!defaults}
                    className={visitorType === opt ? "active" : ""}
                    onClick={() => setVisitorType(opt)}
                  >
                    {opt.replace("_visitor", "").replaceAll("_", " ").replace(/\b\w/g, (c) => c.toUpperCase())}
                  </button>
                ))}
              </div>
            </div>

            <div className="field">
              <span>Used a coupon?</span>
              <div className="switch-inline" style={{ paddingTop: 4 }}>
                <button
                  type="button"
                  role="switch"
                  aria-checked={couponUsed}
                  aria-label="Used a coupon"
                  disabled={!defaults}
                  className={`switch-btn${couponUsed ? " on" : ""}`}
                  onClick={() => setCouponUsed((v) => !v)}
                />
                <span style={{ fontSize: 13, color: "#626872" }}>{couponUsed ? "Yes" : "No"}</span>
              </div>
            </div>
          </div>

          <button type="submit" className="button button-primary full-button" disabled={busy || !models?.trained || !defaults}>
            {busy ? <><LoaderCircle className="spin" size={16} /> Checking…</> : <>Check this cart <ArrowRight size={15} /></>}
          </button>
        </form>

        <aside className="panel form-stack">
          <div className="panel-heading" style={{ marginBottom: 4 }}>
            <h2>Result</h2>
          </div>

          <SemiCircularGauge
            probability={prediction?.abandonment_probability ?? null}
            riskCategory={prediction?.risk_category}
          />

          {!prediction ? (
            <p style={{ textAlign: "center", fontSize: 13, color: "#8E95A0", margin: "4px 0" }}>
              {models?.trained
                ? "Click Check this cart to calculate a live estimate from your active model."
                : "Train your models in the Models page first."}
            </p>
          ) : (
            <>
              <div>
                <strong style={{ display: "block", fontSize: 13, marginBottom: 8 }}>Why this result?</strong>
                {explanation?.available && explanation.contributions.length > 0 ? (
                  <div className="check-list">
                    {explanation.contributions.slice(0, 3).map((item) => {
                      const increases = item.contribution >= 0;
                      return (
                        <div className="check-item" key={item.feature} style={{ justifyContent: "space-between" }}>
                          <span style={{ display: "inline-flex", alignItems: "center", gap: 8, textTransform: "capitalize" }}>
                            <span className={`check-badge${increases ? " is-risk" : ""}`}>
                              {increases ? <ArrowUp size={11} /> : <ArrowDown size={11} />}
                            </span>
                            {item.feature.replaceAll("_", " ")}
                          </span>
                          <span style={{ fontSize: 12, color: "#8E95A0" }}>
                            {increases ? "increases risk" : "reduces risk"}
                          </span>
                        </div>
                      );
                    })}
                  </div>
                ) : (
                  <p style={{ margin: 0, fontSize: 12, color: "#8E95A0" }}>{explanation?.message}</p>
                )}
              </div>

              <div className="callout callout-peach">
                <Gift size={17} color="#FF6B35" style={{ flexShrink: 0, marginTop: 2 }} />
                <div>
                  <strong style={{ display: "block", fontSize: 12, color: "#1F2328" }}>Suggested next step</strong>
                  <span>{prediction.recommended_next_action}</span>
                  <div style={{ marginTop: 6 }}>
                    <Link to="/plan-nudge" style={{ color: "#FF6B35", fontWeight: 600, fontSize: 12 }}>
                      Plan a nudge →
                    </Link>
                  </div>
                </div>
              </div>
            </>
          )}
        </aside>
      </div>
    </div>
  );
}
