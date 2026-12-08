import { useEffect, useState, type FormEvent } from "react";
import { ArrowRight, Check, ChevronDown, ChevronRight, CircleDollarSign, FlaskConical, Gift, ShoppingCart } from "lucide-react";
import { CartesianGrid, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { Link } from "react-router-dom";
import PageHeading from "../components/PageHeading";
import { api, type ABTestResult, type ModelsResponse, type NudgeOptimization } from "../services/api";

const money = (value: number) => {
  const amount = Math.abs(value) < 0.005 ? 0 : value;
  return `₹${amount.toLocaleString("en-IN", { maximumFractionDigits: 0 })}`;
};

export default function Nudges() {
  const [models, setModels] = useState<ModelsResponse | null>(null);
  const [model, setModel] = useState("");
  const [offerType, setOfferType] = useState<"free_delivery" | "coupon" | "reminder">("free_delivery");
  const [nudgeCost, setNudgeCost] = useState(30);
  const [recoveryRate, setRecoveryRate] = useState(0.18);
  const [recoveredOrderMargin, setRecoveredOrderMargin] = useState(120);
  const [targetSegment, setTargetSegment] = useState<"high" | "medium_high">("high");
  const [scenario, setScenario] = useState<NudgeOptimization | null>(null);
  const [advancedOpen, setAdvancedOpen] = useState(false);

  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const [experimentBusy, setExperimentBusy] = useState(false);
  const [randomized, setRandomized] = useState(false);
  const [experiment, setExperiment] = useState({ control_sessions: 0, control_purchases: 0, treatment_sessions: 0, treatment_purchases: 0 });
  const [experimentResult, setExperimentResult] = useState<ABTestResult | null>(null);

  useEffect(() => {
    api.models()
      .then((res) => {
        setModels(res);
        const sel = res.selected_model ?? "";
        setModel(sel);
        if (sel && res.trained) {
          return api.optimizeNudges({
            model: sel,
            recovery_rate: recoveryRate,
            nudge_cost: nudgeCost,
            recovered_order_margin: recoveredOrderMargin,
            threshold: 0.65,
          }).then(setScenario);
        }
      })
      .catch((cause: Error) => setError(cause.message));
  }, []);

  function handleOfferChange(next: "free_delivery" | "coupon" | "reminder") {
    setOfferType(next);
    if (next === "free_delivery") setNudgeCost(40);
    else if (next === "coupon") setNudgeCost(80);
    else setNudgeCost(10);
  }

  async function runSimulation(event: FormEvent) {
    event.preventDefault();
    if (!model) return;
    setBusy(true);
    setError("");
    const cutoff = targetSegment === "high" ? 0.65 : 0.40;
    try {
      setScenario(
        await api.optimizeNudges({
          model,
          recovery_rate: recoveryRate,
          nudge_cost: nudgeCost,
          recovered_order_margin: recoveredOrderMargin,
          threshold: cutoff,
        }),
      );
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Could not calculate nudge simulation.");
    } finally {
      setBusy(false);
    }
  }

  async function evaluateExperiment(event: FormEvent) {
    event.preventDefault();
    setExperimentBusy(true);
    setError("");
    try {
      setExperimentResult(await api.evaluateExperiment({ ...experiment, randomized_assignment: randomized }));
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Could not evaluate experiment.");
    } finally {
      setExperimentBusy(false);
    }
  }

  const estRecoveredOrders = scenario ? Math.round(scenario.true_positives * recoveryRate) : 0;
  const estRevenue = estRecoveredOrders * recoveredOrderMargin;

  return (
    <div className="page-stack">
      <PageHeading
        title="Plan a nudge"
        description="Find the best offer to bring shoppers back."
      />

      {error && <div className="alert error">{error}</div>}

      {!models?.trained ? (
        <div className="empty-panel">
          <div className="empty-icon"><Gift size={22} /></div>
          <h2 style={{ margin: 0 }}>Train models first</h2>
          <p style={{ margin: 0, color: "#626872" }}>Visit Models before running nudge simulations.</p>
          <Link className="button button-primary" to="/models">Open Models</Link>
        </div>
      ) : (
        <>
          <div className="two-col-grid">
            <form className="panel form-stack" onSubmit={runSimulation}>
              <div className="panel-heading"><h2>Nudge configuration</h2></div>

              <label className="field">
                <span>Offer type</span>
                <select value={offerType} onChange={(e) => handleOfferChange(e.target.value as any)}>
                  <option value="free_delivery">Free delivery</option>
                  <option value="coupon">Discount coupon</option>
                  <option value="reminder">Checkout reminder</option>
                </select>
              </label>

              <label className="field">
                <span>Offer cost per cart (₹)</span>
                <input type="number" min={0} step={5} value={nudgeCost} onChange={(e) => setNudgeCost(Number(e.target.value))} />
              </label>

              <label className="field">
                <span>Assumed recovery rate ({Math.round(recoveryRate * 100)}%)</span>
                <input type="range" min={0.02} max={0.60} step={0.01} value={recoveryRate} onChange={(e) => setRecoveryRate(Number(e.target.value))} />
              </label>

              <label className="field">
                <span>Target segment</span>
                <select value={targetSegment} onChange={(e) => setTargetSegment(e.target.value as any)}>
                  <option value="high">High-risk carts (65%+ risk)</option>
                  <option value="medium_high">Medium &amp; high-risk carts (40%+ risk)</option>
                </select>
              </label>

              <button type="submit" className="button button-primary full-button" disabled={busy}>
                {busy ? "Running…" : <>Run Simulation <ArrowRight size={15} /></>}
              </button>
            </form>

            <section className="panel form-stack" style={{ justifyContent: "space-between" }}>
              <div>
                <div className="panel-heading">
                  <h2>Estimated impact</h2>
                  <span className="pill pill-neutral">Assumed scenario</span>
                </div>

                {scenario && (
                  <div className="impact-trio">
                    <div className="impact-tile">
                      <ShoppingCart size={18} color="#FF6B35" style={{ margin: "0 auto" }} />
                      <strong>~{Math.round(scenario.recovery_rate * 100)}%</strong>
                      <span>Assumed recovery</span>
                    </div>
                    <div className="impact-tile">
                      <CircleDollarSign size={18} color="#C97A16" style={{ margin: "0 auto" }} />
                      <strong>{money(estRevenue)}</strong>
                      <span>Est. recovery value</span>
                    </div>
                    <div className="impact-tile">
                      <CircleDollarSign size={18} color="#16985F" style={{ margin: "0 auto" }} />
                      <strong style={{ color: scenario.estimated_profit >= 0 ? "#16985F" : "#D6453A" }}>
                        {scenario.estimated_profit >= 0 ? "+" : ""}{money(scenario.estimated_profit)}
                      </strong>
                      <span>Expected profit</span>
                    </div>
                  </div>
                )}
              </div>

              {scenario && (
                <div className="callout callout-green">
                  <span className="check-badge"><Check size={12} /></span>
                  <div>
                    <strong style={{ display: "block" }}>Recommendation</strong>
                    <span>
                      {scenario.estimated_profit >= 0
                        ? `At a ${Math.round(scenario.recovery_rate * 100)}% assumed recovery rate, targeting ${scenario.true_positives + scenario.false_positives} validation sessions yields an estimated net scenario profit of ${money(scenario.estimated_profit)} (recommended best threshold: ${(scenario.recommended_threshold * 100).toFixed(0)}%). Synthetic estimate only.`
                        : `At this offer cost and recovery assumption, expected profit is negative. Try lowering the offer cost or raising the target threshold.`}
                    </span>
                  </div>
                </div>
              )}
            </section>
          </div>

          <div className="accordion">
            <button type="button" className="accordion-trigger" aria-expanded={advancedOpen} onClick={() => setAdvancedOpen((o) => !o)}>
              <span>Advanced Threshold Profit Curve &amp; A/B Test Calculator</span>
              {advancedOpen ? <ChevronDown size={16} /> : <ChevronRight size={16} />}
            </button>
            {advancedOpen && (
              <div className="accordion-body">
                <label className="field" style={{ maxWidth: 260 }}>
                  <span>Average margin per recovered order (₹)</span>
                  <input type="number" min={1} step={10} value={recoveredOrderMargin} onChange={(e) => setRecoveredOrderMargin(Number(e.target.value))} />
                </label>

                {scenario && (
                  <div className="chart-area">
                    <ResponsiveContainer width="100%" height="100%">
                      <LineChart data={scenario.rows}>
                        <CartesianGrid vertical={false} stroke="#E8E1D7" />
                        <XAxis dataKey="threshold" tickFormatter={(v: number) => `${Math.round(v * 100)}%`} tick={{ fill: "#8E95A0", fontSize: 11 }} />
                        <YAxis tickFormatter={(v: number) => `₹${Math.round(v / 1000)}k`} tick={{ fill: "#8E95A0", fontSize: 11 }} />
                        <Tooltip labelFormatter={(v) => `Risk threshold: ${Math.round(Number(v) * 100)}%`} formatter={(v: number) => [money(v), "Scenario profit"]} />
                        <Line type="monotone" dataKey="estimated_profit" stroke="#16985F" strokeWidth={2.5} dot={false} />
                      </LineChart>
                    </ResponsiveContainer>
                  </div>
                )}

                <form className="form-stack" onSubmit={evaluateExperiment}>
                  <strong style={{ display: "flex", alignItems: "center", gap: 6 }}>
                    <FlaskConical size={16} color="#FF6B35" /> Measure Real A/B Experiment
                  </strong>
                  <div className="two-col-grid">
                    <label className="field"><span>Control Sessions</span><input type="number" min={1} required value={experiment.control_sessions || ""} onChange={(e) => setExperiment({ ...experiment, control_sessions: Number(e.target.value) })} /></label>
                    <label className="field"><span>Control Purchases</span><input type="number" min={0} required value={experiment.control_purchases || ""} onChange={(e) => setExperiment({ ...experiment, control_purchases: Number(e.target.value) })} /></label>
                    <label className="field"><span>Treatment Sessions</span><input type="number" min={1} required value={experiment.treatment_sessions || ""} onChange={(e) => setExperiment({ ...experiment, treatment_sessions: Number(e.target.value) })} /></label>
                    <label className="field"><span>Treatment Purchases</span><input type="number" min={0} required value={experiment.treatment_purchases || ""} onChange={(e) => setExperiment({ ...experiment, treatment_purchases: Number(e.target.value) })} /></label>
                  </div>
                  <label style={{ display: "flex", alignItems: "center", gap: 8, fontSize: 13 }}>
                    <input type="checkbox" checked={randomized} onChange={(e) => setRandomized(e.target.checked)} required />
                    <span>Randomized control and treatment cohorts</span>
                  </label>
                  <button className="button button-outline btn-sm" style={{ width: "fit-content" }} disabled={experimentBusy || !randomized}>
                    {experimentBusy ? "Evaluating…" : "Evaluate Uplift"}
                  </button>
                </form>

                {experimentResult && (
                  <div className="notice">
                    <span>Uplift: <strong>{(experimentResult.absolute_uplift * 100).toFixed(2)} pp</strong> · p-value {experimentResult.two_sided_p_value_approx.toFixed(4)} — {experimentResult.interpretation}</span>
                  </div>
                )}
              </div>
            )}
          </div>
        </>
      )}
    </div>
  );
}
