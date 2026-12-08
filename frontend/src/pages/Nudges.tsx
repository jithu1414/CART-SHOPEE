import { useEffect, useMemo, useState, type FormEvent } from "react";
import { CircleHelp, CircleDollarSign, FlaskConical } from "lucide-react";
import { CartesianGrid, Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { Link } from "react-router-dom";
import MetricCard from "../components/MetricCard";
import PageHeading from "../components/PageHeading";
import { api, type ABTestResult, type ModelsResponse, type NudgeOptimization } from "../services/api";

const money = (value: number) => {
  const amount = Math.abs(value) < 0.005 ? 0 : value;
  return `₹${amount.toLocaleString("en-IN", { maximumFractionDigits: 0 })}`;
};

export default function Nudges() {
  const [models, setModels] = useState<ModelsResponse | null>(null);
  const [model, setModel] = useState("");
  const [recoveryRate, setRecoveryRate] = useState(0.1);
  const [nudgeCost, setNudgeCost] = useState(30);
  const [recoveredOrderMargin, setRecoveredOrderMargin] = useState(80);
  const [threshold, setThreshold] = useState<number | undefined>(undefined);
  const [scenario, setScenario] = useState<NudgeOptimization | null>(null);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const [experimentBusy, setExperimentBusy] = useState(false);
  const [randomized, setRandomized] = useState(false);
  const [experiment, setExperiment] = useState({ control_sessions: 0, control_purchases: 0, treatment_sessions: 0, treatment_purchases: 0 });
  const [experimentResult, setExperimentResult] = useState<ABTestResult | null>(null);

  useEffect(() => {
    api.models().then((result) => { setModels(result); setModel(result.selected_model ?? ""); })
      .catch((cause: Error) => setError(cause.message));
  }, []);

  useEffect(() => {
    if (!model || !models?.trained) return;
    setBusy(true);
    api.optimizeNudges({ model, recovery_rate: recoveryRate, threshold, nudge_cost: nudgeCost, recovered_order_margin: recoveredOrderMargin })
      .then((result) => { setScenario(result); setThreshold(result.recommended_threshold); setError(""); })
      .catch((cause: Error) => setError(cause.message))
      .finally(() => setBusy(false));
  }, [model, recoveryRate, nudgeCost, recoveredOrderMargin, models?.trained]);

  const best = useMemo(() => {
    const rows = scenario?.rows ?? [];
    return rows.reduce<NudgeOptimization["rows"][number] | null>((current, row) =>
      current === null || row.estimated_profit > current.estimated_profit ? row : current, null);
  }, [scenario]);

  async function calculate() {
    setBusy(true);
    setError("");
    try { setScenario(await api.optimizeNudges({ model, recovery_rate: recoveryRate, threshold, nudge_cost: nudgeCost, recovered_order_margin: recoveredOrderMargin })); }
    catch (cause) { setError(cause instanceof Error ? cause.message : "Could not calculate scenario."); }
    finally { setBusy(false); }
  }

  async function evaluateExperiment(event: FormEvent) {
    event.preventDefault();
    setExperimentBusy(true);
    setError("");
    try { setExperimentResult(await api.evaluateExperiment({ ...experiment, randomized_assignment: randomized })); }
    catch (cause) { setError(cause instanceof Error ? cause.message : "Could not evaluate the experiment."); }
    finally { setExperimentBusy(false); }
  }

  return (
    <div className="page-stack">
      <PageHeading eyebrow="OPTIMIZATION  /  SCENARIO PLANNER" title="Plan a recovery scenario." description="Compare model thresholds against an explicit recovery-rate and cost assumption." action={<span className="scenario-tag"><CircleDollarSign size={15} /> Scenario estimate</span>} />
      <div className="notice notice-amber"><span className="notice-icon"><CircleHelp size={17} /></span><span>Abandonment risk is not nudge eligibility, response, or recovered purchase. Recovery rate is an assumption. All model data is synthetic; verify effectiveness with randomized treatment/control groups.</span></div>
      {error && <div className="alert error">{error}</div>}
      {!models?.trained ? <div className="empty-panel"><h2>{models?.dataset_available ? "Train models before optimizing" : "Synthetic dataset required"}</h2><p>No sample profits or threshold curves are shown unless calculated from actual model validation predictions.</p><Link className="button button-primary" to="/models">{models?.dataset_available ? "Go to Model Lab" : "Dataset setup status"}</Link></div> :
        <>
        {scenario && <section className="metric-grid nudge-metrics">
          <MetricCard label="Suggested threshold" value={scenario.recommended_threshold.toFixed(2)} note="Highest scenario profit on validation data" icon={CircleDollarSign} tone="violet" />
          <MetricCard label="Predicted sessions targeted" value={((best?.true_positives ?? 0) + (best?.false_positives ?? 0)).toLocaleString("en-IN")} note={`${(best?.true_positives ?? 0).toLocaleString("en-IN")} abandoned · ${(best?.false_positives ?? 0).toLocaleString("en-IN")} purchase labels`} icon={CircleDollarSign} tone="blue" />
          <MetricCard label="Estimated scenario profit" value={money(best?.estimated_profit ?? 0)} note="At recommended validation threshold only" icon={CircleDollarSign} tone="mint" />
          <MetricCard label="Measured recovered orders" value={scenario.actual_recovered_purchases == null ? "Not measured" : scenario.actual_recovered_purchases.toLocaleString("en-IN")} note="Requires a randomized experiment" icon={FlaskConical} tone="amber" />
        </section>}
        <div className="nudge-grid">
          <section className="panel controls-panel">
            <div className="panel-heading"><div><h2>Scenario inputs</h2><p>Change recovery assumptions and thresholds.</p></div></div>
            <label className="field"><span>Model</span><select value={model} onChange={(event) => { setModel(event.target.value); setThreshold(undefined); }}>{models.models.map((item) => <option value={item.name} key={item.name}>{item.name}</option>)}</select></label>
            <label className="range-field"><span>Assumed recovery rate <strong>{(recoveryRate * 100).toFixed(0)}%</strong></span><input type="range" min="0" max="0.8" step="0.01" value={recoveryRate} onChange={(event) => { setRecoveryRate(Number(event.target.value)); setThreshold(undefined); }} /><small>Unmeasured scenario input; do not infer it from abandonment probability.</small></label>
            <label className="range-field"><span>Operating threshold <strong>{(threshold ?? scenario?.recommended_threshold ?? 0).toFixed(2)}</strong></span><input type="range" min="0.01" max="1" step="0.01" value={threshold ?? scenario?.recommended_threshold ?? 0.5} onChange={(event) => setThreshold(Number(event.target.value))} /><small>Compare candidates using validation predictions. A chosen operating threshold is not a treatment decision.</small></label>
            <div className="assumption-inputs">
              <label className="field"><span>Nudge cost per targeted session (₹)</span><input type="number" min="0" step="1" value={nudgeCost} onChange={(event) => { setNudgeCost(Number(event.target.value)); setThreshold(undefined); }} /></label>
              <label className="field"><span>Margin per recovered order (₹)</span><input type="number" min="0" step="1" value={recoveredOrderMargin} onChange={(event) => { setRecoveredOrderMargin(Number(event.target.value)); setThreshold(undefined); }} /></label>
            </div>
            <button className="button button-primary full-button" disabled={busy || !model} onClick={calculate}>{busy ? "Calculating…" : "Evaluate selected threshold"}</button>
            {scenario && <div className="scenario-result"><span>Estimated scenario profit</span><strong>{money(scenario.estimated_profit)}</strong><small>{scenario.true_positives} abandoned labels targeted · {scenario.false_positives} completed-purchase labels targeted</small></div>}
          </section>
          <section className="panel profit-panel">
            <div className="panel-heading"><div><h2>Validation profit by threshold</h2><p>Uses held-out validation labels and supplied recovery assumption</p></div></div>
            <div className="chart-area profit-chart"><ResponsiveContainer width="100%" height="100%"><LineChart data={scenario?.rows ?? []} margin={{ top: 15, right: 15, left: 5, bottom: 0 }}><CartesianGrid vertical={false} stroke="#D8D1C7" /><XAxis dataKey="threshold" tickFormatter={(value: number) => value.toFixed(1)} axisLine={false} tickLine={false} tick={{ fill: "#777B84", fontSize: 11 }} /><YAxis tickFormatter={(value: number) => `₹${value / 1000}k`} axisLine={false} tickLine={false} tick={{ fill: "#777B84", fontSize: 11 }} /><Tooltip labelFormatter={(value) => `Risk threshold: ${Number(value).toFixed(2)}`} formatter={(value: number) => [money(value), "Scenario profit"]} /><ReferenceLine x={best?.threshold} stroke="#E6A23C" strokeDasharray="4 4" /><Line type="monotone" dataKey="estimated_profit" stroke="#22B573" strokeWidth={2.5} dot={false} activeDot={{ r: 5 }} /></LineChart></ResponsiveContainer></div>
            <div className="best-threshold"><div><span className="best-marker" /><span>Recommended by scenario profit</span></div><strong>{scenario ? `${scenario.recommended_threshold.toFixed(2)} · ${money(best?.estimated_profit ?? 0)}` : "—"}</strong></div>
            <div className="formula-box">{scenario?.formula ?? `Profit = TP × (₹${recoveredOrderMargin} × recovery rate − ₹${nudgeCost}) − FP × ₹${nudgeCost}`}<br />Validation scenario only. Actual recovered purchases and realized profit: not measured.</div>
          </section>
        </div>
        </>
      }
      <section className="panel experiment-panel">
        <div className="panel-heading"><div><h2><FlaskConical size={16} className="inline-icon" /> Measure nudge uplift</h2><p>Enter aggregated outcomes from randomized treatment and control groups.</p></div><span className="scenario-tag">Experiment data only</span></div>
        <form className="experiment-form" onSubmit={evaluateExperiment}>
          <div className="experiment-columns">
            <div className="experiment-group"><strong>Control · no nudge</strong><label className="field"><span>Sessions</span><input type="number" min="1" required value={experiment.control_sessions || ""} onChange={(event) => setExperiment({ ...experiment, control_sessions: Number(event.target.value) })} /></label><label className="field"><span>Completed purchases</span><input type="number" min="0" max={experiment.control_sessions || undefined} required value={experiment.control_purchases || ""} onChange={(event) => setExperiment({ ...experiment, control_purchases: Number(event.target.value) })} /></label></div>
            <div className="experiment-group"><strong>Treatment · nudge</strong><label className="field"><span>Sessions</span><input type="number" min="1" required value={experiment.treatment_sessions || ""} onChange={(event) => setExperiment({ ...experiment, treatment_sessions: Number(event.target.value) })} /></label><label className="field"><span>Completed purchases</span><input type="number" min="0" max={experiment.treatment_sessions || undefined} required value={experiment.treatment_purchases || ""} onChange={(event) => setExperiment({ ...experiment, treatment_purchases: Number(event.target.value) })} /></label></div>
          </div>
          <label className="randomized-check"><input type="checkbox" checked={randomized} onChange={(event) => setRandomized(event.target.checked)} required /><span>These groups were genuinely randomized and have comparable outcome windows.</span></label>
          <button className="button button-outline" disabled={experimentBusy || !randomized}>{experimentBusy ? "Evaluating…" : "Evaluate measured uplift"}</button>
        </form>
        {experimentResult && <div className="experiment-result"><div><span>Absolute purchase uplift</span><strong>{(experimentResult.absolute_uplift * 100).toFixed(2)} pp</strong></div><div><span>Two-sided p-value (approx.)</span><strong>{experimentResult.two_sided_p_value_approx.toFixed(4)}</strong></div><div><span>Incremental profit estimate</span><strong>{money(experimentResult.estimated_incremental_profit)}</strong></div><p>{experimentResult.interpretation}</p></div>}
      </section>
    </div>
  );
}
