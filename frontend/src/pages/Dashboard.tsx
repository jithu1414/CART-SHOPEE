import { useEffect, useMemo, useState } from "react";
import {
  Activity, ArrowRight, BadgeCheck, Boxes, CircleDollarSign, Database,
  ShoppingCart, Sparkles, TrendingDown, Users,
} from "lucide-react";
import type { LucideIcon } from "lucide-react";
import { motion } from "framer-motion";
import { Link } from "react-router-dom";
import {
  Area, AreaChart, Bar, BarChart, CartesianGrid, Cell, Pie, PieChart,
  ResponsiveContainer, Tooltip, XAxis, YAxis,
} from "recharts";
import ChartPanel from "../components/ChartPanel";
import MetricCard from "../components/MetricCard";
import PageHeading from "../components/PageHeading";
import { api, type DatasetOverview, type EdaCharts, type ModelsResponse } from "../services/api";

const palette = ["#FF5A1F", "#9A9DA5", "#22B573", "#E6A23C", "#373B43", "#D8D1C7"];
const formatNumber = (value: number) => new Intl.NumberFormat("en-IN").format(value);
const percent = (value: number) => `${(value * 100).toFixed(1)}%`;
const money = (value: number | null | undefined) => value == null
  ? "Not available"
  : `₹${value.toLocaleString("en-IN", { maximumFractionDigits: 0 })}`;

function StatusCard({ label, value, note, icon: Icon, status }: {
  label: string;
  value: string;
  note: string;
  icon: LucideIcon;
  status: "ready" | "pending" | "unavailable";
}) {
  return (
    <article className="status-card">
      <span className={`status-icon ${status}`}><Icon size={17} /></span>
      <div className="status-copy">
        <span>{label}</span>
        <strong>{value}</strong>
        <small>{note}</small>
      </div>
      <i className={`status-indicator ${status}`} />
    </article>
  );
}

function EmptyChart({ message = "Waiting for dataset values" }: { message?: string }) {
  return <div className="chart-empty">{message}</div>;
}

export default function Dashboard() {
  const [summary, setSummary] = useState<DatasetOverview | null>(null);
  const [charts, setCharts] = useState<EdaCharts | null>(null);
  const [health, setHealth] = useState<Awaited<ReturnType<typeof api.health>> | null>(null);
  const [models, setModels] = useState<ModelsResponse | null>(null);
  const [recent, setRecent] = useState<Awaited<ReturnType<typeof api.recentPredictions>> | null>(null);
  const [errors, setErrors] = useState<string[]>([]);

  useEffect(() => {
    let active = true;
    const requests = [
      api.dashboard().then((value) => { if (active) setSummary(value); }),
      api.charts().then((value) => { if (active) setCharts(value); }),
      api.health().then((value) => { if (active) setHealth(value); }),
      api.models().then((value) => { if (active) setModels(value); }),
      api.recentPredictions().then((value) => { if (active) setRecent(value); }),
    ];
    Promise.allSettled(requests).then((results) => {
      if (active) setErrors(results.flatMap((result) => result.status === "rejected" ? [String(result.reason)] : []));
    });
    return () => { active = false; };
  }, []);

  const insights = useMemo(() => {
    const categories = charts?.abandonment_by_product_category ?? [];
    const traffic = charts?.abandonment_by_traffic_source ?? [];
    return {
      highestRisk: [...categories].sort((a, b) => b.abandonment_rate - a.abandonment_rate)[0],
      bestConversion: [...categories].sort((a, b) => a.abandonment_rate - b.abandonment_rate)[0],
      busiestSource: [...traffic].sort((a, b) => b.sessions - a.sessions)[0],
    };
  }, [charts]);

  const artifactReady = Boolean(models?.trained && models.models.length === 3);
  const dateLabel = new Date().toLocaleDateString("en-IN", {
    weekday: "long", month: "long", day: "numeric", year: "numeric",
  });

  return (
    <motion.div
      className="page-stack"
      initial={{ opacity: 0, y: 10 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.3 }}
    >
      <PageHeading
        eyebrow={`OVERVIEW  /  ${dateLabel}`}
        title="Commerce, made clearer."
        description="A live view of CartSense session data, model readiness, and customer behavior."
        action={<a className="button button-outline" href={api.reportUrl} target="_blank" rel="noreferrer">Download EDA report <ArrowRight size={15} /></a>}
      />

      <section className="hero-panel">
        <div className="hero-content">
          <span className="hero-kicker"><Sparkles size={14} /> CARTSENSE AI · GROWTH WORKSPACE</span>
          <h2>Turn cart signals<br />into smarter decisions.</h2>
          <p>Explore abandonment patterns, compare trained models, and test nudge scenarios using the supplied synthetic dataset.</p>
          <div className="hero-actions">
            <Link className="button button-light" to="/models">Explore Model Lab <ArrowRight size={15} /></Link>
            <span className="hero-data-note"><span /> {summary ? `${formatNumber(summary.total_sessions)} sessions loaded` : "Connecting to dataset"}</span>
          </div>
        </div>
        <div className="hero-image-credit">Synthetic commerce intelligence</div>
      </section>

      {errors.length > 0 && (
        <div className="alert error">
          Some dashboard data could not be loaded: {errors.join(" · ")}
        </div>
      )}
      <div className="notice notice-amber">
        <span className="notice-icon"><Sparkles size={17} /></span>
        <span><strong>Synthetic evaluation.</strong> Sessions, labels, model metrics, and scenario estimates are simulated. They are not evidence of real customer outcomes or measured nudge uplift.</span>
        <span className="notice-tag">SYNTHETIC DATA</span>
      </div>

      <section className="metric-grid" aria-label="Dataset key performance indicators">
        <MetricCard label="Total sessions" value={summary ? formatNumber(summary.total_sessions) : "—"} note={summary ? `${summary.column_count} source fields` : "Loading dataset"} icon={Users} tone="violet" />
        <MetricCard label="Cart abandonment" value={summary ? percent(summary.abandonment_rate) : "—"} note={summary ? `${formatNumber(summary.abandoned_sessions)} labeled sessions` : "Loading labels"} icon={TrendingDown} tone="rose" />
        <MetricCard label="Purchase conversion" value={summary ? percent(summary.purchase_completion_rate) : "—"} note="Completed purchases / sessions" icon={ShoppingCart} tone="blue" />
        <MetricCard label="Total purchases" value={summary ? formatNumber(summary.completed_purchases) : "—"} note="Dataset label: cart_abandoned = 0" icon={BadgeCheck} tone="mint" />
        <MetricCard label="Average cart value" value={summary ? money(summary.average_cart_value_inr) : "—"} note="Observed mean cart_value_inr" icon={CircleDollarSign} tone="amber" />
      </section>

      <section className="dashboard-grid dashboard-grid-main">
        <ChartPanel title="Session outcomes" description="Purchase and abandonment labels in the loaded dataset">
          <div className="donut-layout">
            <div className="donut-wrap">
              {charts ? <ResponsiveContainer width="100%" height="100%">
                <PieChart>
                  <Pie data={charts.target_distribution} dataKey="value" nameKey="name" innerRadius={66} outerRadius={90} paddingAngle={4} stroke="none">
                    {charts.target_distribution.map((item, index) => <Cell key={item.name} fill={palette[index]} />)}
                  </Pie>
                  <Tooltip formatter={(value: number) => formatNumber(value)} />
                </PieChart>
              </ResponsiveContainer> : <EmptyChart />}
              <div className="donut-label"><strong>{summary ? percent(summary.abandonment_rate) : "—"}</strong><span>abandoned</span></div>
            </div>
            <div className="legend-list">
              {(charts?.target_distribution ?? []).map((item, index) => (
                <div className="legend-row" key={item.name}>
                  <span className="legend-key" style={{ background: palette[index] }} />
                  <span>{item.name}</span>
                  <strong>{formatNumber(item.value)}</strong>
                </div>
              ))}
              <div className="legend-foot"><Database size={14} /> Dataset-derived labels</div>
            </div>
          </div>
        </ChartPanel>

        <ChartPanel title="Abandonment trend" description="Monthly rate · source timestamps">
          <div className="chart-area">
            {charts ? <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={charts.abandonment_by_month} margin={{ top: 10, right: 12, left: -18, bottom: 0 }}>
                <defs><linearGradient id="abandonmentFill" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stopColor="#FF5A1F" stopOpacity={0.28} /><stop offset="100%" stopColor="#FF5A1F" stopOpacity={0.02} /></linearGradient></defs>
                <CartesianGrid vertical={false} stroke="#D8D1C7" />
                <XAxis dataKey="name" axisLine={false} tickLine={false} tick={{ fill: "#777B84", fontSize: 10 }} />
                <YAxis axisLine={false} tickLine={false} tickFormatter={percent} tick={{ fill: "#777B84", fontSize: 10 }} />
                <Tooltip formatter={(value: number) => percent(value)} />
                <Area type="monotone" dataKey="abandonment_rate" stroke="#FF5A1F" strokeWidth={2.5} fill="url(#abandonmentFill)" activeDot={{ r: 4 }} />
              </AreaChart>
            </ResponsiveContainer> : <EmptyChart />}
          </div>
        </ChartPanel>
      </section>

      <section className="dashboard-grid">
        <ChartPanel title="Traffic source activity" description="Session count by acquisition source">
          <div className="chart-area">
            {charts ? <ResponsiveContainer width="100%" height="100%">
              <BarChart data={charts.abandonment_by_traffic_source} margin={{ top: 10, right: 12, left: -18, bottom: 0 }}>
                <CartesianGrid vertical={false} stroke="#D8D1C7" />
                <XAxis dataKey="name" axisLine={false} tickLine={false} tick={{ fill: "#777B84", fontSize: 9 }} />
                <YAxis axisLine={false} tickLine={false} tick={{ fill: "#777B84", fontSize: 10 }} />
                <Tooltip formatter={(value: number) => formatNumber(value)} />
                <Bar dataKey="sessions" name="Sessions" fill="#FF5A1F" radius={[7, 7, 0, 0]} />
              </BarChart>
            </ResponsiveContainer> : <EmptyChart />}
          </div>
        </ChartPanel>

        <ChartPanel title="Device sessions" description="Share of observed session volume">
          <div className="donut-layout compact-donut">
            <div className="donut-wrap">
              {charts ? <ResponsiveContainer width="100%" height="100%">
                <PieChart>
                  <Pie data={charts.abandonment_by_device} dataKey="sessions" nameKey="name" innerRadius={54} outerRadius={78} paddingAngle={4} stroke="none">
                    {charts.abandonment_by_device.map((item, index) => <Cell key={item.name} fill={palette[index + 1]} />)}
                  </Pie>
                  <Tooltip formatter={(value: number) => formatNumber(value)} />
                </PieChart>
              </ResponsiveContainer> : <EmptyChart />}
            </div>
            <div className="legend-list">
              {(charts?.abandonment_by_device ?? []).map((item, index) => (
                <div className="legend-row" key={item.name}>
                  <span className="legend-key" style={{ background: palette[index + 1] }} />
                  <span>{item.name}</span>
                  <strong>{formatNumber(item.sessions)}</strong>
                </div>
              ))}
            </div>
          </div>
        </ChartPanel>
      </section>

      <section className="panel insight-panel">
        <div className="section-title-row">
          <div><p className="eyebrow">DATA-LED OBSERVATIONS</p><h2>Signals worth a closer look</h2></div>
          <span className="section-caption">Descriptive only · synthetic sessions</span>
        </div>
        <div className="insight-grid">
          <article className="insight-card"><span className="insight-icon violet"><TrendingDown size={17} /></span><div><small>Highest abandonment category</small><strong>{insights.highestRisk?.name ?? "—"}</strong><span>{insights.highestRisk ? percent(insights.highestRisk.abandonment_rate) : "No data"}</span></div></article>
          <article className="insight-card"><span className="insight-icon mint"><BadgeCheck size={17} /></span><div><small>Highest conversion category</small><strong>{insights.bestConversion?.name ?? "—"}</strong><span>{insights.bestConversion ? percent(1 - insights.bestConversion.abandonment_rate) : "No data"}</span></div></article>
          <article className="insight-card"><span className="insight-icon blue"><Activity size={17} /></span><div><small>Most active traffic source</small><strong>{insights.busiestSource?.name ?? "—"}</strong><span>{insights.busiestSource ? `${formatNumber(insights.busiestSource.sessions)} sessions` : "No data"}</span></div></article>
        </div>
      </section>

      <section className="panel system-panel">
        <div className="section-title-row">
          <div><p className="eyebrow">WORKSPACE HEALTH</p><h2>System status</h2></div>
          <Link className="text-link" to="/settings">Workspace settings <ArrowRight size={14} /></Link>
        </div>
        <div className="system-status-grid">
          <StatusCard label="API status" value={health?.status === "ok" ? "Connected" : health ? "Unavailable" : "Checking"} note="FastAPI health endpoint" icon={Activity} status={health?.status === "ok" ? "ready" : health ? "unavailable" : "pending"} />
          <StatusCard label="Dataset" value={health?.dataset_available ? "Available" : health ? "Missing" : "Checking"} note={summary ? `${formatNumber(summary.total_sessions)} source sessions` : "Source CSV status"} icon={Database} status={health?.dataset_available ? "ready" : health ? "unavailable" : "pending"} />
          <StatusCard label="Model status" value={models?.trained ? "Trained" : models ? "Needs training" : "Checking"} note={models?.selected_model ? `${models.selected_model} selected` : "Three-model comparison"} icon={Sparkles} status={models?.trained ? "ready" : models ? "pending" : "pending"} />
          <StatusCard label="Model artifacts" value={artifactReady ? `${models?.models.length} / 3 ready` : models ? "Incomplete" : "Checking"} note="AdaBoost · XGBoost · CatBoost" icon={Boxes} status={artifactReady ? "ready" : models ? "unavailable" : "pending"} />
        </div>
      </section>

      <section className="dashboard-grid">
        <ChartPanel title="Recent predictions" description="Saved simulator activity">
          {recent?.predictions.length ? <div className="recent-list">
            {recent.predictions.slice(0, 5).map((row) => (
              <div className="recent-row" key={row.id}>
                <span className={`recent-outcome ${row.predicted_cart_abandoned ? "caution" : "positive"}`} />
                <span className="recent-id">#{row.id}</span>
                <span className="recent-class">{row.model} · {row.risk_category} risk</span>
                <strong>{percent(row.abandonment_probability)}</strong>
                <small>{new Date(row.created_at).toLocaleTimeString()}</small>
              </div>
            ))}
          </div> : <div className="empty-inline">{recent ? "No saved predictions yet." : "Prediction history is unavailable."}<Link to="/simulator">Open simulator <ArrowRight size={13} /></Link></div>}
        </ChartPanel>
        <ChartPanel title="Model Lab" description="Train and compare the existing CartSense models">
          <div className="lab-summary">
            <div className="lab-mark"><Sparkles size={22} /></div>
            <div><strong>{models?.trained ? "Model comparison ready" : "Models need training"}</strong><p>AdaBoost · XGBoost · CatBoost</p><Link className="text-link" to="/models">Open Model Lab <ArrowRight size={14} /></Link></div>
          </div>
        </ChartPanel>
      </section>

      <footer className="page-foot">CartSense AI <span>·</span> Synthetic data workspace <span>·</span> No real-world performance claim</footer>
    </motion.div>
  );
}
