import { useEffect, useMemo, useState } from "react";
import { CircleHelp, Users, UserRoundCheck, ShoppingBag, Sparkles } from "lucide-react";
import {
  Bar, BarChart, CartesianGrid, Cell, Pie, PieChart, ResponsiveContainer,
  Tooltip, XAxis, YAxis,
} from "recharts";
import ChartPanel from "../components/ChartPanel";
import MetricCard from "../components/MetricCard";
import PageHeading from "../components/PageHeading";
import { api, type DatasetOverview, type EdaCharts } from "../services/api";

const colors = ["#FF5A1F", "#9A9DA5", "#22B573", "#E6A23C", "#373B43", "#D8D1C7"];
const formatNumber = (value: number) => new Intl.NumberFormat("en-IN").format(value);
const percent = (value: number) => `${(value * 100).toFixed(1)}%`;

export default function CustomerInsights() {
  const [summary, setSummary] = useState<DatasetOverview | null>(null);
  const [charts, setCharts] = useState<EdaCharts | null>(null);
  const [error, setError] = useState("");

  useEffect(() => {
    let active = true;
    Promise.all([api.overview(), api.charts()])
      .then(([overview, data]) => {
        if (active) {
          setSummary(overview);
          setCharts(data);
        }
      })
      .catch((cause: Error) => { if (active) setError(cause.message); });
    return () => { active = false; };
  }, []);

  const visitorStats = useMemo(() => {
    const rows = charts?.abandonment_by_visitor_type ?? [];
    const total = rows.reduce((sum, row) => sum + row.sessions, 0);
    const newVisitors = rows.filter((row) => row.name.toLowerCase().includes("new")).reduce((sum, row) => sum + row.sessions, 0);
    const returning = rows.filter((row) => row.name.toLowerCase().includes("return")).reduce((sum, row) => sum + row.sessions, 0);
    const highestConversion = [...rows].sort((a, b) => a.abandonment_rate - b.abandonment_rate)[0];
    return { total, newVisitors, returning, highestConversion };
  }, [charts]);

  return (
    <div className="page-stack">
      <PageHeading
        eyebrow="OVERVIEW  /  CUSTOMER INSIGHTS"
        title="See the patterns behind visits."
        description="Compare synthetic visitor cohorts and category-level purchase behavior without inferring causality."
      />
      {error && <div className="alert error">{error}</div>}
      <div className="notice notice-amber"><span className="notice-icon"><CircleHelp size={17} /></span><span>Customer segments are generated synthetic data, not identified people. Category-level associations are descriptive and do not establish why a purchase or abandonment occurred.</span><span className="notice-tag">SYNTHETIC COHORTS</span></div>

      <section className="metric-grid" aria-label="Customer cohort metrics">
        <MetricCard label="Visitor types" value={charts ? String(charts.abandonment_by_visitor_type.length) : "—"} note="Distinct dataset visitor labels" icon={Users} tone="violet" />
        <MetricCard label="New visitor sessions" value={charts ? formatNumber(visitorStats.newVisitors) : "—"} note={visitorStats.total ? `${percent(visitorStats.newVisitors / visitorStats.total)} of visitor-labeled sessions` : "Not available"} icon={UserRoundCheck} tone="blue" />
        <MetricCard label="Returning visitor sessions" value={charts ? formatNumber(visitorStats.returning) : "—"} note={visitorStats.total ? `${percent(visitorStats.returning / visitorStats.total)} of visitor-labeled sessions` : "Not available"} icon={Users} tone="mint" />
        <MetricCard label="Purchase conversion" value={summary ? percent(summary.purchase_completion_rate) : "—"} note={summary ? `${formatNumber(summary.completed_purchases)} completed purchases` : "Loading dataset"} icon={ShoppingBag} tone="amber" />
        <MetricCard label="Product categories" value={charts ? String(charts.abandonment_by_product_category.length) : "—"} note="Distinct dataset category labels" icon={Sparkles} tone="rose" />
      </section>

      <section className="dashboard-grid dashboard-grid-main">
        <ChartPanel title="Visitor cohort distribution" description="Session count for each recorded visitor type">
          <div className="donut-layout">
            <div className="donut-wrap">
              {charts && <ResponsiveContainer width="100%" height="100%">
                <PieChart>
                  <Pie data={charts.abandonment_by_visitor_type} dataKey="sessions" nameKey="name" innerRadius={62} outerRadius={86} paddingAngle={4} stroke="none">
                    {charts.abandonment_by_visitor_type.map((row, index) => <Cell key={row.name} fill={colors[index % colors.length]} />)}
                  </Pie>
                  <Tooltip formatter={(value: number) => formatNumber(value)} />
                </PieChart>
              </ResponsiveContainer>}
              <div className="donut-label"><strong>{formatNumber(visitorStats.total)}</strong><span>sessions</span></div>
            </div>
            <div className="legend-list">
              {(charts?.abandonment_by_visitor_type ?? []).map((row, index) => <div className="legend-row" key={row.name}><span className="legend-key" style={{ background: colors[index % colors.length] }} /><span>{row.name}</span><strong>{formatNumber(row.sessions)}</strong></div>)}
            </div>
          </div>
        </ChartPanel>
        <ChartPanel title="Purchase conversion by visitor type" description="Share of sessions labeled as completed purchases">
          <div className="chart-area">
            {charts && <ResponsiveContainer width="100%" height="100%">
              <BarChart data={charts.abandonment_by_visitor_type.map((row) => ({ ...row, purchase_conversion: 1 - row.abandonment_rate }))} margin={{ top: 10, right: 12, left: -15, bottom: 0 }}>
                <CartesianGrid vertical={false} stroke="#D8D1C7" />
                <XAxis dataKey="name" axisLine={false} tickLine={false} tick={{ fill: "#777B84", fontSize: 10 }} />
                <YAxis axisLine={false} tickLine={false} tickFormatter={percent} tick={{ fill: "#777B84", fontSize: 10 }} />
                <Tooltip formatter={(value: number) => percent(value)} />
                <Bar dataKey="purchase_conversion" name="Purchase conversion" fill="#FF5A1F" radius={[6, 6, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>}
          </div>
        </ChartPanel>
      </section>

      <section className="dashboard-grid dashboard-grid-main">
        <ChartPanel title="Category purchase behavior" description="Observed session volume by product category">
          <div className="chart-area">
            {charts && <ResponsiveContainer width="100%" height="100%">
              <BarChart data={charts.abandonment_by_product_category} margin={{ top: 10, right: 12, left: -15, bottom: 0 }}>
                <CartesianGrid vertical={false} stroke="#D8D1C7" />
                <XAxis dataKey="name" axisLine={false} tickLine={false} tick={{ fill: "#777B84", fontSize: 9 }} />
                <YAxis axisLine={false} tickLine={false} tick={{ fill: "#777B84", fontSize: 10 }} />
                <Tooltip formatter={(value: number, name: string) => [name === "Sessions" ? formatNumber(value) : percent(value), name]} />
                <Bar dataKey="sessions" name="Sessions" fill="#9A9DA5" radius={[6, 6, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>}
          </div>
        </ChartPanel>
        <ChartPanel title="Abandonment by category" description="Category-level label rates in the synthetic sample">
          <div className="chart-area">
            {charts && <ResponsiveContainer width="100%" height="100%">
              <BarChart data={charts.abandonment_by_product_category} margin={{ top: 10, right: 12, left: -15, bottom: 0 }}>
                <CartesianGrid vertical={false} stroke="#D8D1C7" />
                <XAxis dataKey="name" axisLine={false} tickLine={false} tick={{ fill: "#777B84", fontSize: 9 }} />
                <YAxis axisLine={false} tickLine={false} tickFormatter={percent} tick={{ fill: "#777B84", fontSize: 10 }} />
                <Tooltip formatter={(value: number) => percent(value)} />
                <Bar dataKey="abandonment_rate" name="Abandonment rate" fill="#FF5A1F" radius={[6, 6, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>}
          </div>
        </ChartPanel>
      </section>

      <article className="panel table-panel">
        <div className="panel-heading"><div><h2>Category and visitor segment summary</h2><p>Rates and counts calculated from observed labels</p></div></div>
        <div className="table-scroll"><table><thead><tr><th>Segment</th><th>Label</th><th>Sessions</th><th>Purchase conversion</th><th>Abandonment</th></tr></thead><tbody>
          {[...(charts?.abandonment_by_visitor_type ?? []).map((row) => ({ ...row, group: "Visitor type" })), ...(charts?.abandonment_by_product_category ?? []).map((row) => ({ ...row, group: "Product category" }))].map((row) => <tr key={`${row.group}-${row.name}`}><td>{row.group}</td><td><strong>{row.name}</strong></td><td>{formatNumber(row.sessions)}</td><td>{percent(1 - row.abandonment_rate)}</td><td>{percent(row.abandonment_rate)}</td></tr>)}
        </tbody></table></div>
        <div className="table-foot">“Highest conversion” is a descriptive comparison of synthetic label rates, not a causal or production recommendation.</div>
      </article>
    </div>
  );
}
