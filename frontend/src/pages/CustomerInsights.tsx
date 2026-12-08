import { useEffect, useMemo, useState } from "react";
import { Check, ShoppingBag, ShoppingCart, Users } from "lucide-react";
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import DynamicChartCard from "../components/DynamicChartCard";
import MetricCard from "../components/MetricCard";
import PageHeading from "../components/PageHeading";
import { useWorkspace } from "../context/WorkspaceContext";
import { api, type DatasetOverview, type EdaCharts } from "../services/api";

const percent = (value: number) => `${(value * 100).toFixed(1)}%`;

export default function CustomerInsights() {
  const { isDefaultWorkspace, activeDetail, activeDashboard } = useWorkspace();
  const [summary, setSummary] = useState<DatasetOverview | null>(null);
  const [charts, setCharts] = useState<EdaCharts | null>(null);
  const [error, setError] = useState("");

  useEffect(() => {
    if (!isDefaultWorkspace) return;
    let active = true;
    Promise.all([api.overview(), api.charts()])
      .then(([overview, data]) => {
        if (active) { setSummary(overview); setCharts(data); }
      })
      .catch((cause: Error) => { if (active) setError(cause.message); });
    return () => { active = false; };
  }, [isDefaultWorkspace]);

  const bestSegment = useMemo(() => {
    const rows = charts?.abandonment_by_visitor_type ?? [];
    const sorted = [...rows].sort((a, b) => a.abandonment_rate - b.abandonment_rate);
    return sorted[0]?.name.replaceAll("_", " ").replace(/\b\w/g, (c) => c.toUpperCase()) ?? "—";
  }, [charts]);

  if (!isDefaultWorkspace) {
    if (!activeDetail || !activeDashboard) return <div className="page-loading">Loading…</div>;
    const allInsights = [
      ...activeDashboard.insights.patterns.slice(0, 2),
      ...activeDashboard.insights.relationships.slice(0, 1),
      ...activeDashboard.insights.model_performance.slice(0, 1),
    ];

    return (
      <div className="page-stack">
        <PageHeading
          title="Insights"
          description={`Key takeaways from ${activeDetail.dataset.name}.`}
        />
        <div className="two-col-grid">
          {activeDashboard.charts[0] && <DynamicChartCard chart={activeDashboard.charts[0]} />}
          <article className="panel">
            <div className="panel-heading"><h2>Key insights</h2></div>
            <div className="check-list">
              {allInsights.map((txt, idx) => (
                <div className="check-item" key={idx}>
                  <span className="check-badge"><Check size={12} /></span>
                  <span>{txt}</span>
                </div>
              ))}
            </div>
          </article>
        </div>
      </div>
    );
  }

  return (
    <div className="page-stack">
      <PageHeading
        title="Insights"
        description="Key takeaways from your data and models."
      />
      {error && <div className="alert error">{error}</div>}

      <section className="metric-grid">
        <MetricCard label="Cart abandonment" value={summary ? percent(summary.abandonment_rate) : "—"} icon={ShoppingCart} tone="rose" />
        <MetricCard label="Conversion rate" value={summary ? percent(summary.purchase_completion_rate) : "—"} icon={ShoppingBag} tone="mint" />
        <MetricCard label="Best segment" value={bestSegment} icon={Users} tone="amber" />
      </section>

      <section className="two-col-grid">
        <article className="panel">
          <div className="panel-heading">
            <h2>Abandonment by product category</h2>
          </div>
          <div className="chart-area">
            {charts && (
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={charts.abandonment_by_product_category.slice(0, 5)} margin={{ top: 8, right: 10, left: -16, bottom: 0 }}>
                  <CartesianGrid vertical={false} stroke="#E8E1D7" />
                  <XAxis dataKey="name" axisLine={false} tickLine={false} tick={{ fill: "#8E95A0", fontSize: 11 }} />
                  <YAxis axisLine={false} tickLine={false} tickFormatter={percent} tick={{ fill: "#8E95A0", fontSize: 11 }} />
                  <Tooltip formatter={(v: number) => percent(v)} />
                  <Bar dataKey="abandonment_rate" name="Abandonment" fill="#FF6B35" radius={[8, 8, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            )}
          </div>
        </article>

        <article className="panel">
          <div className="panel-heading">
            <h2>Key insights</h2>
          </div>
          <div className="check-list">
            <div className="check-item"><span className="check-badge"><Check size={12} /></span><span>Higher cart values tend to see more drop-offs in the demo dataset.</span></div>
            <div className="check-item"><span className="check-badge"><Check size={12} /></span><span>Returning visitors complete purchases more reliably than new visitors.</span></div>
            <div className="check-item"><span className="check-badge"><Check size={12} /></span><span>Coupons and discounts are associated with lower abandonment rates.</span></div>
            <div className="check-item"><span className="check-badge"><Check size={12} /></span><span>Synthetic data note: patterns reflect generated demo data, not live customers.</span></div>
          </div>
        </article>
      </section>
    </div>
  );
}
