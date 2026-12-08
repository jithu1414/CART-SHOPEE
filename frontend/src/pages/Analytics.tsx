import { useEffect, useState } from "react";
import { AlertTriangle, ChevronDown, ChevronRight, Cpu, Database, Download, FileSpreadsheet, Layers, MousePointer2, ShoppingCart, Timer, Users } from "lucide-react";
import {
  Bar, BarChart, CartesianGrid, Cell, ComposedChart, Line, ResponsiveContainer,
  Tooltip, XAxis, YAxis,
} from "recharts";
import ChartPanel from "../components/ChartPanel";
import DynamicChartCard from "../components/DynamicChartCard";
import MetricCard from "../components/MetricCard";
import PageHeading from "../components/PageHeading";
import { useWorkspace } from "../context/WorkspaceContext";
import { api, type DatasetOverview, type EdaCharts, type EdaSummary } from "../services/api";
import { universalApi } from "../services/universalApi";

type ColumnInfo = { name: string; dtype: string; missing: number; unique: number; used_for_training: boolean; excluded_reason: string | null };
type Dimension = "device" | "category" | "visitor" | "source";
type RateChartKey = "abandonment_by_device" | "abandonment_by_product_category" | "abandonment_by_visitor_type" | "abandonment_by_traffic_source";

const percent = (value: number) => `${(value * 100).toFixed(1)}%`;
const formatNumber = (value: number) => new Intl.NumberFormat("en-IN").format(value);
const series: Record<Dimension, { label: string; rows: RateChartKey }> = {
  device: { label: "Device type", rows: "abandonment_by_device" },
  category: { label: "Product category", rows: "abandonment_by_product_category" },
  visitor: { label: "Visitor type", rows: "abandonment_by_visitor_type" },
  source: { label: "Traffic source", rows: "abandonment_by_traffic_source" },
};

function UniversalAnalyticsPage() {
  const { activeDatasetId, activeDetail, activeDashboard, activePreview } = useWorkspace();
  const [schemaOpen, setSchemaOpen] = useState(false);

  if (!activeDetail) return <div className="page-loading">Loading analytics…</div>;
  const profile = activeDetail.profile;

  return (
    <div className="page-stack">
      <PageHeading
        eyebrow={`MORE TOOLS · ANALYTICS · ${activeDetail.dataset.name}`}
        title="Dataset Analytics & Quality"
        description="Automatic distributions, missingness, duplicate checks, correlations, and column profiles."
        action={
          <a className="button button-outline" href={universalApi.reportUrl(activeDatasetId)} target="_blank" rel="noreferrer">
            <Download size={15} /> Export JSON Report
          </a>
        }
      />

      <section className="metric-grid">
        <MetricCard label="Rows" value={profile.row_count.toLocaleString()} note={`${profile.column_count} columns`} icon={Database} tone="blue" />
        <MetricCard label="Numeric Columns" value={String(profile.numeric_columns.length)} note={`${profile.boolean_columns.length} boolean`} icon={Cpu} tone="mint" />
        <MetricCard label="Categories & Dates" value={String(profile.categorical_columns.length)} note={`${profile.datetime_columns.length} datetime cols`} icon={FileSpreadsheet} tone="amber" />
        <MetricCard label="Missing Cells" value={`${profile.missing_cell_pct}%`} note={`${profile.total_missing_cells.toLocaleString()} cells`} icon={AlertTriangle} tone="rose" />
        <MetricCard label="Duplicates" value={profile.duplicate_rows.toLocaleString()} note={`${profile.duplicate_pct}% of rows`} icon={Layers} tone="blue" />
      </section>

      {activeDashboard && activeDashboard.charts.length > 0 && (
        <section className="two-col-grid">
          {activeDashboard.charts.map((chart) => (
            <DynamicChartCard key={chart.id} chart={chart} />
          ))}
        </section>
      )}

      <div className="accordion">
        <button type="button" className="accordion-trigger" aria-expanded={schemaOpen} onClick={() => setSchemaOpen((o) => !o)}>
          <span>Detailed Column Profiling, Correlations &amp; Sample Rows</span>
          {schemaOpen ? <ChevronDown size={17} /> : <ChevronRight size={17} />}
        </button>
        {schemaOpen && (
          <div className="accordion-body">
            <div className="table-scroll">
              <table>
                <thead>
                  <tr><th>Column</th><th>Role</th><th>Missing</th><th>Unique</th><th>IQR Outliers</th><th>Summary</th></tr>
                </thead>
                <tbody>
                  {profile.columns.map((col) => (
                    <tr key={col.name}>
                      <td><strong>{col.name}</strong></td>
                      <td><span className="pill pill-neutral">{col.inferred_role}</span></td>
                      <td>{col.missing_count} ({col.missing_pct}%)</td>
                      <td>{col.unique_count} ({col.unique_pct}%)</td>
                      <td>{col.outliers_iqr_count} ({col.outliers_iqr_pct}%)</td>
                      <td>
                        {col.inferred_role === "numeric" && col.stats
                          ? `min ${col.stats.min} · med ${col.stats.median} · max ${col.stats.max}`
                          : col.top_values
                            ? col.top_values.slice(0, 3).map((t) => `${t.value} (${t.count})`).join(", ")
                            : col.sample_values.slice(0, 2).join(", ")}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            {activePreview && (
              <div className="table-scroll" style={{ borderTop: "1px solid #E8E1D7", paddingTop: 12 }}>
                <table>
                  <thead><tr>{activePreview.columns.map((c) => <th key={c}>{c}</th>)}</tr></thead>
                  <tbody>
                    {activePreview.rows.slice(0, 12).map((row, i) => (
                      <tr key={i}>{activePreview.columns.map((c) => <td key={c}>{row[c] == null ? "—" : String(row[c]).slice(0, 42)}</td>)}</tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
}

export default function Analytics() {
  const { isDefaultWorkspace } = useWorkspace();
  const [summary, setSummary] = useState<DatasetOverview | null>(null);
  const [eda, setEda] = useState<EdaSummary | null>(null);
  const [charts, setCharts] = useState<EdaCharts | null>(null);
  const [columns, setColumns] = useState<ColumnInfo[]>([]);
  const [dimension, setDimension] = useState<Dimension>("category");
  const [schemaOpen, setSchemaOpen] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    if (!isDefaultWorkspace) return;
    let active = true;
    Promise.all([api.overview(), api.edaSummary(), api.charts(), api.columns()])
      .then(([overview, edaSummary, chartData, columnData]) => {
        if (!active) return;
        setSummary(overview);
        setEda(edaSummary);
        setCharts(chartData);
        setColumns(columnData.columns);
      })
      .catch((cause: Error) => { if (active) setError(cause.message); });
    return () => { active = false; };
  }, [isDefaultWorkspace]);

  if (!isDefaultWorkspace) {
    return <UniversalAnalyticsPage />;
  }

  const selectedSeries = charts?.[series[dimension].rows];

  return (
    <div className="page-stack">
      <PageHeading
        eyebrow="MORE TOOLS · ANALYTICS"
        title="Shopping Session Analytics"
        description="Explore trends, segments, and data quality across the 100K synthetic commerce sessions."
        action={<a className="button button-outline" href={api.reportUrl} target="_blank" rel="noreferrer"><Download size={15} /> Export JSON Report</a>}
      />

      {error && <div className="alert error">{error}</div>}

      <section className="metric-grid">
        <MetricCard label="Total Sessions" value={summary ? formatNumber(summary.total_sessions) : "—"} note="Synthetic commerce sessions" icon={Users} tone="blue" />
        <MetricCard label="Purchase Rate" value={summary ? percent(summary.purchase_completion_rate) : "—"} note={summary ? `${formatNumber(summary.completed_purchases)} completed orders` : "Labels"} icon={ShoppingCart} tone="mint" />
        <MetricCard label="Avg Session Duration" value={charts?.session_activity.average_session_duration_sec != null ? `${Math.round(charts.session_activity.average_session_duration_sec)} sec` : "—"} note="Mean browsing time" icon={Timer} tone="amber" />
        <MetricCard label="Single-Page Rate" value={charts?.session_activity.single_page_rate != null ? percent(charts.session_activity.single_page_rate) : "—"} note="Activity proxy" icon={MousePointer2} tone="rose" />
      </section>

      <section className="two-col-grid">
        <ChartPanel title="Completed vs Abandoned Carts" description="Observed outcomes in the 100K synthetic dataset">
          <div className="chart-area">
            {charts && (
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={charts.target_distribution} margin={{ top: 10, right: 12, left: -12, bottom: 0 }}>
                  <CartesianGrid vertical={false} stroke="#E8E1D7" />
                  <XAxis dataKey="name" axisLine={false} tickLine={false} tick={{ fill: "#8A909B", fontSize: 11 }} />
                  <YAxis axisLine={false} tickLine={false} tick={{ fill: "#8A909B", fontSize: 11 }} />
                  <Tooltip formatter={(v: number) => formatNumber(v)} />
                  <Bar dataKey="value" name="Sessions" radius={[6, 6, 0, 0]}>
                    {charts.target_distribution.map((row) => (
                      <Cell key={row.name} fill={row.name.toLowerCase().includes("purchase") ? "#1B9C63" : "#FF6B35"} />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            )}
          </div>
        </ChartPanel>

        <ChartPanel
          title={`Abandonment by ${series[dimension].label}`}
          description="Compare segments across recorded shopping attributes"
          action={
            <label className="field" style={{ width: 155 }}>
              <select value={dimension} onChange={(e) => setDimension(e.target.value as Dimension)}>
                {Object.entries(series).map(([k, item]) => <option value={k} key={k}>{item.label}</option>)}
              </select>
            </label>
          }
        >
          <div className="chart-area">
            {selectedSeries && (
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={selectedSeries} margin={{ top: 10, right: 12, left: -12, bottom: 0 }}>
                  <CartesianGrid vertical={false} stroke="#E8E1D7" />
                  <XAxis dataKey="name" axisLine={false} tickLine={false} tick={{ fill: "#8A909B", fontSize: 10 }} />
                  <YAxis axisLine={false} tickLine={false} tickFormatter={percent} tick={{ fill: "#8A909B", fontSize: 11 }} />
                  <Tooltip formatter={(v: number) => percent(v)} />
                  <Bar dataKey="abandonment_rate" name="Abandonment Rate" fill="#FF6B35" radius={[6, 6, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            )}
          </div>
        </ChartPanel>
      </section>

      <ChartPanel title="Monthly Trend" description="Sessions volume vs abandonment rate over time">
        <div className="chart-area">
          {charts && (
            <ResponsiveContainer width="100%" height="100%">
              <ComposedChart data={charts.abandonment_by_month} margin={{ top: 10, right: 12, left: -12, bottom: 0 }}>
                <CartesianGrid vertical={false} stroke="#E8E1D7" />
                <XAxis dataKey="name" axisLine={false} tickLine={false} tick={{ fill: "#8A909B", fontSize: 10 }} />
                <YAxis yAxisId="rate" axisLine={false} tickLine={false} tickFormatter={percent} tick={{ fill: "#8A909B", fontSize: 11 }} />
                <YAxis yAxisId="sessions" orientation="right" hide />
                <Tooltip formatter={(v: number, name: string) => [name === "Sessions" ? formatNumber(v) : percent(v), name]} />
                <Bar yAxisId="sessions" dataKey="sessions" name="Sessions" fill="#E8E1D7" radius={[5, 5, 0, 0]} />
                <Line yAxisId="rate" dataKey="abandonment_rate" name="Abandonment" stroke="#FF6B35" strokeWidth={2.5} dot={false} />
              </ComposedChart>
            </ResponsiveContainer>
          )}
        </div>
      </ChartPanel>

      <div className="accordion">
        <button type="button" className="accordion-trigger" aria-expanded={schemaOpen} onClick={() => setSchemaOpen((o) => !o)}>
          <span>Data Quality Strip &amp; 30-Column Leakage Safeguards ({columns.length} columns)</span>
          {schemaOpen ? <ChevronDown size={17} /> : <ChevronRight size={17} />}
        </button>
        {schemaOpen && (
          <div className="accordion-body">
            <div className="stats-strip">
              <div><span>Duplicate Rows</span><strong>{summary?.duplicate_rows ?? "—"}</strong></div>
              <div><span>Duplicate Session IDs</span><strong>{eda?.duplicate_session_ids ?? "—"}</strong></div>
              <div><span>Missing Cells</span><strong>{summary?.missing_cells ?? "—"}</strong></div>
              <div><span>Repeated Customers</span><strong>{eda?.duplicate_customer_ids ?? "—"}</strong></div>
            </div>
            <div className="table-scroll">
              <table>
                <thead><tr><th>Column</th><th>Type</th><th>Missing</th><th>Unique</th><th>Model Input</th><th>Handling</th></tr></thead>
                <tbody>
                  {columns.map((col) => (
                    <tr key={col.name}>
                      <td><strong>{col.name}</strong></td>
                      <td>{col.dtype}</td>
                      <td>{formatNumber(col.missing)}</td>
                      <td>{formatNumber(col.unique)}</td>
                      <td>{col.used_for_training ? "Yes" : "No"}</td>
                      <td>{col.excluded_reason ?? "Used in model preprocessing"}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
