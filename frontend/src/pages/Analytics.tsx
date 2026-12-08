import { useEffect, useState } from "react";
import { AlertTriangle, CircleHelp, Cpu, Database, Download, FileSpreadsheet, Layers, MousePointer2, ShoppingCart, Timer, Users } from "lucide-react";
import {
  Bar, BarChart, CartesianGrid, Cell, ComposedChart, Line, ResponsiveContainer,
  Tooltip, XAxis, YAxis,
} from "recharts";
import AutoMLProgressBanner from "../components/AutoMLProgressBanner";
import ChartPanel from "../components/ChartPanel";
import DynamicChartCard from "../components/DynamicChartCard";
import MetricCard from "../components/MetricCard";
import PageHeading from "../components/PageHeading";
import { useWorkspace } from "../context/WorkspaceContext";
import { api, type DatasetOverview, type EdaCharts, type EdaSummary, type RateRow } from "../services/api";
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

function UniversalDatasetEda() {
  const {
    activeDatasetId,
    activeDetail,
    activeDashboard,
    activePreview,
    activeJob,
    cancelActiveJob,
  } = useWorkspace();

  if (!activeDetail) {
    return <div className="page-loading">Loading dataset profile…</div>;
  }

  const profile = activeDetail.profile;
  const imbalance = profile.imbalance_summary;

  return (
    <div className="page-stack">
      <PageHeading
        eyebrow={`OVERVIEW & EDA  /  ${activeDetail.dataset.name}`}
        title="Dataset Profiling, Quality & EDA"
        description="Automated schema detection, distributions, missingness, class imbalance, IQR outliers, constant/high-cardinality checks, and Pearson correlations."
        action={
          <a className="button button-outline" href={universalApi.reportUrl(activeDatasetId)} target="_blank" rel="noreferrer">
            <Download size={15} /> Export JSON Report
          </a>
        }
      />

      <AutoMLProgressBanner job={activeJob} onCancel={cancelActiveJob} />

      <section className="metric-grid">
        <MetricCard label="Total Rows" value={profile.row_count.toLocaleString()} note={`${profile.column_count} columns`} icon={Database} tone="violet" />
        <MetricCard label="Numeric Features" value={String(profile.numeric_columns.length)} note={`${profile.boolean_columns.length} boolean`} icon={Cpu} tone="mint" />
        <MetricCard label="Categorical / Date" value={String(profile.categorical_columns.length)} note={`${profile.datetime_columns.length} datetime`} icon={FileSpreadsheet} tone="blue" />
        <MetricCard label="Missing Cells" value={`${profile.missing_cell_pct}%`} note={`${profile.total_missing_cells.toLocaleString()} missing`} icon={AlertTriangle} tone="amber" />
        <MetricCard label="Duplicate Rows" value={profile.duplicate_rows.toLocaleString()} note={`${profile.duplicate_pct}% duplicates`} icon={Layers} tone="rose" />
      </section>

      <section className="stats-strip">
        <div><span>Constant columns</span><strong>{profile.constant_columns?.length ?? 0}</strong></div>
        <div><span>High-cardinality cols</span><strong>{profile.high_cardinality_columns?.length ?? 0}</strong></div>
        <div><span>Identifier candidates</span><strong>{profile.identifier_candidates.length}</strong></div>
        <div><span>Domain classification</span><strong>{profile.domain_hints.label}</strong></div>
        {imbalance ? (
          <div>
            <span>Target imbalance ({imbalance.column})</span>
            <strong>{imbalance.imbalance_ratio}:1 {imbalance.is_imbalanced ? "(Imbalanced)" : "(Balanced)"}</strong>
          </div>
        ) : (
          <div><span>Strong correlation pairs</span><strong>{profile.correlations.strong_pairs.length}</strong></div>
        )}
      </section>

      {activeDashboard && activeDashboard.charts.length > 0 && (
        <section className="dashboard-grid">
          {activeDashboard.charts.map((chart) => (
            <DynamicChartCard key={chart.id} chart={chart} />
          ))}
        </section>
      )}

      <article className="panel table-panel">
        <div className="panel-heading">
          <div>
            <h2>Column Profiling &amp; Outlier Summary</h2>
            <p>Inferred data roles, missing values, unique counts, and IQR outlier rates across all {profile.columns.length} columns.</p>
          </div>
          <FileSpreadsheet size={18} className="muted-icon" />
        </div>
        <div className="table-scroll">
          <table>
            <thead>
              <tr>
                <th>Column</th>
                <th>Role</th>
                <th>Missing</th>
                <th>Unique</th>
                <th>IQR Outliers</th>
                <th>Statistical Summary / Top Values</th>
              </tr>
            </thead>
            <tbody>
              {profile.columns.map((col) => (
                <tr key={col.name}>
                  <td><strong>{col.name}</strong></td>
                  <td><span className="best-pill">{col.inferred_role}</span></td>
                  <td>{col.missing_count} ({col.missing_pct}%)</td>
                  <td>{col.unique_count} ({col.unique_pct}%)</td>
                  <td>{col.outliers_iqr_count} ({col.outliers_iqr_pct}%)</td>
                  <td>
                    {col.inferred_role === "numeric" && col.stats
                      ? `min ${col.stats.min} · med ${col.stats.median} · mean ${col.stats.mean} · max ${col.stats.max}`
                      : col.top_values
                        ? col.top_values.slice(0, 3).map((t) => `${t.value} (${t.count})`).join(", ")
                        : col.sample_values.slice(0, 2).join(", ")}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </article>

      <section className="dashboard-grid">
        <article className="panel table-panel">
          <div className="panel-heading">
            <div><h2>Target Column Candidates</h2><p>Ranked supervised &amp; forecasting candidates</p></div>
          </div>
          <div className="table-scroll">
            <table>
              <thead><tr><th>Column</th><th>Tasks</th><th>Confidence</th><th>Reason</th></tr></thead>
              <tbody>
                {profile.target_candidates.map((cand) => (
                  <tr key={cand.column}>
                    <td><strong>{cand.column}</strong></td>
                    <td>{cand.suitable_tasks.join(", ")}</td>
                    <td>{Math.round(cand.confidence * 100)}%</td>
                    <td style={{ whiteSpace: "normal", minWidth: 220 }}>{cand.reason}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </article>

        <article className="panel table-panel">
          <div className="panel-heading">
            <div><h2>Strong Numeric Correlations</h2><p>Pairs with |Pearson r| &gt;= 0.25</p></div>
          </div>
          <div className="table-scroll">
            <table>
              <thead><tr><th>Feature A</th><th>Feature B</th><th>Pearson r</th></tr></thead>
              <tbody>
                {profile.correlations.strong_pairs.length === 0 ? (
                  <tr><td colSpan={3}>No linear numeric pairs with |r| &gt;= 0.25 found.</td></tr>
                ) : (
                  profile.correlations.strong_pairs.map((p, idx) => (
                    <tr key={idx}>
                      <td><strong>{p.feature_a}</strong></td>
                      <td>{p.feature_b}</td>
                      <td>{p.correlation.toFixed(3)}</td>
                    </tr>
                  ))
                )}
              </tbody>
            </table>
          </div>
        </article>
      </section>

      {activePreview && (
        <article className="panel table-panel">
          <div className="panel-heading">
            <div><h2>Sample Records ({activePreview.rows.length} shown)</h2><p>Raw uploaded values prior to model encoding</p></div>
          </div>
          <div className="table-scroll">
            <table>
              <thead><tr>{activePreview.columns.map((c) => <th key={c}>{c}</th>)}</tr></thead>
              <tbody>
                {activePreview.rows.slice(0, 15).map((row, i) => (
                  <tr key={i}>{activePreview.columns.map((c) => <td key={c}>{row[c] == null ? <em>null</em> : String(row[c]).slice(0, 48)}</td>)}</tr>
                ))}
              </tbody>
            </table>
          </div>
        </article>
      )}
    </div>
  );
}

export default function Analytics() {
  const { isDefaultWorkspace } = useWorkspace();
  const [summary, setSummary] = useState<DatasetOverview | null>(null);
  const [eda, setEda] = useState<EdaSummary | null>(null);
  const [charts, setCharts] = useState<EdaCharts | null>(null);
  const [columns, setColumns] = useState<ColumnInfo[]>([]);
  const [dimension, setDimension] = useState<Dimension>("device");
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
    return <UniversalDatasetEda />;
  }

  const selectedSeries = charts?.[series[dimension].rows];
  const weekendTotal = charts?.weekend_analysis.reduce((total, row) => total + row.sessions, 0) ?? 0;
  const weekendShare = weekendTotal
    ? (charts?.weekend_analysis.find((row) => row.name === "Weekend")?.sessions ?? 0) / weekendTotal
    : null;

  return (
    <div className="page-stack">
      <PageHeading
        eyebrow="OVERVIEW  /  SESSION ANALYSIS"
        title="Understand the session journey."
        description="Explore observed session activity and purchase labels in the supplied synthetic dataset."
        action={<a className="button button-outline" href={api.reportUrl} target="_blank" rel="noreferrer"><Download size={15} /> Export JSON report</a>}
      />
      {error && <div className="alert error">{error}. The backend dataset and API must be available to calculate EDA.</div>}
      <div className="notice notice-amber"><span className="notice-icon"><CircleHelp size={17} /></span><span>This dataset is synthetic. Rates describe generated data only. Single-page sessions are shown as an activity metric, not as a verified analytics bounce-rate definition.</span><span className="notice-tag">OBSERVED DATA</span></div>

      <section className="metric-grid" aria-label="Session analysis metrics">
        <MetricCard label="Total sessions" value={summary ? formatNumber(summary.total_sessions) : "—"} note={summary ? `${summary.column_count} source fields` : "Loading source"} icon={Users} tone="violet" />
        <MetricCard label="Single-page sessions" value={charts?.session_activity.single_page_rate != null ? percent(charts.session_activity.single_page_rate) : "—"} note={charts ? `${formatNumber(charts.session_activity.single_page_sessions)} sessions · activity proxy` : "Loading activity"} icon={MousePointer2} tone="rose" />
        <MetricCard label="Avg. session duration" value={charts?.session_activity.average_session_duration_sec != null ? `${Math.round(charts.session_activity.average_session_duration_sec).toLocaleString("en-IN")} sec` : "—"} note="Mean session_duration_sec" icon={Timer} tone="blue" />
        <MetricCard label="Purchase conversion" value={summary ? percent(summary.purchase_completion_rate) : "—"} note={summary ? `${formatNumber(summary.completed_purchases)} completed purchases` : "Loading labels"} icon={ShoppingCart} tone="mint" />
        <MetricCard label="Weekend share" value={weekendShare != null ? percent(weekendShare) : "—"} note={weekendTotal ? `${formatNumber(weekendTotal)} sessions classified` : "Weekend source data"} icon={FileSpreadsheet} tone="amber" />
      </section>

      <section className="stats-strip">
        <div><span>Rows × columns</span><strong>{summary ? `${formatNumber(summary.total_sessions)} × ${summary.column_count}` : "—"}</strong></div>
        <div><span>Duplicate records</span><strong>{summary?.duplicate_rows ?? "—"}</strong></div>
        <div><span>Duplicate session IDs</span><strong>{eda?.duplicate_session_ids ?? "—"}</strong></div>
        <div><span>Missing cells</span><strong>{summary?.missing_cells ?? "—"}</strong></div>
        <div><span>Invalid timestamps</span><strong>{summary?.invalid_timestamps ?? "—"}</strong></div>
        <div><span>Repeated customer IDs</span><strong>{eda?.duplicate_customer_ids ?? "—"}</strong></div>
      </section>

      <section className="dashboard-grid dashboard-grid-main">
        <ChartPanel title="Purchases vs. abandoned carts" description="cart_abandoned · 1 = abandoned, 0 = purchase completed">
          <div className="chart-area">
            {charts && <ResponsiveContainer width="100%" height="100%">
              <BarChart data={charts.target_distribution} margin={{ top: 10, right: 12, left: -18, bottom: 0 }}>
                <CartesianGrid vertical={false} stroke="#D8D1C7" />
                <XAxis dataKey="name" axisLine={false} tickLine={false} tick={{ fill: "#777B84", fontSize: 10 }} />
                <YAxis axisLine={false} tickLine={false} tick={{ fill: "#777B84", fontSize: 10 }} />
                <Tooltip formatter={(value: number) => formatNumber(value)} />
                <Bar dataKey="value" name="Sessions" radius={[6, 6, 0, 0]}>{charts.target_distribution.map((row) => <Cell key={row.name} fill={row.name.toLowerCase().includes("purchase") ? "#FF5A1F" : "#737982"} />)}</Bar>
              </BarChart>
            </ResponsiveContainer>}
          </div>
        </ChartPanel>
        <ChartPanel title="Abandonment trend" description="Monthly share of sessions labeled abandoned">
          <div className="chart-area">
            {charts && <ResponsiveContainer width="100%" height="100%">
              <ComposedChart data={charts.abandonment_by_month} margin={{ top: 10, right: 12, left: -18, bottom: 0 }}>
                <CartesianGrid vertical={false} stroke="#D8D1C7" />
                <XAxis dataKey="name" axisLine={false} tickLine={false} tick={{ fill: "#777B84", fontSize: 9 }} />
                <YAxis yAxisId="rate" axisLine={false} tickLine={false} tickFormatter={percent} tick={{ fill: "#777B84", fontSize: 10 }} />
                <Tooltip formatter={(value: number, name: string) => [name === "Sessions" ? formatNumber(value) : percent(value), name]} />
                <Bar yAxisId="sessions" dataKey="sessions" name="Sessions" fill="#9A9DA5" radius={[5, 5, 0, 0]} />
                <YAxis yAxisId="sessions" orientation="right" hide />
                <Line yAxisId="rate" dataKey="abandonment_rate" name="Abandonment" stroke="#FF5A1F" strokeWidth={2.5} dot={false} />
              </ComposedChart>
            </ResponsiveContainer>}
          </div>
        </ChartPanel>
      </section>

      <section className="dashboard-grid">
        <ChartPanel
          title={`Abandonment by ${series[dimension].label.toLowerCase()}`}
          description="Choose a segment to compare label rates"
          action={<label className="select-inline"><span className="sr-only">Segment by</span><select value={dimension} onChange={(event) => setDimension(event.target.value as Dimension)}>{Object.entries(series).map(([key, item]) => <option value={key} key={key}>{item.label}</option>)}</select></label>}
        >
          <div className="chart-area">
            {selectedSeries && <ResponsiveContainer width="100%" height="100%">
              <BarChart data={selectedSeries} margin={{ top: 10, right: 12, left: -12, bottom: 0 }}>
                <CartesianGrid vertical={false} stroke="#D8D1C7" />
                <XAxis dataKey="name" axisLine={false} tickLine={false} tick={{ fill: "#777B84", fontSize: 9 }} />
                <YAxis axisLine={false} tickLine={false} tickFormatter={percent} tick={{ fill: "#777B84", fontSize: 10 }} />
                <Tooltip formatter={(value: number) => percent(value)} />
                <Bar dataKey="abandonment_rate" name="Abandonment rate" fill="#FF5A1F" radius={[6, 6, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>}
          </div>
        </ChartPanel>
        <ChartPanel title="Weekend vs weekday" description="Sessions and observed purchase completion by period">
          <div className="chart-area">
            {charts && <ResponsiveContainer width="100%" height="100%">
              <BarChart data={charts.weekend_analysis} margin={{ top: 10, right: 12, left: -18, bottom: 0 }}>
                <CartesianGrid vertical={false} stroke="#D8D1C7" />
                <XAxis dataKey="name" axisLine={false} tickLine={false} tick={{ fill: "#777B84", fontSize: 10 }} />
                <YAxis axisLine={false} tickLine={false} tick={{ fill: "#777B84", fontSize: 10 }} />
                <Tooltip formatter={(value: number) => formatNumber(value)} />
                <Bar dataKey="sessions" name="Sessions" fill="#9A9DA5" radius={[6, 6, 0, 0]} />
                <Bar dataKey="completed_purchases" name="Completed purchases" fill="#22B573" radius={[6, 6, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>}
          </div>
        </ChartPanel>
      </section>

      <section className="dashboard-grid dashboard-grid-third">
        {[["Visitor type", charts?.abandonment_by_visitor_type ?? []], ["Traffic source", charts?.abandonment_by_traffic_source ?? []], ["Device distribution", charts?.abandonment_by_device ?? []]].map(([title, value]) => {
          const rows = value as RateRow[];
          return <ChartPanel key={title as string} title={title as string} description="Sessions by segment">
            <div className="segment-bars">{rows.map((row, index) => <div className="segment-bar-row" key={row.name}><div><span>{row.name}</span><strong>{formatNumber(row.sessions)}</strong></div><i><b style={{ width: `${summary ? (row.sessions / summary.total_sessions) * 100 : 0}%`, background: ["#FF5A1F", "#9A9DA5", "#22B573"][index % 3] }} /></i><small>{percent(row.abandonment_rate)} abandonment</small></div>)}</div>
          </ChartPanel>;
        })}
      </section>

      <article className="panel table-panel">
        <div className="panel-heading"><div><h2>Dataset columns and leakage safeguards</h2><p>{columns.length} source fields · {columns.filter((column) => column.used_for_training).length} prediction features used</p></div><FileSpreadsheet size={18} className="muted-icon" /></div>
        <div className="table-scroll"><table><thead><tr><th>Column</th><th>Type</th><th>Missing</th><th>Unique</th><th>Model input</th><th>Handling</th></tr></thead><tbody>{columns.map((column) => <tr key={column.name}><td><strong>{column.name}</strong></td><td>{column.dtype}</td><td>{formatNumber(column.missing)}</td><td>{formatNumber(column.unique)}</td><td>{column.used_for_training ? "Yes" : "No"}</td><td>{column.excluded_reason ?? "Preprocessed from training partition only"}</td></tr>)}</tbody></table></div>
        <div className="table-foot">session_id, customer_id, session_timestamp, pincode, purchase_completed, synthetic_nudge_response and cart_abandoned are never model inputs. Repeated customer IDs are purged across chronological partitions.</div>
      </article>
      <article className="panel note-panel"><strong>Synthetic nudge response</strong><p>{charts?.nudge_response_note ?? "Not loaded."} Estimated nudge recovery and realized profit remain unavailable until measured in a genuinely randomized treatment/control experiment.</p></article>
    </div>
  );
}
