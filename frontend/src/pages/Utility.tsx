import { useEffect, useState } from "react";
import { Download, FileText } from "lucide-react";
import PageHeading from "../components/PageHeading";
import { useWorkspace } from "../context/WorkspaceContext";
import { api } from "../services/api";
import { universalApi } from "../services/universalApi";

function downloadJsonBlob(filename: string, data: unknown) {
  const blob = new Blob([JSON.stringify(data, null, 2)], { type: "application/json" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.click();
  URL.revokeObjectURL(url);
}

export default function Utility({ path }: { path: string }) {
  const { isDefaultWorkspace, activeDatasetId, activeDetail, activeDashboard } = useWorkspace();
  const [health, setHealth] = useState<{ status: string; dataset_available: boolean; models_trained: boolean } | null>(null);
  const [monitoring, setMonitoring] = useState<Record<string, unknown> | null>(null);
  const [downloading, setDownloading] = useState("");
  const [error, setError] = useState("");

  useEffect(() => {
    api.health().then(setHealth).catch((cause: Error) => setError(cause.message));
    if (path === "/monitoring") {
      api.monitoring().then(setMonitoring).catch((cause: Error) => setError(cause.message));
    }
  }, [path]);

  async function downloadSectionReport(kind: "models" | "dataset" | "nudge" | "full") {
    setDownloading(kind);
    setError("");
    try {
      if (!isDefaultWorkspace) {
        if (kind === "full") {
          window.open(universalApi.reportUrl(activeDatasetId), "_blank");
          return;
        }
        const detail = await universalApi.getDataset(activeDatasetId);
        const dash = await universalApi.getDashboard(activeDatasetId);
        downloadJsonBlob(`${detail.dataset.name}-${kind}-report.json`, kind === "models" ? { models: dash.models, selected_model: dash.selected_model } : { profile: detail.profile, insights: dash.insights });
        return;
      }

      if (kind === "full") {
        window.open(api.reportUrl, "_blank");
        return;
      }
      if (kind === "models") {
        const data = await api.models();
        downloadJsonBlob("cartsense-model-performance-report.json", data);
      } else if (kind === "dataset") {
        const [overview, eda] = await Promise.all([api.overview(), api.edaSummary()]);
        downloadJsonBlob("cartsense-dataset-analysis-report.json", { overview, eda });
      } else {
        const models = await api.models();
        const nudge = models.selected_model
          ? await api.optimizeNudges({ model: models.selected_model, recovery_rate: 0.15, nudge_cost: 30, recovered_order_margin: 120 })
          : { note: "Train models first to calculate nudge report." };
        downloadJsonBlob("cartsense-nudge-optimization-report.json", nudge);
      }
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Could not generate report.");
    } finally {
      setDownloading("");
    }
  }

  if (path === "/reports") {
    const reportsList = [
      { id: "models" as const, title: "Model Performance Report", desc: "Model comparison, metrics and summary." },
      { id: "dataset" as const, title: "Dataset Analysis Report", desc: "Data profile, quality checks and key insights." },
      ...(isDefaultWorkspace
        ? [{ id: "nudge" as const, title: "Nudge Optimization Report", desc: "Offer simulation and estimated impact." }]
        : []),
      { id: "full" as const, title: "Full Project Report", desc: "Complete analysis, models, insights and summaries." },
    ];

    return (
      <div className="page-stack">
        <PageHeading
          title="Reports"
          description="Download and share your analysis results."
          action={
            <button type="button" className="button button-primary" disabled={downloading !== ""} onClick={() => void downloadSectionReport("full")}>
              <Download size={15} /> {downloading === "full" ? "Preparing…" : "Generate Report"}
            </button>
          }
        />

        {error && <div className="alert error">{error}</div>}

        <section className="panel">
          <div className="panel-heading"><h2>Available reports</h2></div>
          <div className="report-rows">
            {reportsList.map((rep) => (
              <div className="report-row" key={rep.id}>
                <div className="report-row-left">
                  <div className="report-icon"><FileText size={17} /></div>
                  <div>
                    <strong style={{ display: "block", fontSize: 14 }}>{rep.title}</strong>
                    <span style={{ fontSize: 12, color: "#8E95A0" }}>{rep.desc}</span>
                  </div>
                </div>
                <div className="report-row-actions">
                  <span className="pill pill-neutral">JSON</span>
                  <button
                    type="button"
                    className="button button-outline btn-sm"
                    disabled={downloading === rep.id}
                    onClick={() => void downloadSectionReport(rep.id)}
                  >
                    <Download size={13} /> {downloading === rep.id ? "Saving…" : "Download"}
                  </button>
                </div>
              </div>
            ))}
          </div>
        </section>
      </div>
    );
  }

  return (
    <div className="page-stack">
      <PageHeading
        title={path === "/monitoring" ? "System Monitoring" : "Settings"}
        description={
          path === "/monitoring"
            ? "Measured API latencies, prediction volume, and artifact status."
            : "Workspace connection status and environment settings."
        }
      />

      {error && <div className="alert error">{error}</div>}

      <section className="metric-grid">
        <article className="metric-card">
          <div className="metric-copy">
            <p className="metric-label">API Connection</p>
            <strong className="metric-value">{health?.status === "ok" ? "Connected" : error ? "Offline" : "Checking…"}</strong>
          </div>
        </article>
        <article className="metric-card">
          <div className="metric-copy">
            <p className="metric-label">Active Dataset</p>
            <strong className="metric-value">{isDefaultWorkspace ? "Demo (100K)" : activeDetail?.dataset.name ?? "Uploaded"}</strong>
          </div>
        </article>
        <article className="metric-card">
          <div className="metric-copy">
            <p className="metric-label">Models</p>
            <strong className="metric-value">
              {isDefaultWorkspace
                ? (health?.models_trained ? "Ready" : "Not trained")
                : (activeDashboard?.trained ? activeDashboard.selected_model ?? "Ready" : "Not trained")}
            </strong>
          </div>
        </article>
      </section>

      <article className="panel">
        <div className="panel-heading"><h2>Configuration Summary</h2></div>
        <ul className="utility-list">
          <li>API endpoint: configured via <code>VITE_API_BASE_URL</code> (default <code>http://localhost:8000</code>).</li>
          <li>Database storage: SQLite by default, or PostgreSQL via <code>DATABASE_URL</code>.</li>
          <li>Uploaded datasets remain isolated in dedicated folders per dataset ID.</li>
        </ul>
      </article>

      {path === "/monitoring" && monitoring && (
        <article className="panel">
          <div className="panel-heading"><h2>Monitoring Snapshot</h2></div>
          <pre className="monitor-json">{JSON.stringify(monitoring, null, 2)}</pre>
        </article>
      )}
    </div>
  );
}
