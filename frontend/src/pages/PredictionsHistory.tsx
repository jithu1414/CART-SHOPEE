import { useEffect, useState } from "react";
import { ArrowRight, History, Sparkles } from "lucide-react";
import { Link } from "react-router-dom";
import PageHeading from "../components/PageHeading";
import { useWorkspace } from "../context/WorkspaceContext";
import { api } from "../services/api";
import { universalApi } from "../services/universalApi";

export default function PredictionsHistory() {
  const { isDefaultWorkspace, activeDatasetId, activeDetail } = useWorkspace();
  const [defaultRows, setDefaultRows] = useState<Awaited<ReturnType<typeof api.recentPredictions>> | null>(null);
  const [universalRows, setUniversalRows] = useState<Awaited<ReturnType<typeof universalApi.listPredictions>>["predictions"]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  useEffect(() => {
    let active = true;
    setLoading(true);
    setError("");
    if (isDefaultWorkspace) {
      api.recentPredictions()
        .then((res) => { if (active) setDefaultRows(res); })
        .catch((cause: Error) => { if (active) setError(cause.message); })
        .finally(() => { if (active) setLoading(false); });
    } else {
      universalApi.listPredictions(activeDatasetId)
        .then((res) => { if (active) setUniversalRows(res.predictions); })
        .catch((cause: Error) => { if (active) setError(cause.message); })
        .finally(() => { if (active) setLoading(false); });
    }
    return () => { active = false; };
  }, [isDefaultWorkspace, activeDatasetId]);

  const count = isDefaultWorkspace ? (defaultRows?.predictions.length ?? 0) : universalRows.length;

  return (
    <div className="page-stack">
      <PageHeading
        eyebrow="MORE TOOLS · PREDICTIONS HISTORY"
        title="Predictions History"
        description={
          isDefaultWorkspace
            ? "Recent saved cart checks from the demo commerce workspace."
            : `Saved predictions recorded for ${activeDetail?.dataset.name ?? "active dataset"}.`
        }
        action={
          <Link className="button button-primary" to="/check-cart">
            <Sparkles size={15} /> Check a Cart <ArrowRight size={15} />
          </Link>
        }
      />

      {error && <div className="alert error">{error}</div>}

      {loading ? (
        <div className="page-loading">Loading saved predictions…</div>
      ) : count === 0 ? (
        <div className="empty-panel">
          <div className="empty-icon"><History size={22} /></div>
          <h2>No saved predictions yet</h2>
          <p>Run a prediction on the Check a Cart page to see it saved here with its model score and timestamp.</p>
          <Link className="button button-primary" to="/check-cart">Go to Check a Cart</Link>
        </div>
      ) : isDefaultWorkspace && defaultRows ? (
        <>
          <section className="metric-grid">
            <article className="metric-card">
              <p className="metric-label">Low Risk Checks</p>
              <strong className="metric-value">{defaultRows.risk_distribution.low}</strong>
              <span className="metric-note">Saved demo checks</span>
            </article>
            <article className="metric-card">
              <p className="metric-label">Medium Risk Checks</p>
              <strong className="metric-value">{defaultRows.risk_distribution.medium}</strong>
              <span className="metric-note">Saved demo checks</span>
            </article>
            <article className="metric-card">
              <p className="metric-label">High Risk Checks</p>
              <strong className="metric-value">{defaultRows.risk_distribution.high}</strong>
              <span className="metric-note">Saved demo checks</span>
            </article>
          </section>

          <article className="panel table-panel">
            <div className="panel-heading">
              <div>
                <h2>Recent Cart Checks ({defaultRows.predictions.length})</h2>
                <p>Persisted predictions (synthetic demo estimates, not live customer outcomes)</p>
              </div>
            </div>
            <div className="table-scroll">
              <table>
                <thead>
                  <tr>
                    <th>ID</th>
                    <th>Model</th>
                    <th>Abandonment Risk</th>
                    <th>Risk Level</th>
                    <th>Outcome</th>
                    <th>Checked At</th>
                  </tr>
                </thead>
                <tbody>
                  {defaultRows.predictions.map((row) => (
                    <tr key={row.id}>
                      <td>#{row.id}</td>
                      <td><strong>{row.model}</strong></td>
                      <td>{(row.abandonment_probability * 100).toFixed(1)}%</td>
                      <td>
                        <span className={`pill ${row.risk_category === "high" ? "pill-red" : row.risk_category === "medium" ? "pill-amber" : "pill-green"}`}>
                          {row.risk_category}
                        </span>
                      </td>
                      <td>{row.predicted_cart_abandoned ? "Likely left behind" : "Likely completed"}</td>
                      <td>{new Date(row.created_at).toLocaleString()}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </article>
        </>
      ) : (
        <article className="panel table-panel">
          <div className="panel-heading">
            <div>
              <h2>Saved Predictions ({universalRows.length})</h2>
              <p>Recorded predictions for {activeDetail?.dataset.name}</p>
            </div>
          </div>
          <div className="table-scroll">
            <table>
              <thead>
                <tr>
                  <th>ID</th>
                  <th>Model</th>
                  <th>Task</th>
                  <th>Result</th>
                  <th>Speed</th>
                  <th>Time</th>
                </tr>
              </thead>
              <tbody>
                {universalRows.map((row) => (
                  <tr key={row.id}>
                    <td>#{row.id}</td>
                    <td><strong>{row.model}</strong></td>
                    <td>{row.task_type.replaceAll("_", " ")}</td>
                    <td style={{ whiteSpace: "normal", minWidth: 220 }}>{row.output?.summary ?? JSON.stringify(row.output)}</td>
                    <td>{row.latency_ms.toFixed(1)} ms</td>
                    <td>{new Date(row.created_at).toLocaleString()}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </article>
      )}
    </div>
  );
}
