import { useEffect, useState } from "react";
import {
  ArrowRight, Award, Check, Database, Gift, HelpCircle,
  Play, ShoppingBag, ShoppingCart, UploadCloud,
} from "lucide-react";
import { Link } from "react-router-dom";
import AutoMLProgressBanner from "../components/AutoMLProgressBanner";
import MetricCard from "../components/MetricCard";
import PageHeading from "../components/PageHeading";
import { useWorkspace } from "../context/WorkspaceContext";
import { api, type DatasetOverview, type ModelsResponse } from "../services/api";

const modelLabels: Record<string, string> = { adaboost: "AdaBoost", xgboost: "XGBoost", catboost: "CatBoost" };

function getGreeting() {
  const hour = new Date().getHours();
  if (hour < 12) return "Good morning";
  if (hour < 17) return "Good afternoon";
  return "Good evening";
}

function UniversalHomeDashboard() {
  const { activeDetail, activeDashboard, activeJob, loading, error, startOneClickAutoML, cancelActiveJob } = useWorkspace();

  if (loading && !activeDashboard) return <div className="page-loading">Loading your dashboard…</div>;

  if (!activeDashboard || !activeDetail) {
    return (
      <div className="page-stack">
        {error && <div className="alert error">{error}</div>}
        <div className="empty-panel">
          <div className="empty-icon"><Database size={22} /></div>
          <h2 style={{ margin: 0 }}>No dataset loaded yet</h2>
          <p style={{ margin: 0, color: "#626872" }}>Upload a CSV or Excel file to get started.</p>
          <Link className="button button-primary" to="/add-data"><UploadCloud size={15} /> Add Data</Link>
        </div>
      </div>
    );
  }

  const jobRunning = activeJob?.status === "queued" || activeJob?.status === "running";
  const topDrivers = (activeDashboard.feature_importance ?? []).slice(0, 5);
  const maxImp = Math.max(...topDrivers.map((d) => d.importance), 0.01);

  return (
    <div className="page-stack">
      <PageHeading
        title={getGreeting()}
        description={`Here's an overview of ${activeDashboard.name}.`}
      />

      {error && <div className="alert error">{error}</div>}
      <AutoMLProgressBanner job={activeJob} onCancel={cancelActiveJob} />

      <section className="action-cards-grid">
        <Link to="/check-cart" className="action-card">
          <div className="action-card-icon"><ShoppingBag size={18} /></div>
          <div>
            <h3>Check a Cart</h3>
            <p>Test a prediction on your model</p>
          </div>
        </Link>
        <Link to="/why-abandoned" className="action-card">
          <div className="action-card-icon"><HelpCircle size={18} /></div>
          <div>
            <h3>See Why Carts Are Left</h3>
            <p>Top reasons &amp; simple insights</p>
          </div>
        </Link>
        <Link to="/models" className="action-card">
          <div className="action-card-icon"><Award size={18} /></div>
          <div>
            <h3>Models</h3>
            <p>Compare model accuracy &amp; speed</p>
          </div>
        </Link>
      </section>

      <section className="metric-grid">
        <MetricCard label="Rows Analysed" value={activeDetail.profile.row_count.toLocaleString()} icon={Database} tone="blue" />
        <MetricCard label="Target" value={activeDashboard.target_column ?? activeDashboard.task_type.replaceAll("_", " ")} icon={ShoppingCart} tone="rose" />
        <MetricCard label="Best Model" value={activeDashboard.selected_model ? activeDashboard.selected_model.replaceAll("_", " ") : "Not trained"} icon={Award} tone="amber" />
      </section>

      <section className="home-bottom-grid">
        <article className="panel">
          <div className="panel-heading">
            <h2>Top factors driving results</h2>
          </div>
          {topDrivers.length > 0 ? (
            <div className="hbar-list">
              {topDrivers.map((item) => (
                <div className="hbar-row" key={item.feature}>
                  <span className="hbar-row-label">{item.feature.replaceAll("_", " ")}</span>
                  <div className="hbar-track">
                    <div className="hbar-fill" style={{ width: `${Math.min(100, (item.importance / maxImp) * 100)}%` }} />
                  </div>
                  <span className="hbar-val">{item.importance.toFixed(2)}</span>
                </div>
              ))}
            </div>
          ) : (
            <p style={{ color: "#8E95A0", fontSize: 13 }}>Click Start Training to rank top features.</p>
          )}
        </article>

        <article className="panel" style={{ display: "flex", flexDirection: "column", justifyContent: "space-between", gap: 16 }}>
          <div>
            <div className="panel-heading">
              <h2>Your next step</h2>
            </div>
            <div className="check-list">
              <div className="check-item"><span className="check-badge"><Check size={12} /></span> Data ready ({activeDetail.profile.row_count.toLocaleString()} rows)</div>
              <div className="check-item">
                <span className={`check-badge${activeDashboard.trained ? "" : " is-warn"}`}><Check size={12} /></span>
                {activeDashboard.trained ? `Models trained (${activeDashboard.selected_model})` : "Models need training"}
              </div>
              <div className="check-item"><span className="check-badge"><Check size={12} /></span> Try a prediction</div>
            </div>
          </div>

          {activeDashboard.trained ? (
            <Link className="button button-primary full-button" to="/check-cart">
              Test a prediction <ArrowRight size={15} />
            </Link>
          ) : (
            <button type="button" className="button button-primary full-button" disabled={jobRunning} onClick={() => void startOneClickAutoML()}>
              <Play size={15} /> {jobRunning ? "Training…" : "Start training"}
            </button>
          )}
        </article>
      </section>
    </div>
  );
}

export default function DashboardHome() {
  const { isDefaultWorkspace } = useWorkspace();
  const [summary, setSummary] = useState<DatasetOverview | null>(null);
  const [models, setModels] = useState<ModelsResponse | null>(null);
  const [topReasons, setTopReasons] = useState<Array<{ feature: string; score: number }>>([]);
  const [healthOk, setHealthOk] = useState(true);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    if (!isDefaultWorkspace) return;
    let active = true;
    setLoading(true);
    Promise.allSettled([api.dashboard(), api.models(), api.health(), api.globalShap()])
      .then(([sumRes, modRes, healthRes, shapRes]) => {
        if (!active) return;
        if (sumRes.status === "fulfilled") setSummary(sumRes.value);
        else setError(sumRes.reason instanceof Error ? sumRes.reason.message : "Could not load summary.");
        if (modRes.status === "fulfilled") setModels(modRes.value);
        if (healthRes.status === "fulfilled") setHealthOk(healthRes.value.dataset_available);
        if (shapRes.status === "fulfilled") {
          const rows = (shapRes.value.features ?? [])
            .map((r) => ({ feature: r.feature, score: r.mean_absolute_shap ?? r.importance ?? 0 }))
            .sort((a, b) => b.score - a.score)
            .slice(0, 5);
          const total = rows.reduce((s, r) => s + r.score, 0) || 1;
          setTopReasons(rows.map((r) => ({ feature: r.feature, score: r.score / total })));
        }
      })
      .finally(() => { if (active) setLoading(false); });
    return () => { active = false; };
  }, [isDefaultWorkspace]);

  if (!isDefaultWorkspace) return <UniversalHomeDashboard />;
  if (loading && !summary) return <div className="page-loading">Loading…</div>;

  if (!healthOk && !summary) {
    return (
      <div className="page-stack">
        <div className="empty-panel">
          <div className="empty-icon"><Database size={22} /></div>
          <h2 style={{ margin: 0 }}>No dataset available</h2>
          <p style={{ margin: 0, color: "#626872" }}>Add your CSV or Excel data to get started.</p>
          <Link className="button button-primary" to="/add-data"><UploadCloud size={15} /> Add Data</Link>
        </div>
      </div>
    );
  }

  const bestModelName = models?.selected_model ? (modelLabels[models.selected_model] ?? models.selected_model) : "Not trained";
  const maxReason = Math.max(...topReasons.map((r) => r.score), 0.01);

  return (
    <div className="page-stack">
      <PageHeading
        title={getGreeting()}
        description="Here's how your carts are doing today."
      />

      {error && <div className="alert error">{error}</div>}

      <section className="action-cards-grid">
        <Link to="/check-cart" className="action-card">
          <div className="action-card-icon"><ShoppingBag size={18} /></div>
          <div>
            <h3>Check a Cart</h3>
            <p>Estimate if a shopper will leave</p>
          </div>
        </Link>
        <Link to="/why-abandoned" className="action-card">
          <div className="action-card-icon"><HelpCircle size={18} /></div>
          <div>
            <h3>See Why Carts Are Left</h3>
            <p>Top reasons &amp; insights</p>
          </div>
        </Link>
        <Link to="/plan-nudge" className="action-card">
          <div className="action-card-icon"><Gift size={18} /></div>
          <div>
            <h3>Plan a Nudge</h3>
            <p>Pick the right offer to bring them back</p>
          </div>
        </Link>
      </section>

      <section className="metric-grid">
        <MetricCard
          label="Sessions Analysed"
          value={summary ? summary.total_sessions.toLocaleString() : "—"}
          icon={ShoppingBag}
          tone="blue"
        />
        <MetricCard
          label="Carts Left Behind"
          value={summary ? `${(summary.abandonment_rate * 100).toFixed(1)}%` : "—"}
          icon={ShoppingCart}
          tone="rose"
        />
        <MetricCard
          label="Best Model"
          value={bestModelName}
          icon={Award}
          tone="amber"
        />
      </section>

      <section className="home-bottom-grid">
        <article className="panel">
          <div className="panel-heading">
            <h2>Top reasons carts are left</h2>
          </div>
          {topReasons.length > 0 ? (
            <div className="hbar-list">
              {topReasons.map((item) => (
                <div className="hbar-row" key={item.feature}>
                  <span className="hbar-row-label" style={{ textTransform: "capitalize" }}>
                    {item.feature.replaceAll("_", " ")}
                  </span>
                  <div className="hbar-track">
                    <div className="hbar-fill" style={{ width: `${Math.min(100, (item.score / maxReason) * 100)}%` }} />
                  </div>
                  <span className="hbar-val">{item.score.toFixed(2)}</span>
                </div>
              ))}
            </div>
          ) : (
            <p style={{ color: "#8E95A0", fontSize: 13 }}>Train models in Models to view top abandonment drivers.</p>
          )}
        </article>

        <article className="panel" style={{ display: "flex", flexDirection: "column", justifyContent: "space-between", gap: 16 }}>
          <div>
            <div className="panel-heading">
              <h2>Your next step</h2>
            </div>
            <div className="check-list">
              <div className="check-item"><span className="check-badge"><Check size={12} /></span> Data ready (synthetic demo)</div>
              <div className="check-item">
                <span className={`check-badge${models?.trained ? "" : " is-warn"}`}><Check size={12} /></span>
                {models?.trained ? "Models trained" : "Models need training"}
              </div>
              <div className="check-item"><span className="check-badge"><Check size={12} /></span> Try a prediction</div>
            </div>
          </div>

          <Link className="button button-primary full-button" to={models?.trained ? "/check-cart" : "/models"}>
            {models?.trained ? "Check a cart" : "Train models"} <ArrowRight size={15} />
          </Link>
        </article>
      </section>
    </div>
  );
}
