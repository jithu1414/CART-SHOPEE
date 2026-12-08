import { lazy, Suspense, useEffect, useMemo, useState } from "react";
import { Check, ChevronDown, LoaderCircle, Menu, UploadCloud } from "lucide-react";
import { Link, Navigate, Route, Routes, useLocation } from "react-router-dom";
import Sidebar from "./components/Sidebar";
import { DEFAULT_DATASET_ID, useWorkspace } from "./context/WorkspaceContext";

const Analytics = lazy(() => import("./pages/Analytics"));
const CustomerInsights = lazy(() => import("./pages/CustomerInsights"));
const Dashboard = lazy(() => import("./pages/DashboardHome"));
const DatasetStudio = lazy(() => import("./pages/DatasetStudio"));
const FeatureImportance = lazy(() => import("./pages/FeatureImportance"));
const Models = lazy(() => import("./pages/Models"));
const Nudges = lazy(() => import("./pages/Nudges"));
const PredictionsHistory = lazy(() => import("./pages/PredictionsHistory"));
const Simulator = lazy(() => import("./pages/Simulator"));
const TrainingHistory = lazy(() => import("./pages/TrainingHistory"));
const TrainingProgress = lazy(() => import("./pages/TrainingProgress"));
const Utility = lazy(() => import("./pages/Utility"));

export default function App() {
  const [menuOpen, setMenuOpen] = useState(false);
  const [switcherOpen, setSwitcherOpen] = useState(false);
  const location = useLocation();

  const {
    activeDatasetId,
    isDefaultWorkspace,
    datasets,
    activeDetail,
    activeJob,
    selectDataset,
  } = useWorkspace();

  const activeUploaded = useMemo(
    () => datasets.find((d) => d.dataset_id === activeDatasetId) ?? activeDetail?.dataset ?? null,
    [activeDatasetId, activeDetail, datasets],
  );

  useEffect(() => {
    setSwitcherOpen(false);
  }, [location.pathname]);

  const jobRunning = activeJob && (activeJob.status === "queued" || activeJob.status === "running");

  return (
    <div className="app-shell">
      <div
        className={`mobile-scrim${menuOpen ? " visible" : ""}`}
        onClick={() => setMenuOpen(false)}
      />
      <div className={`sidebar-wrap${menuOpen ? " open" : ""}`}>
        <Sidebar onNavigate={() => setMenuOpen(false)} />
      </div>

      <main className="main-area">
        <header className="topbar">
          <div className="topbar-left">
            <button
              className="mobile-menu icon-button"
              onClick={() => setMenuOpen((o) => !o)}
              aria-label="Open menu"
              aria-expanded={menuOpen}
            >
              <Menu size={19} />
            </button>
          </div>

          <div className="topbar-right">
            {jobRunning && (
              <Link to="/training-progress" className="job-pill">
                <LoaderCircle size={13} className="spin" />
                Training {activeJob.progress?.percent ?? 0}%
              </Link>
            )}

            <div className="topbar-menu-wrap">
              <button
                type="button"
                className="workspace-badge"
                onClick={() => setSwitcherOpen((o) => !o)}
                aria-expanded={switcherOpen}
              >
                <span />
                Dataset: {isDefaultWorkspace ? "Demo (100K)" : (activeUploaded?.name ?? "Uploaded")}
                <ChevronDown size={13} />
              </button>

              {switcherOpen && (
                <div className="topbar-popover">
                  <strong style={{ fontSize: 13 }}>Switch Dataset</strong>
                  <div className="switcher-list">
                    <button
                      type="button"
                      className={`switcher-item${isDefaultWorkspace ? " active" : ""}`}
                      onClick={() => {
                        selectDataset(DEFAULT_DATASET_ID);
                        setSwitcherOpen(false);
                      }}
                    >
                      <div>
                        <span>Demo Data (100K)</span>
                        <small>Synthetic commerce sessions</small>
                      </div>
                      {isDefaultWorkspace && <Check size={14} color="#FF6B35" />}
                    </button>

                    {datasets.map((ds) => (
                      <button
                        type="button"
                        key={ds.dataset_id}
                        className={`switcher-item${activeDatasetId === ds.dataset_id ? " active" : ""}`}
                        onClick={() => {
                          selectDataset(ds.dataset_id);
                          setSwitcherOpen(false);
                        }}
                      >
                        <div>
                          <span>{ds.name}</span>
                          <small>{ds.row_count.toLocaleString()} rows · {ds.trained ? "Ready" : "Not trained"}</small>
                        </div>
                        {activeDatasetId === ds.dataset_id && <Check size={14} color="#FF6B35" />}
                      </button>
                    ))}
                  </div>
                  <Link to="/add-data" onClick={() => setSwitcherOpen(false)} className="switcher-upload-link">
                    <UploadCloud size={14} /> Add or upload dataset →
                  </Link>
                </div>
              )}
            </div>
          </div>
        </header>

        <div className="page-content">
          <Suspense fallback={<div className="page-loading">Loading…</div>}>
            <Routes>
              <Route path="/" element={<Dashboard />} />
              <Route path="/add-data" element={<DatasetStudio />} />
              <Route path="/datasets" element={<DatasetStudio />} />
              <Route path="/check-cart" element={<Simulator />} />
              <Route path="/simulator" element={<Simulator />} />
              <Route path="/why-abandoned" element={<FeatureImportance mode="why" />} />
              <Route path="/explain" element={<FeatureImportance mode="why" />} />
              <Route path="/features" element={<FeatureImportance mode="importance" />} />
              <Route path="/plan-nudge" element={<Nudges />} />
              <Route path="/nudges" element={<Nudges />} />
              <Route path="/profit" element={<Nudges />} />
              <Route path="/thresholds" element={<Nudges />} />
              <Route path="/models" element={<Models />} />
              <Route path="/training" element={<Models />} />
              <Route path="/training-progress" element={<TrainingProgress />} />
              <Route path="/sessions" element={<Analytics />} />
              <Route path="/insights" element={<CustomerInsights />} />
              <Route path="/predictions" element={<PredictionsHistory />} />
              <Route path="/history" element={<TrainingHistory />} />
              {["/reports", "/api", "/monitoring", "/settings"].map((path) => (
                <Route key={path} path={path} element={<Utility path={path} />} />
              ))}
              <Route path="*" element={<Navigate to="/" replace />} />
            </Routes>
          </Suspense>
        </div>
      </main>
    </div>
  );
}
