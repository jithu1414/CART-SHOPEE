import { lazy, Suspense, useEffect, useMemo, useRef, useState } from "react";
import {
  Bell, Check, ChevronDown, Database, Menu, Search, Settings2, UploadCloud,
} from "lucide-react";
import { Link, Navigate, Route, Routes, useLocation, useNavigate } from "react-router-dom";
import Sidebar from "./components/Sidebar";
import { DEFAULT_DATASET_ID, useWorkspace } from "./context/WorkspaceContext";

const Analytics = lazy(() => import("./pages/Analytics"));
const CustomerInsights = lazy(() => import("./pages/CustomerInsights"));
const Dashboard = lazy(() => import("./pages/DashboardHome"));
const DatasetStudio = lazy(() => import("./pages/DatasetStudio"));
const FeatureImportance = lazy(() => import("./pages/FeatureImportance"));
const Models = lazy(() => import("./pages/Models"));
const Nudges = lazy(() => import("./pages/Nudges"));
const Simulator = lazy(() => import("./pages/Simulator"));
const TrainingHistory = lazy(() => import("./pages/TrainingHistory"));
const Utility = lazy(() => import("./pages/Utility"));

const searchItems = [
  { label: "Dashboard", detail: "Active workspace overview & KPIs", to: "/" },
  { label: "Dataset Studio", detail: "Upload CSV/Excel, profile & One-Click AutoML", to: "/datasets" },
  { label: "Dataset Overview & EDA", detail: "Session or uploaded dataset profiling", to: "/sessions" },
  { label: "Customer Insights", detail: "Visitor cohorts and categories", to: "/insights" },
  { label: "Model Lab", detail: "AutoML training, metrics & score diagnostics", to: "/models" },
  { label: "Training History", detail: "Run history, timestamps & reproducibility", to: "/history" },
  { label: "Prediction Simulator", detail: "Live inference & local SHAP", to: "/simulator" },
  { label: "Feature Importance", detail: "Global feature & SHAP contributions", to: "/features" },
  { label: "SHAP Explainability", detail: "Global SHAP, dependence plots & drivers", to: "/explain" },
  { label: "Report Center", detail: "JSON dataset & model evaluation reports", to: "/reports" },
  { label: "Nudge Optimization", detail: "Evaluate a recovery scenario", to: "/nudges" },
  { label: "Settings", detail: "Workspace and API status", to: "/settings" },
];

export default function App() {
  const [menuOpen, setMenuOpen] = useState(false);
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false);
  const [searchText, setSearchText] = useState("");
  const [searchOpen, setSearchOpen] = useState(false);
  const [openPopover, setOpenPopover] = useState<"notifications" | "profile" | "dataset" | null>(null);
  const searchInput = useRef<HTMLInputElement>(null);
  const location = useLocation();
  const navigate = useNavigate();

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

  const searchResults = useMemo(() => {
    const query = searchText.trim().toLowerCase();
    return query
      ? searchItems.filter((item) => `${item.label} ${item.detail}`.toLowerCase().includes(query))
      : [];
  }, [searchText]);

  useEffect(() => {
    const handleShortcut = (event: KeyboardEvent) => {
      if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "k") {
        event.preventDefault();
        searchInput.current?.focus();
      }
      if (event.key === "Escape") {
        setSearchOpen(false);
        setOpenPopover(null);
      }
    };
    window.addEventListener("keydown", handleShortcut);
    return () => window.removeEventListener("keydown", handleShortcut);
  }, []);

  useEffect(() => {
    setSearchOpen(false);
    setOpenPopover(null);
  }, [location.pathname]);

  function openSearchResult(path: string) {
    navigate(path);
    setSearchText("");
    setSearchOpen(false);
  }

  return (
    <div className={`app-shell${sidebarCollapsed ? " sidebar-is-collapsed" : ""}`}>
      <div
        className={`mobile-scrim${menuOpen ? " visible" : ""}`}
        onClick={() => setMenuOpen(false)}
      />
      <div className={`sidebar-wrap${menuOpen ? " open" : ""}`}>
        <Sidebar
          collapsed={sidebarCollapsed}
          onToggleCollapse={() => setSidebarCollapsed((collapsed) => !collapsed)}
          onNavigate={() => setMenuOpen(false)}
        />
      </div>
      <main className="main-area">
        <header className="topbar">
          <button
            className="mobile-menu icon-button"
            onClick={() => setMenuOpen((open) => !open)}
            aria-label="Toggle navigation"
            aria-expanded={menuOpen}
          >
            <Menu size={19} />
          </button>
          <div className="topbar-search-wrap">
            <label className="global-search">
              <Search size={16} aria-hidden="true" />
              <input
                ref={searchInput}
                value={searchText}
                onChange={(event) => {
                  setSearchText(event.target.value);
                  setSearchOpen(true);
                  setOpenPopover(null);
                }}
                onFocus={() => setSearchOpen(true)}
                onKeyDown={(event) => {
                  if (event.key === "Enter" && searchResults[0]) {
                    openSearchResult(searchResults[0].to);
                  }
                }}
                placeholder="Search datasets, models, SHAP, history..."
                aria-label="Search CartSense"
                aria-expanded={searchOpen && searchResults.length > 0}
              />
              <kbd>Ctrl + K</kbd>
            </label>
            {searchOpen && searchResults.length > 0 && (
              <div className="search-results" role="listbox" aria-label="Search results">
                {searchResults.map((item) => (
                  <button
                    type="button"
                    role="option"
                    key={item.to}
                    onClick={() => openSearchResult(item.to)}
                  >
                    <span>{item.label}</span>
                    <small>{item.detail}</small>
                  </button>
                ))}
              </div>
            )}
          </div>
          <div className="topbar-actions">
            <div className="topbar-menu-wrap">
              <button
                type="button"
                className="workspace-badge"
                onClick={() => setOpenPopover((open) => open === "dataset" ? null : "dataset")}
                aria-expanded={openPopover === "dataset"}
              >
                <span />
                {isDefaultWorkspace
                  ? "Synthetic Dataset (100K)"
                  : `${activeUploaded?.name ?? "Uploaded Dataset"} (${activeUploaded?.row_count.toLocaleString() ?? "…"} rows)`}
                <ChevronDown size={13} />
              </button>
              {openPopover === "dataset" && (
                <div className="topbar-popover notification-popover switcher-popover">
                  <strong>Switch Active Dataset</strong>
                  <div className="switcher-list">
                    <button
                      type="button"
                      className={`switcher-item${isDefaultWorkspace ? " active" : ""}`}
                      onClick={() => {
                        selectDataset(DEFAULT_DATASET_ID);
                        setOpenPopover(null);
                      }}
                    >
                      <div>
                        <span>Synthetic Dataset (100K)</span>
                        <small>Default CartSense commerce workspace · 30 cols</small>
                      </div>
                      {isDefaultWorkspace && <Check size={14} />}
                    </button>

                    {datasets.map((ds) => (
                      <button
                        type="button"
                        key={ds.dataset_id}
                        className={`switcher-item${activeDatasetId === ds.dataset_id ? " active" : ""}`}
                        onClick={() => {
                          selectDataset(ds.dataset_id);
                          setOpenPopover(null);
                        }}
                      >
                        <div>
                          <span>{ds.name}</span>
                          <small>
                            {ds.row_count.toLocaleString()} × {ds.column_count} · {ds.active_task ?? "auto"}
                            {ds.trained ? ` · ${ds.selected_model}` : ""}
                          </small>
                        </div>
                        {activeDatasetId === ds.dataset_id && <Check size={14} />}
                      </button>
                    ))}
                  </div>
                  <Link
                    to="/datasets"
                    onClick={() => setOpenPopover(null)}
                    className="switcher-upload-link"
                  >
                    <UploadCloud size={13} /> Manage or upload CSV / Excel dataset →
                  </Link>
                </div>
              )}
            </div>
            <div className="topbar-menu-wrap">
              <button
                className="icon-button notification-button"
                onClick={() => setOpenPopover((open) => open === "notifications" ? null : "notifications")}
                aria-label="Notifications"
                aria-expanded={openPopover === "notifications"}
              >
                <Bell size={18} />
                <i />
              </button>
              {openPopover === "notifications" && (
                <div className="topbar-popover notification-popover">
                  <strong>Workspace Status</strong>
                  {activeJob && (activeJob.status === "queued" || activeJob.status === "running") ? (
                    <>
                      <p>AutoML Job Running ({activeJob.progress?.percent ?? 0}%)</p>
                      <small>{activeJob.progress?.message}</small>
                    </>
                  ) : isDefaultWorkspace ? (
                    <>
                      <p>CartSense 100K synthetic workspace active.</p>
                      <small>{datasets.length} uploaded dataset(s) available in the switcher.</small>
                    </>
                  ) : (
                    <>
                      <p>{activeUploaded?.name ?? "Uploaded dataset"} active.</p>
                      <small>
                        <Database size={11} style={{ display: "inline", marginRight: 4 }} />
                        {activeUploaded?.trained
                          ? `Best model ready: ${activeUploaded.selected_model}`
                          : "Click Analyze & Train All Models to run AutoML."}
                      </small>
                    </>
                  )}
                </div>
              )}
            </div>
            <div className="topbar-menu-wrap">
              <button
                className="topbar-user"
                onClick={() => setOpenPopover((open) => open === "profile" ? null : "profile")}
                aria-label="Open profile menu"
                aria-expanded={openPopover === "profile"}
              >
                <span className="avatar">CA</span>
                <span className="profile-label"><strong>Workspace Admin</strong><small>Admin</small></span>
                <ChevronDown size={14} />
              </button>
              {openPopover === "profile" && (
                <div className="topbar-popover profile-popover">
                  <span className="profile-popover-title">Workspace Admin</span>
                  <small>CartSense Intelligence</small>
                  <Link to="/settings" onClick={() => setOpenPopover(null)}>
                    <Settings2 size={15} /> Workspace settings
                  </Link>
                </div>
              )}
            </div>
          </div>
        </header>
        <div className={`page-content${location.pathname === "/" ? " dashboard-page-content" : ""}`}>
          <Suspense fallback={<div className="page-loading">Loading workspace…</div>}>
            <Routes>
              <Route path="/" element={<Dashboard />} />
              <Route path="/datasets" element={<DatasetStudio />} />
              <Route path="/sessions" element={<Analytics />} />
              <Route path="/insights" element={<CustomerInsights />} />
              <Route path="/models" element={<Models />} />
              <Route path="/training" element={<Models />} />
              <Route path="/history" element={<TrainingHistory />} />
              <Route path="/simulator" element={<Simulator />} />
              <Route path="/features" element={<FeatureImportance />} />
              <Route path="/nudges" element={<Nudges />} />
              <Route path="/profit" element={<Nudges />} />
              <Route path="/thresholds" element={<Nudges />} />
              {["/explain", "/reports", "/api", "/monitoring", "/settings"].map((path) => (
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
