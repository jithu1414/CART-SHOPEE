import {
  Activity, ArrowRight, BarChart3, ChartNoAxesCombined, CircleDollarSign,
  FileText, History, Home, Layers, PanelLeftClose, PanelLeftOpen, Play, Settings,
  ShoppingCart, Sparkles, Target, UploadCloud, Users, Waypoints,
} from "lucide-react";
import { Link, NavLink, useLocation } from "react-router-dom";
import { useWorkspace } from "../context/WorkspaceContext";

const groups = [
  {
    label: "",
    items: [
      { label: "Dashboard", to: "/", icon: Home },
      { label: "Dataset & AutoML", to: "/datasets", icon: UploadCloud },
      { label: "Dataset Overview", to: "/sessions", icon: Activity },
      { label: "Customer Insights", to: "/insights", icon: Users },
    ],
  },
  {
    label: "ML & Explainability",
    items: [
      { label: "Model Lab", to: "/models", icon: Layers },
      { label: "Training History", to: "/history", icon: History },
      { label: "Feature Importance", to: "/features", icon: ChartNoAxesCombined },
      { label: "SHAP Explainability", to: "/explain", icon: Waypoints },
    ],
  },
  {
    label: "Optimization & Reports",
    items: [
      { label: "Prediction Simulator", to: "/simulator", icon: Play },
      { label: "Nudge Optimization", to: "/nudges", icon: Target },
      { label: "Report Center", to: "/reports", icon: FileText },
    ],
  },
  {
    label: "System",
    items: [
      { label: "Settings", to: "/settings", icon: Settings },
    ],
  },
];

export default function Sidebar({
  onNavigate,
  onToggleCollapse,
  collapsed = false,
}: {
  onNavigate?: () => void;
  onToggleCollapse?: () => void;
  collapsed?: boolean;
}) {
  const location = useLocation();
  const { isDefaultWorkspace, activeDetail } = useWorkspace();

  return (
    <aside className={`sidebar${collapsed ? " is-collapsed" : ""}`}>
      <div className="brand-row">
        <Link className="brand" to="/" onClick={onNavigate} title="CartSense AI">
          <span className="brand-mark"><ShoppingCart size={20} strokeWidth={2.2} /></span>
          <span className="brand-copy">
            <strong>CartSense <span>AI</span></strong>
            <small>{isDefaultWorkspace ? "E-Commerce Intelligence" : activeDetail?.dataset.name ?? "Dataset Workspace"}</small>
          </span>
        </Link>
        <button
          type="button"
          className="sidebar-collapse icon-button"
          onClick={onToggleCollapse}
          aria-label={collapsed ? "Expand sidebar" : "Collapse sidebar"}
          title={collapsed ? "Expand sidebar" : "Collapse sidebar"}
        >
          {collapsed ? <PanelLeftOpen size={15} /> : <PanelLeftClose size={15} />}
        </button>
      </div>
      <nav className="nav-groups" aria-label="Main navigation">
        {groups.map((group, idx) => (
          <div className="nav-group" key={group.label || `group-${idx}`}>
            {group.label && <p className="nav-label">{group.label}</p>}
            {group.items.map(({ label, to, icon: Icon }) => (
              <NavLink
                key={to}
                to={to}
                end={to === "/"}
                onClick={onNavigate}
                title={collapsed ? label : undefined}
                className={({ isActive }) => (
                  `nav-link${isActive || (to === "/models" && location.pathname === "/training") ? " active" : ""}`
                )}
              >
                <Icon size={17} strokeWidth={1.9} /><span>{label}</span>
              </NavLink>
            ))}
          </div>
        ))}
      </nav>
      <div className="sidebar-bottom">
        <div className="sidebar-glow-wave" aria-hidden="true" />
        <Link className="plan-card" to={isDefaultWorkspace ? "/datasets" : "/models"} onClick={onNavigate}>
          <span className="plan-icon"><Sparkles size={16} /></span>
          <span className="plan-copy">
            <strong>{isDefaultWorkspace ? "One-Click AutoML" : "Explore Model Lab"}</strong>
            <small>
              {isDefaultWorkspace
                ? "Upload any CSV or Excel dataset for instant ML & SHAP."
                : `Active task: ${activeDetail?.dataset.active_task ?? "auto"}`}
            </small>
            <span className="plan-action">{isDefaultWorkspace ? "Open Dataset Studio" : "Open Model Lab"} <ArrowRight size={13} /></span>
          </span>
        </Link>
        <div className="sidebar-mini-links" aria-hidden="true">
          <BarChart3 size={12} />
          <CircleDollarSign size={12} />
        </div>
      </div>
    </aside>
  );
}
