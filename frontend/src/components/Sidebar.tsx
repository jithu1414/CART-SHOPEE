import { useState } from "react";
import {
  Activity, ChevronDown, ChevronRight, FileText, Gift,
  HelpCircle, History, Home, Layers, Settings,
  ShoppingBag, ShoppingCart, Sparkles, UploadCloud,
} from "lucide-react";
import { Link, NavLink, useLocation } from "react-router-dom";

const primaryNav = [
  { label: "Home", to: "/", icon: Home, match: ["/"] },
  { label: "Add Data", to: "/add-data", icon: UploadCloud, match: ["/add-data", "/datasets"] },
  { label: "Check a Cart", to: "/check-cart", icon: ShoppingBag, match: ["/check-cart", "/simulator"] },
  { label: "Why Carts Are Left", to: "/why-abandoned", icon: HelpCircle, match: ["/why-abandoned", "/explain"] },
  { label: "Plan a Nudge", to: "/plan-nudge", icon: Gift, match: ["/plan-nudge", "/nudges", "/profit", "/thresholds"] },
  { label: "Models", to: "/models", icon: Layers, match: ["/models", "/training", "/training-progress"] },
  { label: "Insights", to: "/insights", icon: Sparkles, match: ["/insights"] },
  { label: "Reports", to: "/reports", icon: FileText, match: ["/reports"] },
];

const moreToolsNav = [
  { label: "Analytics", to: "/sessions", icon: Activity },
  { label: "Predictions History", to: "/predictions", icon: History },
  { label: "Training History", to: "/history", icon: History },
];

export default function Sidebar({
  onNavigate,
}: {
  onNavigate?: () => void;
}) {
  const location = useLocation();
  const [moreOpen, setMoreOpen] = useState(() =>
    moreToolsNav.some((item) => location.pathname === item.to),
  );

  return (
    <aside className="sidebar">
      <div className="brand-row">
        <Link className="brand" to="/" onClick={onNavigate} title="CartSense AI">
          <span className="brand-mark"><ShoppingCart size={17} strokeWidth={2.2} /></span>
          <span className="brand-copy">
            <strong>CartSense <span>AI</span></strong>
            <small>Cart insights</small>
          </span>
        </Link>
      </div>

      <nav className="nav-groups" aria-label="Main navigation">
        {primaryNav.map(({ label, to, icon: Icon, match }) => {
          const active = match.includes(location.pathname);
          return (
            <NavLink
              key={to}
              to={to}
              end={to === "/"}
              onClick={onNavigate}
              className={`nav-link${active ? " active" : ""}`}
            >
              <Icon size={16} strokeWidth={1.9} />
              <span>{label}</span>
            </NavLink>
          );
        })}

        <button
          type="button"
          className="nav-link"
          style={{ justifyContent: "space-between", color: "#8E95A0", fontSize: 12, marginTop: 6 }}
          aria-expanded={moreOpen}
          onClick={() => setMoreOpen((v) => !v)}
        >
          <span>More Tools</span>
          {moreOpen ? <ChevronDown size={14} /> : <ChevronRight size={14} />}
        </button>

        {moreOpen && (
          <div style={{ display: "flex", flexDirection: "column", gap: 2, paddingLeft: 8 }}>
            {moreToolsNav.map(({ label, to, icon: Icon }) => (
              <NavLink
                key={to}
                to={to}
                onClick={onNavigate}
                className={({ isActive }) => `nav-link${isActive ? " active" : ""}`}
              >
                <Icon size={15} strokeWidth={1.9} />
                <span>{label}</span>
              </NavLink>
            ))}
          </div>
        )}
      </nav>

      <div className="sidebar-bottom">
        <NavLink
          to="/settings"
          onClick={onNavigate}
          className={({ isActive }) => `nav-link${isActive ? " active" : ""}`}
        >
          <Settings size={16} strokeWidth={1.9} />
          <span>Settings</span>
        </NavLink>

        <div className="sidebar-user">
          <span className="sidebar-avatar">JJ</span>
          <div className="sidebar-user-meta">
            <strong>Workspace</strong>
            <small>Local Edition</small>
          </div>
        </div>
      </div>
    </aside>
  );
}
