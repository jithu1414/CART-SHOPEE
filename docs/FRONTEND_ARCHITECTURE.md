# Frontend Architecture

## 1. Overview

The CartSense AI frontend is a React 19 + TypeScript single-page application built with Vite, styled using custom CSS design tokens in `frontend/src/styles.css` alongside Tailwind CSS utilities, and animated with Framer Motion. Data visualizations are powered by Recharts, and icons come from `lucide-react`.

## 2. Directory Structure

```text
frontend/
├── index.html                   # Document shell & metadata
├── nginx.conf                   # SPA fallback routing for Docker production builds
├── package.json                 # React 19, Vite 6, Recharts, Lucide, Framer Motion, Tailwind
├── tailwind.config.js           # Tailwind content globs
├── tsconfig*.json               # Strict TypeScript compiler configuration
├── vite.config.ts               # Dev server port 5173, strictPort, watch exclusions
├── public/
│   ├── cart-growth-hero-orange.png
│   └── cart-growth-hero.png
└── src/
    ├── main.tsx                 # BrowserRouter mount + styles.css import
    ├── App.tsx                  # App shell, lazy route definitions, topbar search (Ctrl+K) & popovers
    ├── styles.css               # Complete design system tokens, layout grids, dark/light panels
    ├── vite-env.d.ts            # Vite client types
    ├── components/
    │   ├── ChartPanel.tsx       # Standardized chart card container
    │   ├── MetricCard.tsx       # KPI summary card with tone accent
    │   ├── PageHeading.tsx      # Page eyebrow, H1, subheading, and action slot
    │   └── Sidebar.tsx          # Collapsible grouped navigation sidebar
    ├── pages/
    │   ├── DashboardHome.tsx    # Default "/" route: KPIs, trends, quick simulator, recent predictions
    │   ├── Dashboard.tsx        # Alternative dashboard component (retained in codebase, unused by "/" route)
    │   ├── Analytics.tsx        # "/sessions": EDA metrics, segment switcher, 30-column leakage table
    │   ├── CustomerInsights.tsx # "/insights": Visitor cohorts & product category breakdowns
    │   ├── Models.tsx           # "/models" & "/training": Optuna training launcher & test metrics
    │   ├── Simulator.tsx        # "/simulator": 5-input inference + local TreeSHAP explanation
    │   ├── FeatureImportance.tsx# "/features": Global TreeSHAP / AdaBoost coefficient importance
    │   ├── Nudges.tsx           # "/nudges", "/profit", "/thresholds": Profit sweep + A/B evaluator
    │   └── Utility.tsx          # "/explain", "/reports", "/api", "/monitoring", "/settings"
    └── services/
        └── api.ts               # Typed fetch wrapper and TypeScript interfaces for FastAPI endpoints
```

## 3. Routing & Navigation

`App.tsx` lazy-loads all pages via `React.lazy` and `Suspense`, and `Sidebar.tsx` organizes primary navigation into four groups:

| Group | Route | Page Component | Purpose |
|---|---|---|---|
| **Overview** | `/` | `DashboardHome` | Hero, 5 KPI cards, monthly trend chart, outcome donut, AI insights, model table, 5-input quick simulator, recent predictions, system status |
| **Overview** | `/sessions` | `Analytics` | Data quality strip, session activity metrics, segment selector (`device`, `category`, `visitor`, `source`), weekend vs. weekday, 30-column audit table |
| **Overview** | `/insights` | `CustomerInsights` | Visitor cohort distribution, conversion by visitor type, category volume & abandonment rates |
| **Machine learning** | `/models` (alias `/training`) | `Models` | Optuna trial selector (`1, 2, 3, 5, 10`), train button, PR-AUC bars, test metrics table, confusion matrices, calibration reliability curves, artifact details |
| **Machine learning** | `/simulator` | `Simulator` | 5-input form populated with `/api/simulator/defaults`, calibrated abandonment risk, and top-5 local SHAP contributions |
| **Machine learning** | `/features` | `FeatureImportance` | Model selector (`adaboost`, `xgboost`, `catboost`), top-5 normalized global importance bar chart and feature notes |
| **Machine learning** | `/explain` | `Utility` | Explainability guidance and API health status |
| **Optimization** | `/nudges` (aliases `/profit`, `/thresholds`) | `Nudges` | Interactive recovery rate (`0–80%`), threshold (`0.01–1.00`), cost, and margin controls; validation profit curve; randomized A/B uplift evaluator |
| **System** | `/settings` | `Utility` | Environment variable notes and API readiness cards |
| **Utility (direct URL)** | `/reports`, `/api`, `/monitoring` | `Utility` | Live JSON monitoring inspection (`/monitoring`), reporting links, API summary |

Any unknown path redirects to `/` via `<Navigate to="/" replace />`.

## 4. API Integration (`frontend/src/services/api.ts`)

- Base URL resolves from `import.meta.env.VITE_API_BASE_URL ?? "http://localhost:8000"`.
- A centralized `request<T>(path, init)` helper sets `Content-Type: application/json`, parses FastAPI `detail` messages on non-2xx responses, and raises typed `Error` instances handled in UI alert banners.
- `api.reportUrl` points directly to `${API_BASE}/api/eda/report` for one-click JSON report downloads.

## 5. UX & Integrity Design Patterns

- **No Client-Side ML Approximation:** Predictions, defaults, EDA stats, and profit sweeps are always fetched from FastAPI; if the backend or CSV is unavailable, UI panels display explicit status notices rather than fabricated fallback numbers.
- **Explicit Synthetic & Causal Disclaimers:** Every analytics, model, simulator, and nudge page displays contextual notices clarifying that data is synthetic and associations/abandonment risk do not imply causal nudge uplift.
- **Global Quick Search:** `Ctrl+K` / `Cmd+K` focuses the topbar search input to jump across workspaces.
