from typing import Any

import numpy as np
import pandas as pd

from app.services.universal.insights_engine import generate_insights


def _build_score_explanation(task_type: str, best_model: dict[str, Any] | None, selection_basis: str | None) -> dict[str, Any]:
    if not best_model:
        return {
            "available": False,
            "summary": "Train models to inspect metric formulas, generalization gaps, and hyperparameter effects.",
            "metric_formula": None,
            "fit_diagnosis": None,
            "generalization_gap": None,
            "hyperparameters": {},
            "non_causal_note": "Model scores measure statistical performance on historical partitions and do not prove causality.",
        }

    metrics = best_model.get("metrics", {})
    gap = metrics.get("generalization_gap")
    fit_diag = metrics.get("fit_diagnosis")
    if task_type == "classification":
        formula = "Macro F1 = harmonic mean of Precision and Recall; ROC-AUC & PR-AUC rank predicted probabilities across thresholds."
        train_val = f"Train F1 {metrics.get('train_f1', '—')} vs. Validation F1 {metrics.get('validation_f1', '—')}"
    elif task_type == "regression":
        formula = "RMSE = sqrt(mean((actual - predicted)^2)); R² = 1 - SS_res / SS_tot (variance explained on held-out rows)."
        train_val = f"Train R² {metrics.get('train_r2', '—')} vs. Validation R² {metrics.get('validation_r2', '—')}"
    elif task_type == "clustering":
        formula = "Silhouette Score = (b - a) / max(a, b) comparing intra-cluster tightness (a) vs. nearest-cluster distance (b)."
        train_val = f"Cluster count {metrics.get('n_clusters', '—')} · Davies-Bouldin {metrics.get('davies_bouldin', '—')}"
    elif task_type == "time_series":
        formula = "RMSE & MAE computed on strictly future chronological holdout timestamps without leakage."
        train_val = f"Holdout RMSE {metrics.get('rmse', '—')} · MAPE {metrics.get('mape', '—')}%"
    else:
        formula = "Anomaly decision scores rank isolation path depth or local density deviation against training baseline."
        train_val = f"Flagged rate {round(float(metrics.get('anomaly_rate', 0)) * 100, 2)}%"

    diag_text = "Generalization appears balanced between train and validation folds."
    if fit_diag == "overfitting_risk":
        diag_text = f"Overfitting risk detected (train vs. validation gap = {gap}); stronger regularization or more data is advised."
    elif fit_diag == "underfitting_risk":
        diag_text = "Underfitting risk detected; both training and validation scores remain low, suggesting higher capacity or richer features."

    return {
        "available": True,
        "selected_model": best_model.get("label") or best_model.get("name"),
        "selection_basis": selection_basis or "Validation performance",
        "metric_formula": formula,
        "train_vs_validation": train_val,
        "generalization_gap": gap,
        "fit_diagnosis": fit_diag,
        "diagnosis_note": diag_text,
        "hyperparameters": best_model.get("best_params", {}),
        "non_causal_note": "High feature weights and SHAP values indicate predictive association within the model, not causal impact.",
    }


def build_dynamic_dashboard(
    df: pd.DataFrame,
    record_meta: dict[str, Any],
    profile: dict[str, Any],
    task_detection: dict[str, Any],
    latest_run: dict[str, Any] | None = None,
    recent_predictions: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    task_type = (
        latest_run["task_type"]
        if latest_run and latest_run.get("status") == "completed"
        else record_meta.get("active_task") or task_detection.get("suggested_task") or "classification"
    )
    target_col = (
        latest_run.get("target_column")
        if latest_run and latest_run.get("status") == "completed"
        else record_meta.get("target_column") or task_detection.get("suggested_target")
    )
    dt_col = (
        latest_run.get("datetime_column")
        if latest_run and latest_run.get("status") == "completed"
        else record_meta.get("datetime_column") or task_detection.get("suggested_datetime")
    )

    domain = profile.get("domain_hints", {})
    kpis: list[dict[str, Any]] = [
        {
            "label": "Total Records",
            "value": f"{profile['row_count']:,}",
            "note": f"{profile['column_count']} columns · {record_meta['file_format'].upper()}",
            "tone": "violet",
        },
        {
            "label": "Missing Cells",
            "value": f"{profile['missing_cell_pct']:.1f}%",
            "note": f"{profile['total_missing_cells']:,} missing values",
            "tone": "amber" if profile["missing_cell_pct"] > 0 else "mint",
        },
        {
            "label": "Duplicate Rows",
            "value": f"{profile['duplicate_rows']:,}",
            "note": f"{profile['duplicate_pct']:.1f}% duplicate records",
            "tone": "blue",
        },
    ]

    charts: list[dict[str, Any]] = []

    # Task-specific KPIs and charts
    if task_type == "classification" and target_col and target_col in df.columns:
        vc = df[target_col].dropna().astype(str).value_counts()
        top_class = vc.index[0] if not vc.empty else "—"
        top_share = (vc.iloc[0] / max(vc.sum(), 1) * 100) if not vc.empty else 0.0
        kpis.append({
            "label": f"Target Classes ({target_col})",
            "value": str(len(vc)),
            "note": f"Majority '{top_class}' ({top_share:.1f}%)",
            "tone": "rose",
        })
        charts.append({
            "id": "target_distribution",
            "title": f"Class Distribution: {target_col}",
            "subtitle": "Observed target class frequencies",
            "kind": "bar",
            "data": [{"name": str(k), "value": int(v)} for k, v in vc.head(15).items()],
            "x_key": "name",
            "y_keys": ["value"],
        })
        # Category breakdown vs target (first categorical feature)
        cat_candidates = [c for c in profile["categorical_columns"] if c != target_col]
        if cat_candidates and len(vc) == 2:
            cat_col = cat_candidates[0]
            pos_label = vc.index[-1]
            grouped = (
                df.assign(_pos=(df[target_col].astype(str) == str(pos_label)).astype(float))
                .groupby(cat_col, dropna=False)["_pos"]
                .agg(["count", "mean"])
                .reset_index()
                .head(10)
            )
            charts.append({
                "id": "category_target_rate",
                "title": f"{target_col} Rate by {cat_col}",
                "subtitle": f"Share of '{pos_label}' across {cat_col}",
                "kind": "bar",
                "data": [
                    {"name": "Missing" if pd.isna(r[cat_col]) else str(r[cat_col]), "rate": round(float(r["mean"]) * 100, 2), "count": int(r["count"])}
                    for _, r in grouped.iterrows()
                ],
                "x_key": "name",
                "y_keys": ["rate"],
            })

    elif task_type == "regression" and target_col and target_col in df.columns:
        num = pd.to_numeric(df[target_col], errors="coerce").dropna()
        if not num.empty:
            kpis.append({
                "label": f"Mean {target_col}",
                "value": f"{num.mean():,.2f}",
                "note": f"Median {num.median():,.2f} · Std {num.std():,.2f}",
                "tone": "rose",
            })
            counts, edges = np.histogram(num, bins=min(12, max(4, num.nunique())))
            charts.append({
                "id": "target_histogram",
                "title": f"Distribution of {target_col}",
                "subtitle": f"Min {num.min():,.2f} to Max {num.max():,.2f}",
                "kind": "bar",
                "data": [
                    {"name": f"{edges[i]:.1f}–{edges[i+1]:.1f}", "count": int(c)}
                    for i, c in enumerate(counts)
                ],
                "x_key": "name",
                "y_keys": ["count"],
            })
        # Relationship with top correlated numeric feature
        pairs = profile.get("correlations", {}).get("strong_pairs", [])
        target_pair = next((p for p in pairs if target_col in (p["feature_a"], p["feature_b"])), None)
        if target_pair:
            other = target_pair["feature_b"] if target_pair["feature_a"] == target_col else target_pair["feature_a"]
            sample_df = df[[other, target_col]].apply(pd.to_numeric, errors="coerce").dropna().head(150)
            charts.append({
                "id": "feature_relationship",
                "title": f"{target_col} vs. {other}",
                "subtitle": f"Pearson r = {target_pair['correlation']:.2f} (sample of {len(sample_df)} points)",
                "kind": "scatter",
                "data": [{"x": float(r[other]), "y": float(r[target_col])} for _, r in sample_df.iterrows()],
                "x_key": "x",
                "y_keys": ["y"],
                "x_label": other,
                "y_label": target_col,
            })

    elif task_type == "time_series" and dt_col and target_col and dt_col in df.columns and target_col in df.columns:
        ts_df = pd.DataFrame({
            "dt": pd.to_datetime(df[dt_col], errors="coerce", format="mixed"),
            "val": pd.to_numeric(df[target_col], errors="coerce"),
        }).dropna().sort_values("dt")
        if not ts_df.empty:
            kpis.append({
                "label": f"Latest {target_col}",
                "value": f"{ts_df['val'].iloc[-1]:,.2f}",
                "note": f"Mean {ts_df['val'].mean():,.2f} across {len(ts_df):,} periods",
                "tone": "rose",
            })
            # Cap visual points to 120 cleanly
            step = max(1, len(ts_df) // 120)
            sampled = ts_df.iloc[::step]
            charts.append({
                "id": "time_series_history",
                "title": f"{target_col} Over Time",
                "subtitle": f"Ordered by {dt_col}",
                "kind": "area",
                "data": [
                    {"date": r["dt"].strftime("%Y-%m-%d %H:%M") if r["dt"].hour or r["dt"].minute else r["dt"].strftime("%Y-%m-%d"), "actual": round(float(r["val"]), 4)}
                    for _, r in sampled.iterrows()
                ],
                "x_key": "date",
                "y_keys": ["actual"],
            })

    # Add model-specific KPI and diagnostics chart when trained
    best_model_summary = None
    feature_importance: list[dict[str, Any]] = []
    if latest_run and latest_run.get("status") == "completed":
        results = latest_run.get("results", {})
        models_list = results.get("models", [])
        selected = latest_run.get("selected_model")
        best = next((m for m in models_list if m["name"] == selected), None)
        if best:
            best_model_summary = best
            m = best["metrics"]
            feature_importance = best.get("feature_importance", [])
            if task_type == "classification":
                kpis.append({
                    "label": f"Best Model ({best['label']})",
                    "value": f"{m['f1_score']:.3f} F1",
                    "note": f"Acc {m['accuracy']:.3f} · ROC-AUC {m.get('roc_auc', 0):.3f}",
                    "tone": "mint",
                })
            elif task_type == "regression":
                kpis.append({
                    "label": f"Best Model ({best['label']})",
                    "value": f"R² {m['r2']:.3f}",
                    "note": f"RMSE {m['rmse']:.3f} · MAE {m['mae']:.3f}",
                    "tone": "mint",
                })
            elif task_type == "clustering":
                kpis.append({
                    "label": f"Best Clustering ({best['label']})",
                    "value": f"{m['n_clusters']} Clusters",
                    "note": f"Silhouette {m['silhouette_score']:.3f}",
                    "tone": "mint",
                })
                if m.get("cluster_sizes"):
                    charts.append({
                        "id": "cluster_sizes",
                        "title": "Cluster Size Distribution",
                        "subtitle": f"{best['label']} · Silhouette {m['silhouette_score']:.3f}",
                        "kind": "bar",
                        "data": [{"name": f"Cluster {c['cluster']}", "count": c["count"]} for c in m["cluster_sizes"]],
                        "x_key": "name",
                        "y_keys": ["count"],
                    })
                if m.get("pca_points"):
                    charts.append({
                        "id": "cluster_pca",
                        "title": "2D PCA Cluster Projection",
                        "subtitle": "Sampled observations colored by cluster assignment",
                        "kind": "cluster_scatter",
                        "data": m["pca_points"],
                        "x_key": "pc1",
                        "y_keys": ["pc2"],
                    })
            elif task_type == "time_series":
                kpis.append({
                    "label": f"Best Forecaster ({best['label']})",
                    "value": f"RMSE {m['rmse']:.2f}",
                    "note": f"MAE {m['mae']:.2f} on chronological holdout",
                    "tone": "mint",
                })
                if m.get("forecast_series"):
                    charts.append({
                        "id": "ts_forecast",
                        "title": f"Actual vs. {best['label']} Forecast",
                        "subtitle": "Holdout evaluation + future horizon",
                        "kind": "forecast",
                        "data": m["forecast_series"],
                        "x_key": "date",
                        "y_keys": ["actual", "forecast"],
                    })
            elif task_type == "anomaly_detection":
                kpis.append({
                    "label": f"Anomalies ({best['label']})",
                    "value": f"{m['anomaly_count']:,}",
                    "note": f"{m['anomaly_rate']*100:.2f}% flagged outliers",
                    "tone": "rose",
                })
                if m.get("score_histogram"):
                    charts.append({
                        "id": "anomaly_scores",
                        "title": "Anomaly Score Distribution",
                        "subtitle": "Higher/extreme scores indicate stronger outlier behavior",
                        "kind": "bar",
                        "data": m["score_histogram"],
                        "x_key": "range",
                        "y_keys": ["count"],
                    })
    else:
        kpis.append({
            "label": "ML Readiness",
            "value": task_type.replace("_", " ").title(),
            "note": "Ready to train recommended models",
            "tone": "mint",
        })

    # Fallback numeric histogram if fewer than 2 charts so dashboard is always rich
    if len(charts) < 2 and profile["numeric_columns"]:
        for col_name in profile["numeric_columns"][:2]:
            col_prof = next((c for c in profile["columns"] if c["name"] == col_name), None)
            if col_prof and col_prof.get("histogram") and col_name != target_col:
                charts.append({
                    "id": f"hist_{col_name}",
                    "title": f"Distribution: {col_name}",
                    "subtitle": f"Mean {col_prof['stats']['mean']} · Median {col_prof['stats']['median']}",
                    "kind": "bar",
                    "data": col_prof["histogram"],
                    "x_key": "range",
                    "y_keys": ["count"],
                })
                if len(charts) >= 3:
                    break

    insights = generate_insights(profile, task_detection, latest_run)
    results_payload = (latest_run.get("results", {}) if latest_run else {}) or {}
    explainability = results_payload.get("explainability", {})
    residual_analysis = (best_model_summary or {}).get("metrics", {}).get("residual_analysis")
    score_explanation = _build_score_explanation(
        task_type, best_model_summary, results_payload.get("selection_basis")
    )

    return {
        "dataset_id": record_meta["dataset_id"],
        "name": record_meta["name"],
        "domain": domain,
        "task_type": task_type,
        "target_column": target_col,
        "datetime_column": dt_col,
        "active_run_id": latest_run.get("run_id") if latest_run else None,
        "run_created_at": latest_run.get("created_at") if latest_run else None,
        "kpis": kpis[:5],
        "charts": charts[:4],
        "correlations": profile.get("correlations", {}),
        "imbalance_summary": profile.get("imbalance_summary"),
        "constant_columns": profile.get("constant_columns", []),
        "high_cardinality_columns": profile.get("high_cardinality_columns", []),
        "trained": bool(latest_run and latest_run.get("status") == "completed"),
        "selected_model": latest_run.get("selected_model") if latest_run else None,
        "best_model": best_model_summary,
        "models": results_payload.get("models", []) if latest_run else [],
        "split_summary": latest_run.get("split_summary", {}) if latest_run else {},
        "feature_importance": feature_importance[:15],
        "feature_schema": latest_run.get("feature_schema", []) if latest_run else [],
        "explainability": explainability,
        "residual_analysis": residual_analysis,
        "score_explanation": score_explanation,
        "insights": insights,
        "recent_predictions": recent_predictions or [],
    }
