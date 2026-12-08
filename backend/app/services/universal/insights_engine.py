from typing import Any


def generate_insights(
    profile: dict[str, Any],
    task_detection: dict[str, Any],
    latest_run: dict[str, Any] | None = None,
) -> dict[str, Any]:
    patterns: list[str] = []
    distributions: list[str] = []
    relationships: list[str] = []
    model_notes: list[str] = []
    limitations: list[str] = []

    row_count = profile["row_count"]
    col_count = profile["column_count"]
    dup_rows = profile["duplicate_rows"]
    miss_pct = profile["missing_cell_pct"]

    patterns.append(
        f"Dataset contains {row_count:,} rows and {col_count} columns "
        f"({len(profile['numeric_columns'])} numeric, {len(profile['categorical_columns'])} categorical, "
        f"{len(profile['boolean_columns'])} boolean, {len(profile['datetime_columns'])} datetime)."
    )
    if dup_rows > 0:
        patterns.append(
            f"Detected {dup_rows:,} exact duplicate rows ({profile['duplicate_pct']}% of dataset)."
        )
    if miss_pct > 0:
        high_miss = [c for c in profile["columns"] if c["missing_pct"] >= 10.0]
        if high_miss:
            top_miss = ", ".join(f"{c['name']} ({c['missing_pct']}%)" for c in high_miss[:4])
            patterns.append(f"Elevated missingness observed in: {top_miss}. Imputation is applied during preprocessing.")
        else:
            patterns.append(f"Overall cell missingness is low ({miss_pct}%).")
    else:
        patterns.append("Zero missing cells were observed across all columns.")

    if profile["identifier_candidates"]:
        patterns.append(
            f"Potential identifier/high-cardinality columns excluded by default to prevent leakage: "
            f"{', '.join(profile['identifier_candidates'][:5])}."
        )

    # Distributions (skewness & IQR outliers & dominance)
    for col in profile["columns"]:
        stats = col.get("stats")
        if col["inferred_role"] == "numeric" and stats:
            skew = stats.get("skewness") or 0.0
            if abs(skew) >= 1.5:
                direction = "right-skewed" if skew > 0 else "left-skewed"
                distributions.append(
                    f"'{col['name']}' is strongly {direction} (skewness = {skew:.2f}, range {stats['min']} to {stats['max']})."
                )
            if col.get("outliers_iqr_pct", 0.0) >= 5.0:
                distributions.append(
                    f"'{col['name']}' has {col['outliers_iqr_count']:,} IQR outliers ({col['outliers_iqr_pct']}% of non-null values)."
                )
        elif col["inferred_role"] in {"categorical", "boolean"} and col.get("top_values"):
            top = col["top_values"][0]
            if top["share"] >= 0.75:
                distributions.append(
                    f"'{col['name']}' is dominated by '{top['value']}' ({top['share']*100:.1f}% of non-null rows)."
                )
    if not distributions:
        distributions.append("No extreme numeric skewness (|skew| >= 1.5) or heavy category dominance (>= 75%) was flagged.")

    # Feature relationships
    strong_pairs = profile.get("correlations", {}).get("strong_pairs", [])
    for pair in strong_pairs[:5]:
        direction = "positive" if pair["correlation"] > 0 else "negative"
        relationships.append(
            f"'{pair['feature_a']}' and '{pair['feature_b']}' show a {direction} linear correlation (r = {pair['correlation']:.2f})."
        )
    if not relationships:
        relationships.append("No linear Pearson correlations with |r| >= 0.25 were detected among numeric features.")

    # Model performance notes
    if latest_run and latest_run.get("status") == "completed":
        task = latest_run["task_type"]
        selected = latest_run.get("selected_model")
        results = latest_run.get("results", {})
        models_list = results.get("models", [])
        best = next((m for m in models_list if m["name"] == selected), None)
        if best:
            m = best["metrics"]
            if task == "classification":
                model_notes.append(
                    f"Best classifier '{best['label']}' achieved test F1 = {m['f1_score']:.3f}, "
                    f"Accuracy = {m['accuracy']:.3f}, and ROC-AUC = {m.get('roc_auc', 0):.3f}."
                )
            elif task == "regression":
                model_notes.append(
                    f"Best regressor '{best['label']}' achieved test R² = {m['r2']:.3f}, "
                    f"RMSE = {m['rmse']:.3f}, and MAE = {m['mae']:.3f}."
                )
            elif task == "clustering":
                model_notes.append(
                    f"Best clustering '{best['label']}' achieved Silhouette Score = {m['silhouette_score']:.3f} "
                    f"across {m['n_clusters']} clusters."
                )
            elif task == "time_series":
                model_notes.append(
                    f"Best forecaster '{best['label']}' achieved holdout RMSE = {m['rmse']:.3f} and MAE = {m['mae']:.3f}."
                )
            elif task == "anomaly_detection":
                extra = f", Precision = {m['precision']:.3f}, Recall = {m['recall']:.3f}" if "precision" in m else ""
                model_notes.append(
                    f"Active detector '{best['label']}' flagged {m['anomaly_count']:,} anomalies "
                    f"({m['anomaly_rate']*100:.2f}%){extra}."
                )
    else:
        suggested = task_detection.get("suggested_task")
        model_notes.append(
            f"No models trained yet on this dataset. Suggested starting task: {suggested or 'manual selection required'}."
        )

    # Grounded limitations
    if row_count < 200:
        limitations.append(
            f"Small sample size ({row_count} rows): holdout metrics may exhibit high variance."
        )
    limitations.append(
        "Correlations, feature importances, and predictions describe statistical patterns in the uploaded data and do not prove causality."
    )
    if task_detection.get("requires_user_confirmation"):
        limitations.append(
            "Multiple ML tasks or target candidates are viable; verify the target and excluded columns before relying on trained metrics."
        )

    return {
        "patterns": patterns[:5],
        "distributions": distributions[:5],
        "relationships": relationships[:5],
        "model_performance": model_notes[:4],
        "limitations": limitations[:4],
    }
