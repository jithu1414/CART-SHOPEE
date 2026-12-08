import json
from pathlib import Path

from app.services.data import dataset_columns, eda_charts, eda_summary, feature_analytics


if __name__ == "__main__":
    report = {
        "dataset": eda_summary(),
        "columns": dataset_columns(),
        "charts": eda_charts(),
        "features": feature_analytics(),
    }
    destination = Path(__file__).resolve().parents[2] / "reports" / "eda_summary.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"EDA report written to {destination}")

