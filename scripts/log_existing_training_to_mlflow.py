import json
from pathlib import Path

import mlflow
import yaml

config = yaml.safe_load(Path("configs/config.yaml").read_text())
report_path = Path("data/monitoring/training_report.json")

if not report_path.exists():
    raise SystemExit("Training report not found; refusing to create a dummy run.")

report = json.loads(report_path.read_text())
tracking_uri = config["mlflow"]["tracking_uri"]

mlflow.set_tracking_uri(tracking_uri)
mlflow.set_experiment(config["mlflow"]["experiment"])

with mlflow.start_run(run_name="historical-walk-forward-backfill"):
    mlflow.set_tags(
        {
            "run_type": "historical_backfill",
            "source": "existing_training_report.json",
            "promotion_status": str(report["gate"]["promote"]),
            "data_provenance": "existing_aeroai_training_report",
        }
    )

    mlflow.log_params(
        {
            "n_folds": report["n_folds"],
            "n_rows": report["n_rows"],
            "historical": True,
        }
    )

    for name, result in report["results"].items():
        for metric in ("rmse", "mae", "r2", "skill_vs_persistence"):
            value = result.get(metric)
            if value is not None:
                mlflow.log_metric(f"{name}_{metric}", float(value))

    mlflow.log_metric("promotion_gate_passed", int(report["gate"]["promote"]))
    mlflow.log_metric("promotion_skill", float(report["gate"]["skill"]))
    mlflow.log_metric("promotion_folds_won", float(report["gate"]["folds_won_pct"]))
    mlflow.log_dict(report, "historical_training_report.json")

print("Historical training report logged successfully.")
print("Tracking URI:", tracking_uri)
