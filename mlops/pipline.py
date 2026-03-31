from pathlib import Path
import json
import sys

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ml_model.train_model import train_model
from data_processing.spark_pipeline import run_batch_pipeline
from mlops.mlflow_tracking import log_run

ARTIFACT_DIR = ROOT_DIR / "artifacts"
ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)


def run_end_to_end_pipeline() -> dict:
    training_metrics = train_model()
    scored_frame = run_batch_pipeline()

    summary = {
        "total_transactions_scored": int(len(scored_frame)),
        "fraud_predictions": int((scored_frame["prediction_label"] == "fraud").sum()),
        "normal_predictions": int((scored_frame["prediction_label"] == "normal").sum()),
        "average_fraud_probability": round(float(scored_frame["fraud_probability"].mean()), 4)
    }

    tracking_file = log_run(
        run_name="full_pipeline_run",
        params={"mode": "batch", "model_type": "random_forest"},
        metrics={
            "training_accuracy": training_metrics["accuracy"],
            "training_roc_auc": training_metrics["roc_auc"],
            **summary
        }
    )

    pipeline_summary = {
        "training_metrics": training_metrics,
        "batch_summary": summary,
        "tracking_file": str(tracking_file)
    }

    summary_file = ARTIFACT_DIR / "pipeline_summary.json"
    with summary_file.open("w", encoding="utf-8") as file:
        json.dump(pipeline_summary, file, indent=2)

    return pipeline_summary


if __name__ == "__main__":
    result = run_end_to_end_pipeline()
    print(json.dumps(result, indent=2))