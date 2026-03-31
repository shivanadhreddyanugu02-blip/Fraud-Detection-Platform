from pathlib import Path
import json
from datetime import datetime

ROOT_DIR = Path(__file__).resolve().parents[1]
TRACKING_DIR = ROOT_DIR / "artifacts" / "tracking"
TRACKING_DIR.mkdir(parents=True, exist_ok=True)


def log_run(run_name: str, params: dict, metrics: dict) -> Path:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_file = TRACKING_DIR / f"{timestamp}_{run_name}.json"

    payload = {
        "run_name": run_name,
        "logged_at": datetime.now().isoformat(),
        "params": params,
        "metrics": metrics
    }

    with run_file.open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2)

    return run_file


if __name__ == "__main__":
    file_path = log_run(
        run_name="demo_training_run",
        params={"model": "RandomForestClassifier", "rows": 3000},
        metrics={"accuracy": 0.94, "roc_auc": 0.97}
    )
    print(f"Tracking file written to {file_path}")