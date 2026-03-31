from pathlib import Path
import json
import pandas as pd
import sys

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT_DIR))

from data_processing.feature_engineering import enrich_transaction, prepare_features_for_model
from ml_model.predict import score_transaction

RAW_DIR = ROOT_DIR / "data" / "raw"
PROCESSED_DIR = ROOT_DIR / "data" / "processed"

RAW_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

BATCH_INPUT_FILE = RAW_DIR / "transactions_stream.jsonl"
BATCH_OUTPUT_FILE = PROCESSED_DIR / "batch_scored_transactions.csv"


def run_batch_pipeline() -> pd.DataFrame:
    if not BATCH_INPUT_FILE.exists():
        raise FileNotFoundError("No input file found. Run kafka_producer.py first.")

    records = []
    with BATCH_INPUT_FILE.open("r", encoding="utf-8") as file:
        for line in file:
            transaction = json.loads(line.strip())
            enriched_transaction = enrich_transaction(transaction)
            model_input = prepare_features_for_model(enriched_transaction)
            prediction = score_transaction(model_input)

            output_row = {
                **enriched_transaction,
                "fraud_probability": prediction["fraud_probability"],
                "prediction_label": prediction["prediction_label"]
            }
            records.append(output_row)

    dataframe = pd.DataFrame(records)
    dataframe.to_csv(BATCH_OUTPUT_FILE, index=False)
    return dataframe


if __name__ == "__main__":
    dataframe = run_batch_pipeline()
    print(dataframe.head())
    print(f"Saved batch results to {BATCH_OUTPUT_FILE}")