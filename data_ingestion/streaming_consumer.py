from pathlib import Path
import json
import sqlite3
import sys
import time

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT_DIR))

from data_processing.feature_engineering import prepare_features_for_model, enrich_transaction
from ml_model.predict import score_transaction
from llm_module.explainability import build_explanation

RAW_DIR = ROOT_DIR / "data" / "raw"
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
STATE_DIR = ROOT_DIR / "data" / "state"

RAW_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
STATE_DIR.mkdir(parents=True, exist_ok=True)

STREAM_FILE = RAW_DIR / "transactions_stream.jsonl"
OUTPUT_FILE = PROCESSED_DIR / "scored_transactions.jsonl"
CHECKPOINT_FILE = STATE_DIR / "consumer_checkpoint.txt"
DB_FILE = PROCESSED_DIR / "fraud_monitor.db"


def get_last_processed_line() -> int:
    if not CHECKPOINT_FILE.exists():
        return 0
    content = CHECKPOINT_FILE.read_text(encoding="utf-8").strip()
    return int(content) if content else 0


def update_last_processed_line(line_number: int) -> None:
    CHECKPOINT_FILE.write_text(str(line_number), encoding="utf-8")


def init_db() -> None:
    connection = sqlite3.connect(DB_FILE)
    cursor = connection.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS scored_transactions (
            transaction_id TEXT PRIMARY KEY,
            customer_id TEXT,
            event_time TEXT,
            amount REAL,
            fraud_probability REAL,
            prediction_label TEXT,
            explanation TEXT,
            payload TEXT
        )
    """)
    connection.commit()
    connection.close()


def save_to_db(scored_record: dict) -> None:
    connection = sqlite3.connect(DB_FILE)
    cursor = connection.cursor()
    cursor.execute("""
        INSERT OR REPLACE INTO scored_transactions (
            transaction_id, customer_id, event_time, amount,
            fraud_probability, prediction_label, explanation, payload
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        scored_record["transaction_id"],
        scored_record["customer_id"],
        scored_record["event_time"],
        scored_record["amount"],
        scored_record["fraud_probability"],
        scored_record["prediction_label"],
        scored_record["explanation"],
        json.dumps(scored_record)
    ))
    connection.commit()
    connection.close()


def consume_once() -> int:
    init_db()

    if not STREAM_FILE.exists():
        print("No stream file found yet.")
        return 0

    last_processed = get_last_processed_line()

    with STREAM_FILE.open("r", encoding="utf-8") as input_file:
        all_lines = input_file.readlines()

    new_lines = all_lines[last_processed:]
    if not new_lines:
        print("No new messages to process.")
        return 0

    processed_count = 0

    with OUTPUT_FILE.open("a", encoding="utf-8") as output_file:
        for offset, line in enumerate(new_lines, start=1):
            raw_transaction = json.loads(line.strip())

            enriched_transaction = enrich_transaction(raw_transaction)
            model_input = prepare_features_for_model(enriched_transaction)

            prediction = score_transaction(model_input)
            explanation = build_explanation(enriched_transaction, prediction)

            scored_record = {
                **enriched_transaction,
                "fraud_probability": prediction["fraud_probability"],
                "prediction_label": prediction["prediction_label"],
                "explanation": explanation
            }

            output_file.write(json.dumps(scored_record) + "\n")
            save_to_db(scored_record)
            processed_count += 1

            print(
                f"Processed: {scored_record['transaction_id']} | "
                f"Risk={scored_record['fraud_probability']:.4f} | "
                f"Label={scored_record['prediction_label']}"
            )

    update_last_processed_line(last_processed + processed_count)
    return processed_count


if __name__ == "__main__":
    while True:
        count = consume_once()
        if count == 0:
            time.sleep(2)
        else:
            time.sleep(1)