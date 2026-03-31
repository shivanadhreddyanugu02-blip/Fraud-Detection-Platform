from pathlib import Path
import json
import sqlite3
import sys

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT_DIR))

from data_processing.feature_engineering import enrich_transaction, prepare_features_for_model
from ml_model.predict import score_transaction
from llm_module.explainability import build_explanation

PROCESSED_DIR = ROOT_DIR / "data" / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

DB_FILE = PROCESSED_DIR / "fraud_monitor.db"

app = FastAPI(title="Fraud Detection Platform API", version="1.0.0")


class TransactionRequest(BaseModel):
    transaction_id: str
    customer_id: str
    event_time: str
    amount: float
    merchant_category: str
    payment_method: str
    country: str
    device_type: str
    transaction_count_24h: int
    avg_amount_7d: float
    distance_from_home_km: float
    account_age_days: int
    failed_login_count_24h: int
    is_international: int
    is_high_risk_merchant: int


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


def save_result(result: dict) -> None:
    connection = sqlite3.connect(DB_FILE)
    cursor = connection.cursor()
    cursor.execute("""
        INSERT OR REPLACE INTO scored_transactions (
            transaction_id, customer_id, event_time, amount,
            fraud_probability, prediction_label, explanation, payload
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        result["transaction_id"],
        result["customer_id"],
        result["event_time"],
        result["amount"],
        result["fraud_probability"],
        result["prediction_label"],
        result["explanation"],
        json.dumps(result)
    ))
    connection.commit()
    connection.close()


@app.on_event("startup")
def startup_event():
    init_db()


@app.get("/")
def home():
    return {"message": "Fraud Detection Platform API is running"}


@app.post("/score")
def score(request: TransactionRequest):
    transaction = request.model_dump()
    enriched_transaction = enrich_transaction(transaction)
    model_input = prepare_features_for_model(enriched_transaction)
    prediction = score_transaction(model_input)
    explanation = build_explanation(enriched_transaction, prediction)

    result = {
        **enriched_transaction,
        "fraud_probability": prediction["fraud_probability"],
        "prediction_label": prediction["prediction_label"],
        "explanation": explanation
    }

    save_result(result)
    return result


@app.get("/transactions/{transaction_id}")
def get_transaction(transaction_id: str):
    connection = sqlite3.connect(DB_FILE)
    cursor = connection.cursor()
    cursor.execute(
        "SELECT payload FROM scored_transactions WHERE transaction_id = ?",
        (transaction_id,)
    )
    row = cursor.fetchone()
    connection.close()

    if not row:
        raise HTTPException(status_code=404, detail="Transaction not found")

    return json.loads(row[0])


@app.get("/summary")
def get_summary():
    connection = sqlite3.connect(DB_FILE)
    cursor = connection.cursor()

    cursor.execute("SELECT COUNT(*) FROM scored_transactions")
    total_transactions = cursor.fetchone()[0]

    cursor.execute("SELECT COUNT(*) FROM scored_transactions WHERE prediction_label = 'fraud'")
    fraud_count = cursor.fetchone()[0]

    cursor.execute("SELECT AVG(fraud_probability) FROM scored_transactions")
    average_probability = cursor.fetchone()[0] or 0

    connection.close()

    return {
        "total_transactions": total_transactions,
        "fraud_count": fraud_count,
        "normal_count": total_transactions - fraud_count,
        "average_fraud_probability": round(float(average_probability), 4)
    }