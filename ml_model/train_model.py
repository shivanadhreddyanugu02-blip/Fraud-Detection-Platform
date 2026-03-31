from pathlib import Path
import json
import random
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score, accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

ROOT_DIR = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT_DIR / "ml_model"
ARTIFACT_DIR = ROOT_DIR / "artifacts"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_FILE = MODEL_DIR / "model.pkl"
METRICS_FILE = ARTIFACT_DIR / "metrics.json"
TRAINING_DATA_FILE = ARTIFACT_DIR / "training_data.csv"


def generate_training_row(index: int) -> dict:
    merchant_category = random.choice([
        "grocery", "electronics", "travel", "gaming",
        "restaurant", "jewelry", "utility", "cash_withdrawal"
    ])
    payment_method = random.choice(["credit_card", "debit_card", "bank_transfer", "wallet"])
    country = random.choice(["US", "CA", "UK", "IN", "SG", "DE"])
    device_type = random.choice(["mobile", "web", "atm", "pos"])
    account_age_bucket = random.choice(["new", "mid", "mature"])

    amount = round(random.uniform(5, 3500), 2)
    transaction_count_24h = random.randint(1, 30)
    avg_amount_7d = round(random.uniform(20, 1500), 2)
    distance_from_home_km = round(random.uniform(0, 6000), 2)
    account_age_days = random.randint(5, 2500)
    failed_login_count_24h = random.randint(0, 8)
    is_international = random.choice([0, 1])
    is_high_risk_merchant = random.choice([0, 1])
    event_hour = random.randint(0, 23)
    is_night_transaction = 1 if event_hour < 6 or event_hour >= 22 else 0
    amount_to_avg_ratio = round(amount / avg_amount_7d, 4) if avg_amount_7d else 0.0
    transaction_velocity_score = round(transaction_count_24h / 24.0, 4)
    login_risk_flag = 1 if failed_login_count_24h >= 3 else 0
    distance_risk_flag = 1 if distance_from_home_km > 500 else 0
    amount_risk_flag = 1 if amount > 1500 else 0

    risk_points = 0
    if amount > 1800:
        risk_points += 2
    if transaction_count_24h > 10:
        risk_points += 1
    if distance_from_home_km > 1000:
        risk_points += 1
    if failed_login_count_24h >= 4:
        risk_points += 1
    if is_international == 1:
        risk_points += 1
    if is_high_risk_merchant == 1:
        risk_points += 1
    if merchant_category in {"gaming", "jewelry", "cash_withdrawal"}:
        risk_points += 1
    if amount_to_avg_ratio > 3:
        risk_points += 1
    if is_night_transaction == 1:
        risk_points += 1
    if account_age_bucket == "new":
        risk_points += 1

    is_fraud = 1 if risk_points >= 5 else 0

    return {
        "amount": amount,
        "transaction_count_24h": transaction_count_24h,
        "avg_amount_7d": avg_amount_7d,
        "distance_from_home_km": distance_from_home_km,
        "account_age_days": account_age_days,
        "failed_login_count_24h": failed_login_count_24h,
        "is_international": is_international,
        "is_high_risk_merchant": is_high_risk_merchant,
        "event_hour": event_hour,
        "is_night_transaction": is_night_transaction,
        "amount_to_avg_ratio": amount_to_avg_ratio,
        "transaction_velocity_score": transaction_velocity_score,
        "login_risk_flag": login_risk_flag,
        "distance_risk_flag": distance_risk_flag,
        "amount_risk_flag": amount_risk_flag,
        "merchant_category": merchant_category,
        "payment_method": payment_method,
        "country": country,
        "device_type": device_type,
        "account_age_bucket": account_age_bucket,
        "is_fraud": is_fraud
    }


def build_training_data(total_rows: int = 3000) -> pd.DataFrame:
    rows = [generate_training_row(i) for i in range(total_rows)]
    dataframe = pd.DataFrame(rows)
    dataframe.to_csv(TRAINING_DATA_FILE, index=False)
    return dataframe


def train_model() -> dict:
    dataframe = build_training_data()

    target_column = "is_fraud"
    categorical_columns = [
        "merchant_category", "payment_method", "country",
        "device_type", "account_age_bucket"
    ]
    numeric_columns = [
        "amount", "transaction_count_24h", "avg_amount_7d",
        "distance_from_home_km", "account_age_days",
        "failed_login_count_24h", "is_international",
        "is_high_risk_merchant", "event_hour",
        "is_night_transaction", "amount_to_avg_ratio",
        "transaction_velocity_score", "login_risk_flag",
        "distance_risk_flag", "amount_risk_flag"
    ]

    X = dataframe[categorical_columns + numeric_columns]
    y = dataframe[target_column]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical_columns),
            ("numeric", "passthrough", numeric_columns)
        ]
    )

    model = RandomForestClassifier(
        n_estimators=150,
        max_depth=10,
        min_samples_split=4,
        random_state=42
    )

    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("model", model)
    ])

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)
    probabilities = pipeline.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": round(float(accuracy_score(y_test, predictions)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, probabilities)), 4),
        "classification_report": classification_report(y_test, predictions, output_dict=True)
    }

    joblib.dump(pipeline, MODEL_FILE)

    with METRICS_FILE.open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)

    return metrics


if __name__ == "__main__":
    training_metrics = train_model()
    print(json.dumps(training_metrics, indent=2))
    print(f"Model saved to {MODEL_FILE}")