from pathlib import Path
import joblib
import pandas as pd
import sys

ROOT_DIR = Path(__file__).resolve().parents[1]
MODEL_FILE = ROOT_DIR / "ml_model" / "model.pkl"

if not MODEL_FILE.exists():
    sys.path.append(str(ROOT_DIR))
    from ml_model.train_model import train_model
    train_model()

MODEL = joblib.load(MODEL_FILE)


def score_transaction(model_input: dict) -> dict:
    input_frame = pd.DataFrame([model_input])
    fraud_probability = float(MODEL.predict_proba(input_frame)[0][1])
    prediction_label = "fraud" if fraud_probability >= 0.50 else "normal"

    return {
        "fraud_probability": round(fraud_probability, 4),
        "prediction_label": prediction_label
    }


if __name__ == "__main__":
    sample_record = {
        "amount": 2200.0,
        "transaction_count_24h": 14,
        "avg_amount_7d": 300.0,
        "distance_from_home_km": 1500.0,
        "account_age_days": 45,
        "failed_login_count_24h": 5,
        "is_international": 1,
        "is_high_risk_merchant": 1,
        "event_hour": 1,
        "is_night_transaction": 1,
        "amount_to_avg_ratio": 7.33,
        "transaction_velocity_score": 0.5833,
        "login_risk_flag": 1,
        "distance_risk_flag": 1,
        "amount_risk_flag": 1,
        "merchant_category": "gaming",
        "payment_method": "wallet",
        "country": "SG",
        "device_type": "web",
        "account_age_bucket": "new"
    }

    print(score_transaction(sample_record))