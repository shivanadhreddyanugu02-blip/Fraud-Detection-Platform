from datetime import datetime


def safe_divide(first_value: float, second_value: float) -> float:
    if second_value == 0:
        return 0.0
    return first_value / second_value


def enrich_transaction(transaction: dict) -> dict:
    event_time = datetime.fromisoformat(transaction["event_time"])

    amount = float(transaction["amount"])
    avg_amount_7d = float(transaction["avg_amount_7d"])
    account_age_days = int(transaction["account_age_days"])
    transaction_count_24h = int(transaction["transaction_count_24h"])
    failed_login_count_24h = int(transaction["failed_login_count_24h"])
    distance_from_home_km = float(transaction["distance_from_home_km"])

    transaction["event_hour"] = event_time.hour
    transaction["is_night_transaction"] = 1 if event_time.hour < 6 or event_time.hour >= 22 else 0
    transaction["amount_to_avg_ratio"] = round(safe_divide(amount, avg_amount_7d), 4)
    transaction["transaction_velocity_score"] = round(transaction_count_24h / 24.0, 4)
    transaction["account_age_bucket"] = (
        "new" if account_age_days < 90 else
        "mid" if account_age_days < 365 else
        "mature"
    )
    transaction["login_risk_flag"] = 1 if failed_login_count_24h >= 3 else 0
    transaction["distance_risk_flag"] = 1 if distance_from_home_km > 500 else 0
    transaction["amount_risk_flag"] = 1 if amount > 1500 else 0

    return transaction


def prepare_features_for_model(transaction: dict) -> dict:
    return {
        "amount": float(transaction["amount"]),
        "transaction_count_24h": int(transaction["transaction_count_24h"]),
        "avg_amount_7d": float(transaction["avg_amount_7d"]),
        "distance_from_home_km": float(transaction["distance_from_home_km"]),
        "account_age_days": int(transaction["account_age_days"]),
        "failed_login_count_24h": int(transaction["failed_login_count_24h"]),
        "is_international": int(transaction["is_international"]),
        "is_high_risk_merchant": int(transaction["is_high_risk_merchant"]),
        "event_hour": int(transaction["event_hour"]),
        "is_night_transaction": int(transaction["is_night_transaction"]),
        "amount_to_avg_ratio": float(transaction["amount_to_avg_ratio"]),
        "transaction_velocity_score": float(transaction["transaction_velocity_score"]),
        "login_risk_flag": int(transaction["login_risk_flag"]),
        "distance_risk_flag": int(transaction["distance_risk_flag"]),
        "amount_risk_flag": int(transaction["amount_risk_flag"]),
        "merchant_category": transaction["merchant_category"],
        "payment_method": transaction["payment_method"],
        "country": transaction["country"],
        "device_type": transaction["device_type"],
        "account_age_bucket": transaction["account_age_bucket"]
    }