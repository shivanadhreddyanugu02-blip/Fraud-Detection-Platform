from pathlib import Path
import json
import random
import time
from datetime import datetime, timedelta

ROOT_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT_DIR / "data" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)

STREAM_FILE = RAW_DIR / "transactions_stream.jsonl"


def generate_transaction(index: int) -> dict:
    base_time = datetime.now() - timedelta(minutes=random.randint(0, 120))

    merchant_categories = [
        "grocery", "electronics", "travel", "gaming",
        "restaurant", "jewelry", "utility", "cash_withdrawal"
    ]
    payment_methods = ["credit_card", "debit_card", "bank_transfer", "wallet"]
    countries = ["US", "CA", "UK", "IN", "SG", "DE"]
    devices = ["mobile", "web", "atm", "pos"]

    amount = round(random.uniform(5, 3000), 2)
    transaction_count_24h = random.randint(1, 25)
    avg_amount_7d = round(random.uniform(20, 1200), 2)
    distance_from_home_km = round(random.uniform(0, 5000), 2)
    account_age_days = random.randint(10, 2500)
    failed_login_count_24h = random.randint(0, 8)
    is_international = random.choice([0, 1])
    is_high_risk_merchant = random.choice([0, 1])
    merchant_category = random.choice(merchant_categories)
    payment_method = random.choice(payment_methods)
    country = random.choice(countries)
    device_type = random.choice(devices)

    suspicious_score = 0
    if amount > 1800:
        suspicious_score += 1
    if transaction_count_24h > 10:
        suspicious_score += 1
    if distance_from_home_km > 1000:
        suspicious_score += 1
    if failed_login_count_24h >= 4:
        suspicious_score += 1
    if is_international == 1:
        suspicious_score += 1
    if is_high_risk_merchant == 1:
        suspicious_score += 1
    if merchant_category in {"gaming", "jewelry", "cash_withdrawal"}:
        suspicious_score += 1

    record = {
        "transaction_id": f"TXN-{100000 + index}",
        "customer_id": f"CUST-{1000 + random.randint(1, 250)}",
        "event_time": base_time.isoformat(),
        "amount": amount,
        "merchant_category": merchant_category,
        "payment_method": payment_method,
        "country": country,
        "device_type": device_type,
        "transaction_count_24h": transaction_count_24h,
        "avg_amount_7d": avg_amount_7d,
        "distance_from_home_km": distance_from_home_km,
        "account_age_days": account_age_days,
        "failed_login_count_24h": failed_login_count_24h,
        "is_international": is_international,
        "is_high_risk_merchant": is_high_risk_merchant,
        "synthetic_risk_hint": suspicious_score
    }
    return record


def push_transactions(total_messages: int = 50, sleep_seconds: float = 0.2) -> None:
    with STREAM_FILE.open("a", encoding="utf-8") as file:
        for i in range(total_messages):
            transaction = generate_transaction(i + 1)
            file.write(json.dumps(transaction) + "\n")
            print(f"Produced: {transaction['transaction_id']}")
            time.sleep(sleep_seconds)


if __name__ == "__main__":
    push_transactions()