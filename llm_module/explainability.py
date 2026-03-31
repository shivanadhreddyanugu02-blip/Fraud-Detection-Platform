from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT_DIR))

from llm_module.rag_pipeline import retrieve_context


def build_risk_reasons(transaction: dict) -> list[str]:
    reasons = []

    if transaction["amount"] > 1500:
        reasons.append("the transaction amount is unusually high")
    if transaction["amount_to_avg_ratio"] > 3:
        reasons.append("the amount is much higher than the recent customer average")
    if transaction["transaction_count_24h"] > 10:
        reasons.append("the customer shows high transaction velocity in the last 24 hours")
    if transaction["failed_login_count_24h"] >= 3:
        reasons.append("there were multiple failed logins before the transaction")
    if transaction["is_international"] == 1:
        reasons.append("the payment is marked as international")
    if transaction["is_high_risk_merchant"] == 1:
        reasons.append("the merchant is tagged as high risk")
    if transaction["distance_from_home_km"] > 500:
        reasons.append("the transaction happened far from the expected home location")
    if transaction["is_night_transaction"] == 1:
        reasons.append("the transaction happened during late-night hours")
    if transaction["account_age_bucket"] == "new":
        reasons.append("the account is relatively new with limited historical behavior")
    if transaction["merchant_category"] in {"gaming", "jewelry", "cash_withdrawal"}:
        reasons.append(f"the merchant category '{transaction['merchant_category']}' is more sensitive for fraud review")

    return reasons


def build_explanation(transaction: dict, prediction: dict) -> str:
    reasons = build_risk_reasons(transaction)

    query = " ".join([
        transaction["merchant_category"],
        "international" if transaction["is_international"] else "domestic",
        "night" if transaction["is_night_transaction"] else "day",
        "failed_login" if transaction["failed_login_count_24h"] >= 3 else "normal_login",
        "high_amount" if transaction["amount"] > 1500 else "regular_amount",
        "high_velocity" if transaction["transaction_count_24h"] > 10 else "regular_velocity"
    ])

    retrieved_context = retrieve_context(query)

    label_text = "flagged as fraud" if prediction["prediction_label"] == "fraud" else "classified as normal"

    explanation_parts = [
        f"This transaction was {label_text} with a probability score of {prediction['fraud_probability']:.2f}."
    ]

    if reasons:
        explanation_parts.append("Key risk drivers include " + ", ".join(reasons) + ".")

    if retrieved_context:
        explanation_parts.append("Relevant policy context: " + " ".join(retrieved_context))

    return " ".join(explanation_parts)


if __name__ == "__main__":
    sample_transaction = {
        "amount": 2200.0,
        "amount_to_avg_ratio": 5.3,
        "transaction_count_24h": 14,
        "failed_login_count_24h": 5,
        "is_international": 1,
        "is_high_risk_merchant": 1,
        "distance_from_home_km": 1500,
        "is_night_transaction": 1,
        "account_age_bucket": "new",
        "merchant_category": "gaming"
    }

    sample_prediction = {
        "fraud_probability": 0.91,
        "prediction_label": "fraud"
    }

    print(build_explanation(sample_transaction, sample_prediction))