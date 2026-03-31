from pathlib import Path
import math
import re
from collections import Counter

ROOT_DIR = Path(__file__).resolve().parents[1]
KB_DIR = ROOT_DIR / "llm_module" / "knowledge_base"
KB_DIR.mkdir(parents=True, exist_ok=True)

KB_FILE = KB_DIR / "fraud_rules.txt"

DEFAULT_KNOWLEDGE = """
Fraud investigation guidance:
High-value transactions that are significantly above a customer's historical average should be reviewed.
Transactions performed late at night may indicate elevated risk when combined with other unusual signals.
Multiple failed login attempts before a transaction can suggest account takeover behavior.
International transactions can be valid, but they are higher risk when paired with device changes or unusual distance.
High-risk merchant categories such as gaming, jewelry, and cash withdrawal should receive closer review.
High transaction velocity within 24 hours may indicate card testing or rapid fraud activity.
Long distance from the customer's usual location can be suspicious, especially for card-present transactions.
Newer accounts usually require additional monitoring because their historical behavior is limited.
""".strip()


if not KB_FILE.exists():
    KB_FILE.write_text(DEFAULT_KNOWLEDGE, encoding="utf-8")


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-zA-Z_]+", text.lower())


def cosine_similarity(left_counter: Counter, right_counter: Counter) -> float:
    all_keys = set(left_counter.keys()) | set(right_counter.keys())
    dot_product = sum(left_counter[key] * right_counter[key] for key in all_keys)
    left_norm = math.sqrt(sum(value * value for value in left_counter.values()))
    right_norm = math.sqrt(sum(value * value for value in right_counter.values()))

    if left_norm == 0 or right_norm == 0:
        return 0.0
    return dot_product / (left_norm * right_norm)


def load_documents() -> list[str]:
    content = KB_FILE.read_text(encoding="utf-8")
    documents = [line.strip() for line in content.splitlines() if line.strip()]
    return documents


def retrieve_context(query: str, top_k: int = 2) -> list[str]:
    documents = load_documents()
    query_vector = Counter(tokenize(query))

    scored_documents = []
    for document in documents:
        document_vector = Counter(tokenize(document))
        score = cosine_similarity(query_vector, document_vector)
        scored_documents.append((score, document))

    scored_documents.sort(key=lambda item: item[0], reverse=True)
    return [document for score, document in scored_documents[:top_k] if score > 0]


if __name__ == "__main__":
    test_query = "high amount international night login attempts"
    print(retrieve_context(test_query))