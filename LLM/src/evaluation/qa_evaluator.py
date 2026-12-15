
import re
from collections import Counter


def normalize_text(text: str) -> str:
    """Normalize text for basic answer comparison."""

    text = text.lower()
    text = re.sub(r"[^\w\s]", "", text)
    return " ".join(text.split())


def exact_match_score(
    prediction: str,
    reference: str,
) -> float:
    """Calculate exact match after normalization."""

    return float(
        normalize_text(prediction) == normalize_text(reference)
    )


def token_f1_score(
    prediction: str,
    reference: str,
) -> float:
    """Calculate token-level F1 overlap."""

    prediction_tokens = normalize_text(prediction).split()
    reference_tokens = normalize_text(reference).split()

    if not prediction_tokens or not reference_tokens:
        return 0.0

    common = Counter(prediction_tokens) & Counter(reference_tokens)
    overlap = sum(common.values())

    if overlap == 0:
        return 0.0

    precision = overlap / len(prediction_tokens)
    recall = overlap / len(reference_tokens)

    return 2 * precision * recall / (precision + recall)


def evaluate_qa_response(
    prediction: str,
    reference: str,
    answerable: bool,
) -> dict:
    """Evaluate a question-answering response."""

    prediction_normalized = normalize_text(prediction)
    reference_normalized = normalize_text(reference)

    if not answerable:
        is_refusal = (
            prediction_normalized == "insufficient information"
        )

        return {
            "exact_match": float(is_refusal),
            "token_f1": float(is_refusal),
            "correct_refusal": is_refusal,
            "answerable": False,
        }

    return {
        "exact_match": exact_match_score(
            prediction,
            reference,
        ),
        "token_f1": token_f1_score(
            prediction,
            reference,
        ),
        "correct_refusal": None,
        "answerable": True,
    }
