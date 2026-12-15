
import re
from collections import Counter


def extract_tokens(text: str) -> list[str]:
    """Extract normalized word tokens."""

    return re.findall(r"\b[a-zA-Z0-9]+\b", text.lower())


def evaluate_grounding(
    prediction: str,
    context: str,
) -> dict:
    """Estimate lexical support of an answer from its context."""

    if not prediction or not prediction.strip():
        raise ValueError("Prediction cannot be empty.")

    if not context or not context.strip():
        raise ValueError("Context cannot be empty.")

    prediction_tokens = extract_tokens(prediction)
    context_tokens = extract_tokens(context)

    prediction_counts = Counter(prediction_tokens)
    context_counts = Counter(context_tokens)

    supported_counts = prediction_counts & context_counts
    supported_tokens = sum(supported_counts.values())

    total_tokens = len(prediction_tokens)

    support_ratio = supported_tokens / total_tokens

    unsupported_tokens = list(
        (prediction_counts - context_counts).elements()
    )

    return {
        "support_ratio": round(support_ratio, 4),
        "unsupported_token_count": len(unsupported_tokens),
        "total_answer_tokens": total_tokens,
        "unsupported_tokens": unsupported_tokens,
    }
