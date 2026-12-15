import re
from collections import Counter


def normalize_text(text):
    text = text.lower().strip()
    text = re.sub(r"[^\w\s]", "", text)
    return " ".join(text.split())


def exact_match(prediction, reference):
    return float(
        normalize_text(prediction) == normalize_text(reference)
    )


def token_f1(prediction, reference):
    pred_tokens = normalize_text(prediction).split()
    ref_tokens = normalize_text(reference).split()

    if not pred_tokens or not ref_tokens:
        return 0.0

    common = Counter(pred_tokens) & Counter(ref_tokens)
    overlap = sum(common.values())

    if overlap == 0:
        return 0.0

    precision = overlap / len(pred_tokens)
    recall = overlap / len(ref_tokens)

    return 2 * precision * recall / (precision + recall)


def calculate_metrics(prediction, reference):
    return {
        "exact_match": exact_match(prediction, reference),
        "token_f1": round(token_f1(prediction, reference), 4)
    }
