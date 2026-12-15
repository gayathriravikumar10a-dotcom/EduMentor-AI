
from rouge_score import rouge_scorer


def evaluate_summarization(
    prediction: str,
    reference: str,
) -> dict:
    """Evaluate a generated summary using ROUGE metrics."""

    if not prediction or not prediction.strip():
        raise ValueError("Prediction cannot be empty.")

    if not reference or not reference.strip():
        raise ValueError("Reference summary cannot be empty.")

    scorer = rouge_scorer.RougeScorer(
        ["rouge1", "rouge2", "rougeL"],
        use_stemmer=True,
    )

    scores = scorer.score(reference, prediction)

    return {
        "rouge1": round(scores["rouge1"].fmeasure, 4),
        "rouge2": round(scores["rouge2"].fmeasure, 4),
        "rougeL": round(scores["rougeL"].fmeasure, 4),
    }

