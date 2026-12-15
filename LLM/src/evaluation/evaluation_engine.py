
from src.evaluation.qa_evaluator import evaluate_qa_response
from src.evaluation.summarization_evaluator import (
    evaluate_summarization,
)
from src.evaluation.semantic_evaluator import (
    calculate_semantic_similarity,
)
from src.evaluation.grounding_evaluator import evaluate_grounding


def evaluate_response(
    task: str,
    prediction: str,
    reference: str,
    context: str = "",
    answerable: bool = True,
) -> dict:
    """Run task-specific and shared evaluation metrics."""

    if task not in {"qa", "summarization"}:
        raise ValueError(f"Unsupported task: {task}")

    if not prediction or not prediction.strip():
        raise ValueError("Prediction cannot be empty.")

    if not reference or not reference.strip():
        raise ValueError("Reference cannot be empty.")

    metrics = {
        "task": task,
        "prediction": prediction,
    }

    metrics["semantic_similarity"] = (
        calculate_semantic_similarity(prediction, reference)
    )

    if task == "qa":
        qa_metrics = evaluate_qa_response(
            prediction=prediction,
            reference=reference,
            answerable=answerable,
        )

        metrics.update(qa_metrics)

        if context.strip():
            metrics["grounding"] = evaluate_grounding(
                prediction=prediction,
                context=context,
            )

    elif task == "summarization":
        metrics["summarization"] = evaluate_summarization(
            prediction=prediction,
            reference=reference,
        )

        if context.strip():
            metrics["grounding"] = evaluate_grounding(
                prediction=prediction,
                context=context,
            )

    return metrics
