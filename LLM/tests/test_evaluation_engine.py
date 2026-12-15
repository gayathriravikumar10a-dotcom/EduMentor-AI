
from unittest.mock import patch

import pytest

from src.evaluation.evaluation_engine import evaluate_response


def test_qa_evaluation():
    with patch(
        "src.evaluation.evaluation_engine.calculate_semantic_similarity",
        return_value=1.0,
    ):
        result = evaluate_response(
            task="qa",
            prediction="RAG combines retrieval and generation",
            reference="RAG combines retrieval and generation",
            context="RAG combines retrieval and generation",
            answerable=True,
        )

    assert result["task"] == "qa"
    assert result["exact_match"] == 1.0
    assert result["token_f1"] == 1.0
    assert result["semantic_similarity"] == 1.0
    assert "grounding" in result


def test_unanswerable_qa():
    with patch(
        "src.evaluation.evaluation_engine.calculate_semantic_similarity",
        return_value=1.0,
    ):
        result = evaluate_response(
            task="qa",
            prediction="Insufficient information.",
            reference="Insufficient information.",
            answerable=False,
        )

    assert result["correct_refusal"] is True
    assert result["answerable"] is False


def test_summarization_evaluation():
    with patch(
        "src.evaluation.evaluation_engine.calculate_semantic_similarity",
        return_value=0.85,
    ):
        result = evaluate_response(
            task="summarization",
            prediction="Machine learning learns patterns from data.",
            reference="Machine learning systems learn patterns from data.",
        )

    assert result["task"] == "summarization"
    assert result["semantic_similarity"] == 0.85
    assert "summarization" in result
    assert "rouge1" in result["summarization"]


def test_invalid_task():
    with pytest.raises(ValueError, match="Unsupported task"):
        evaluate_response(
            task="translation",
            prediction="Hello",
            reference="Hola",
        )


def test_empty_prediction():
    with pytest.raises(ValueError, match="Prediction cannot be empty"):
        evaluate_response(
            task="qa",
            prediction="",
            reference="Expected answer",
        )


def test_empty_reference():
    with pytest.raises(ValueError, match="Reference cannot be empty"):
        evaluate_response(
            task="qa",
            prediction="Generated answer",
            reference="",
        )


def test_qa_without_context():
    with patch(
        "src.evaluation.evaluation_engine.calculate_semantic_similarity",
        return_value=0.75,
    ):
        result = evaluate_response(
            task="qa",
            prediction="Machine learning learns from data.",
            reference="Machine learning learns patterns from data.",
            context="",
        )

    assert "grounding" not in result
    assert result["semantic_similarity"] == 0.75
