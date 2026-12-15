
from unittest.mock import Mock, patch

import pytest

from src.evaluation.llm_judge import LLMJudge


@pytest.fixture
def judge():
    with patch("src.evaluation.llm_judge.OpenRouterClient") as mock_client:
        instance = LLMJudge()
        instance.client = mock_client.return_value
        yield instance


def mock_response(response_text):
    return {
        "response": response_text,
        "model": "openrouter/free",
        "latency_seconds": 1.5,
    }


def test_valid_judge_response(judge):
    judge.client.generate_response.return_value = mock_response(
        """
        {
            "correctness": 9,
            "relevance": 8,
            "faithfulness": 10,
            "completeness": 9,
            "reason": "The answer is accurate and relevant."
        }
        """
    )

    result = judge.evaluate(
        task="qa",
        question="What is RAG?",
        context="RAG combines retrieval and generation.",
        prediction="RAG combines retrieval and generation.",
        reference="RAG combines retrieval and generation.",
    )

    assert result["correctness"] == 9
    assert result["relevance"] == 8
    assert result["faithfulness"] == 10
    assert result["completeness"] == 9
    assert result["judge_model"] == "openrouter/free"
    assert result["judge_latency_seconds"] == 1.5


def test_json_inside_markdown_code_fence(judge):
    judge.client.generate_response.return_value = mock_response(
        """```json
        {
            "correctness": 8,
            "relevance": 8,
            "faithfulness": 9,
            "completeness": 7,
            "reason": "Good answer."
        }
        ```"""
    )

    result = judge.evaluate("qa", "Question", "Context", "Answer", "Reference")

    assert result["correctness"] == 8


def test_invalid_json_raises_error(judge):
    judge.client.generate_response.return_value = mock_response(
        "This is not valid JSON."
    )

    with pytest.raises(ValueError, match="valid JSON"):
        judge.evaluate("qa", "Question", "Context", "Answer", "Reference")


def test_missing_required_field_raises_error(judge):
    judge.client.generate_response.return_value = mock_response(
        """
        {
            "correctness": 8,
            "relevance": 8,
            "faithfulness": 9,
            "reason": "Good answer."
        }
        """
    )

    with pytest.raises(ValueError, match="missing required fields"):
        judge.evaluate("qa", "Question", "Context", "Answer", "Reference")



@pytest.mark.parametrize(
    "invalid_score",
    [
        "-1",
        "11",
        "5.5",
        '"8"',
        "true",
    ],
)
def test_invalid_score_raises_error(judge, invalid_score):
    judge.client.generate_response.return_value = mock_response(
        f"""
        {{
            "correctness": {invalid_score},
            "relevance": 8,
            "faithfulness": 9,
            "completeness": 8,
            "reason": "Test response."
        }}
        """
    )

    with pytest.raises(ValueError, match="Invalid judge score"):
        judge.evaluate(
            "qa",
            "Question",
            "Context",
            "Answer",
            "Reference",
        )


    with pytest.raises(ValueError, match="Invalid judge score"):
        judge.evaluate("qa", "Question", "Context", "Answer", "Reference")


def test_non_string_reason_raises_error(judge):
    judge.client.generate_response.return_value = mock_response(
        """
        {
            "correctness": 8,
            "relevance": 8,
            "faithfulness": 9,
            "completeness": 8,
            "reason": 123
        }
        """
    )

    with pytest.raises(ValueError, match="reason must be a string"):
        judge.evaluate("qa", "Question", "Context", "Answer", "Reference")
