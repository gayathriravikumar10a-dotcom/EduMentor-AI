from unittest.mock import patch, Mock
import pytest

from assistant.llm_client import generate_response
from assistant.tutor import ask_tutor


def test_empty_prompt_is_rejected():
    with pytest.raises(ValueError):
        generate_response("")


@patch("assistant.llm_client.create_client")
def test_valid_response(mock_create):
    mock_client = Mock()
    mock_create.return_value = mock_client

    mock_client.chat.completions.create.return_value = Mock(
        choices=[
            Mock(
                message=Mock(
                    content="Machine learning learns patterns from data."
                )
            )
        ],
        usage=Mock(
            prompt_tokens=20,
            completion_tokens=10,
            total_tokens=30,
        ),
    )

    result = generate_response("Explain machine learning")

    assert result["status"] == "success"
    assert "Machine learning" in result["answer"]
    assert result["total_tokens"] == 30


@patch("assistant.tutor.generate_response")
def test_tutor_uses_prompt_engineering(mock_generate):
    mock_generate.return_value = {
        "answer": "A neural network learns patterns.",
        "model": "test-model",
        "latency_seconds": 0.5,
        "input_tokens": 20,
        "output_tokens": 15,
        "total_tokens": 35,
        "status": "success",
    }

    result = ask_tutor(
        query="Explain neural networks",
        level="beginner",
        strategy="role_based",
    )

    assert result["status"] == "success"
    assert result["strategy"] == "role_based"
    assert result["difficulty"] == "beginner"

    mock_generate.assert_called_once()


def test_unsupported_strategy():
    with pytest.raises(ValueError):
        ask_tutor(
            query="Explain Python",
            strategy="unsupported",
        )
