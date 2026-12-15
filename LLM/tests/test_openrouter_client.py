
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from openai import (
    APIConnectionError,
    APITimeoutError,
    AuthenticationError,
    RateLimitError,
)

from src.llm.openrouter_client import OpenRouterClient


@pytest.fixture
def client():
    with patch.dict(
        "os.environ",
        {
            "OPENROUTER_API_KEY": "test-api-key",
            "OPENROUTER_BASE_URL": "https://openrouter.ai/api/v1",
            "OPENROUTER_MODEL": "openrouter/free",
        },
    ):
        with patch("src.llm.openrouter_client.OpenAI"):
            instance = OpenRouterClient()
            yield instance


def create_mock_response():
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content="RAG combines retrieval and generation."
                )
            )
        ],
        usage=SimpleNamespace(
            prompt_tokens=20,
            completion_tokens=15,
            total_tokens=35,
        ),
    )


def test_successful_response(client):
    client.client.chat.completions.create.return_value = (
        create_mock_response()
    )

    result = client.generate_response("Explain RAG.")

    assert result["response"] == (
        "RAG combines retrieval and generation."
    )
    assert result["model"] == "openrouter/free"
    assert result["input_tokens"] == 20
    assert result["output_tokens"] == 15
    assert result["total_tokens"] == 35
    assert result["status"] == "success"
    assert result["latency_seconds"] >= 0


def test_empty_prompt_raises_error(client):
    with pytest.raises(ValueError, match="Prompt cannot be empty"):
        client.generate_response("")


def test_whitespace_prompt_raises_error(client):
    with pytest.raises(ValueError, match="Prompt cannot be empty"):
        client.generate_response("   ")


@pytest.mark.parametrize("temperature", [-0.1, 2.1])
def test_invalid_temperature_raises_error(client, temperature):
    with pytest.raises(ValueError):
        client.generate_response(
            "Explain RAG.",
            temperature=temperature,
        )


def test_zero_max_tokens_raises_error(client):
    with pytest.raises(ValueError):
        client.generate_response(
            "Explain RAG.",
            max_tokens=0,
        )


def test_missing_api_key_raises_error():
    with patch.dict("os.environ", {}, clear=True):
        with patch("src.llm.openrouter_client.OpenAI"):
            with pytest.raises(ValueError, match="OPENROUTER_API_KEY"):
                OpenRouterClient()


def test_missing_model_raises_error():
    with patch.dict(
        "os.environ",
        {"OPENROUTER_API_KEY": "test-api-key"},
        clear=True,
    ):
        with patch("src.llm.openrouter_client.OpenAI"):
            with pytest.raises(ValueError, match="OPENROUTER_MODEL"):
                OpenRouterClient()


def test_authentication_error(client):
    client.client.chat.completions.create.side_effect = (
        AuthenticationError(
            message="Invalid API key",
            response=MagicMock(),
            body=None,
        )
    )

    with pytest.raises(RuntimeError, match="authentication failed"):
        client.generate_response("Explain RAG.")


def test_rate_limit_error(client):
    client.client.chat.completions.create.side_effect = (
        RateLimitError(
            message="Rate limit exceeded",
            response=MagicMock(),
            body=None,
        )
    )

    with pytest.raises(RuntimeError, match="rate limit"):
        client.generate_response("Explain RAG.")


def test_timeout_error(client):
    client.client.chat.completions.create.side_effect = (
        APITimeoutError(request=MagicMock())
    )

    with pytest.raises(RuntimeError, match="timed out"):
        client.generate_response("Explain RAG.")


def test_connection_error(client):
    client.client.chat.completions.create.side_effect = (
        APIConnectionError(request=MagicMock())
    )

    with pytest.raises(RuntimeError, match="connect to OpenRouter"):
        client.generate_response("Explain RAG.")
