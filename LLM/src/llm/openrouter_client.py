
import os
import time
from typing import Any

from dotenv import load_dotenv
from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    OpenAI,
    OpenAIError,
    RateLimitError,
)

load_dotenv()


class OpenRouterClient:
    """Reliable LLM client using OpenRouter API."""

    def __init__(self):
        self.api_key = os.getenv("OPENROUTER_API_KEY")
        self.base_url = os.getenv(
            "OPENROUTER_BASE_URL",
            "https://openrouter.ai/api/v1",
        )
        self.model = os.getenv("OPENROUTER_MODEL")

        if not self.api_key:
            raise ValueError(
                "OPENROUTER_API_KEY is missing. "
                "Configure it in your .env file."
            )

        if not self.model:
            raise ValueError(
                "OPENROUTER_MODEL is missing. "
                "Configure it in your .env file."
            )

        self.client = OpenAI(
            api_key=self.api_key,
            base_url=self.base_url,
            timeout=60.0,
            max_retries=2,
        )

    def generate_response(
        self,
        prompt: str,
        temperature: float = 0.0,
        max_tokens: int = 500,
    ) -> dict[str, Any]:

        if not prompt or not prompt.strip():
            raise ValueError("Prompt cannot be empty.")

        if not 0.0 <= temperature <= 2.0:
            raise ValueError("Temperature must be between 0 and 2.")

        if max_tokens <= 0:
            raise ValueError("max_tokens must be greater than zero.")

        start_time = time.perf_counter()

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "user",
                        "content": prompt,
                    }
                ],
                temperature=temperature,
                max_tokens=max_tokens,
            )

            latency = round(time.perf_counter() - start_time, 4)

            choices = getattr(response, "choices", None)

            if not choices:
                raise RuntimeError(
                    "OpenRouter returned no response choices."
                )

            choice = choices[0]
            message = getattr(choice, "message", None)

            if message is None:
                raise RuntimeError(
                    "OpenRouter returned an invalid response message."
                )

            response_text = getattr(message, "content", None)

            if not isinstance(response_text, str):
                finish_reason = getattr(
                    choice, "finish_reason", "unknown"
                )
                raise RuntimeError(
                    "OpenRouter returned missing or non-text content. "
                    f"Finish reason: {finish_reason}"
                )

            response_text = response_text.strip()

            if not response_text:
                finish_reason = getattr(
                    choice, "finish_reason", "unknown"
                )
                raise RuntimeError(
                    "OpenRouter returned an empty response. "
                    f"Finish reason: {finish_reason}"
                )

            usage = getattr(response, "usage", None)

            finish_reason = getattr(
                choice, "finish_reason", None
            )

            return {
                "response": response_text,
                "model": self.model,
                "latency_seconds": latency,
                "input_tokens": (
                    getattr(usage, "prompt_tokens", 0)
                    if usage else 0
                ),
                "output_tokens": (
                    getattr(usage, "completion_tokens", 0)
                    if usage else 0
                ),
                "total_tokens": (
                    getattr(usage, "total_tokens", 0)
                    if usage else 0
                ),
                "finish_reason": finish_reason,
                "status": "success",
            }

        except AuthenticationError as exc:
            raise RuntimeError(
                "OpenRouter authentication failed. Check your API key."
            ) from exc

        except RateLimitError as exc:
            raise RuntimeError(
                "OpenRouter rate limit or quota exceeded."
            ) from exc

        except APITimeoutError as exc:
            raise RuntimeError(
                "OpenRouter request timed out."
            ) from exc

        except APIConnectionError as exc:
            raise RuntimeError(
                "Could not connect to OpenRouter. Check your internet connection."
            ) from exc

        except APIStatusError as exc:
            raise RuntimeError(
                f"OpenRouter API error: HTTP {exc.status_code}"
            ) from exc

        except OpenAIError as exc:
            raise RuntimeError(
                f"LLM request failed: {exc}"
            ) from exc
