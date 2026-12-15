import logging
import time

from openai import (
    OpenAI,
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    RateLimitError,
)

from config.settings import (
    OPENROUTER_API_KEY,
    OPENROUTER_BASE_URL,
    OPENROUTER_MODEL,
    REQUEST_TIMEOUT,
    MAX_RETRIES,
    validate_settings,
)

logger = logging.getLogger(__name__)


def create_client():
    validate_settings()

    return OpenAI(
        api_key=OPENROUTER_API_KEY,
        base_url=OPENROUTER_BASE_URL,
        timeout=REQUEST_TIMEOUT,
        max_retries=0,
    )


def generate_response(
    prompt: str,
    system_prompt: str = "You are EduMentor AI, an educational assistant."
) -> dict:

    if not prompt or not prompt.strip():
        raise ValueError("Prompt cannot be empty")

    client = create_client()
    last_error = None

    for attempt in range(MAX_RETRIES + 1):
        start_time = time.perf_counter()

        try:
            response = client.chat.completions.create(
                model=OPENROUTER_MODEL,
                messages=[
                    {
                        "role": "system",
                        "content": system_prompt,
                    },
                    {
                        "role": "user",
                        "content": prompt,
                    },
                ],
                temperature=0.3,
                max_tokens=2000,
                extra_body={
                    "reasoning": {
                        "effort": "low"
                    }
                },
            )

            choice = response.choices[0]
            message = choice.message
            content = message.content

            if not content or not content.strip():
                finish_reason = choice.finish_reason

                logger.error(
                    "Empty response | model=%s | finish_reason=%s | id=%s",
                    response.model,
                    finish_reason,
                    response.id,
                )

                if finish_reason == "length":
                    raise RuntimeError(
                        "Model exhausted its output token budget. "
                        "Increase max_tokens or reduce reasoning effort."
                    )

                if getattr(message, "refusal", None):
                    raise RuntimeError(
                        "Model refused the request."
                    )

                if getattr(message, "tool_calls", None):
                    raise RuntimeError(
                        "Model requested tool calls, but tool execution "
                        "is not implemented."
                    )

                raise RuntimeError(
                    f"OpenRouter returned empty content. "
                    f"Finish reason: {finish_reason}"
                )

            latency = time.perf_counter() - start_time
            usage = response.usage

            return {
                "answer": content.strip(),
                "model": response.model,
                "latency_seconds": round(latency, 3),
                "input_tokens": usage.prompt_tokens if usage else 0,
                "output_tokens": usage.completion_tokens if usage else 0,
                "total_tokens": usage.total_tokens if usage else 0,
                "status": "success",
                "finish_reason": choice.finish_reason,
            }

        except (
            RateLimitError,
            APITimeoutError,
            APIConnectionError,
            APIStatusError,
        ) as exc:

            last_error = exc

            logger.warning(
                "OpenRouter attempt %s failed: %s",
                attempt + 1,
                exc,
            )

            if attempt == MAX_RETRIES:
                break

            time.sleep(attempt + 1)

    raise RuntimeError(
        f"OpenRouter request failed after "
        f"{MAX_RETRIES + 1} attempts: {last_error}"
    )
