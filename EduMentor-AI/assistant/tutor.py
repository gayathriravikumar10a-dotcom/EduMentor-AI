from prompts.templates import build_prompt
from assistant.llm_client import generate_response


def ask_tutor(
    query: str,
    level: str = "beginner",
    strategy: str = "role_based",
    context: str = "",
) -> dict:

    prompt = build_prompt(
        strategy=strategy,
        query=query,
        level=level,
        context=context,
    )

    result = generate_response(prompt)

    result["strategy"] = strategy
    result["difficulty"] = level
    result["query"] = query

    return result
