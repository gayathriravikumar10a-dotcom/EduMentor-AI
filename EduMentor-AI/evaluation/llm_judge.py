import json
import re

from assistant.llm_client import generate_response


def evaluate_with_judge(question, answer, expected_concepts):
    if not question.strip() or not answer.strip():
        raise ValueError("Question and answer cannot be empty")

    prompt = f"""
You are an independent educational answer evaluator.

Evaluate the answer based on factual correctness, relevance,
completeness, and clarity.

Question:
{question}

Expected concepts:
{expected_concepts}

Student-facing AI answer:
{answer}

Return ONLY valid JSON:
{{
    "correctness": 0,
    "relevance": 0,
    "completeness": 0,
    "clarity": 0,
    "overall_score": 0,
    "feedback": "Brief explanation"
}}

All scores must be between 0 and 10.
Do not reward unsupported or fabricated claims.
"""

    result = generate_response(prompt, system_prompt="You are a strict and fair educational evaluator. Return valid JSON only.")

    content = result["answer"].strip()
    content = re.sub(r"^```(?:json)?\s*|\s*```$", "", content)

    try:
        scores = json.loads(content)
    except json.JSONDecodeError as exc:
        raise ValueError("Judge returned invalid JSON") from exc

    required = [
        "correctness",
        "relevance",
        "completeness",
        "clarity",
        "overall_score",
        "feedback"
    ]

    for key in required:
        if key not in scores:
            raise ValueError(f"Judge response missing: {key}")

    for key in required[:-1]:
        if not isinstance(scores[key], (int, float)) or not 0 <= scores[key] <= 10:
            raise ValueError(f"Invalid judge score: {key}")

    return scores
