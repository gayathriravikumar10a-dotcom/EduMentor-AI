
import json
import re

from src.llm.openrouter_client import OpenRouterClient


class LLMJudge:
    """Evaluate generated responses using an LLM judge."""

    def __init__(self):
        self.client = OpenRouterClient()

    def evaluate(
        self,
        task: str,
        question: str,
        context: str,
        prediction: str,
        reference: str,
    ) -> dict:
        """Score a generated response against reference information."""

        prompt = f"""
You are an independent evaluator of AI-generated responses.

Evaluate the response based on the supplied information.

Task: {task}

Question or task instruction:
{question}

Context:
{context}

Reference answer or summary:
{reference}

Generated response:
{prediction}

Evaluate these dimensions:
1. correctness: factual correctness (0 to 10).
2. relevance: relevance to the task (0 to 10).
3. faithfulness: consistency with the supplied context (0 to 10).
4. completeness: coverage of important information (0 to 10).

Return ONLY valid JSON in this exact structure:
{{
    "correctness": 0,
    "relevance": 0,
    "faithfulness": 0,
    "completeness": 0,
    "reason": "Brief explanation"
}}

Use integer scores between 0 and 10.
Do not reward unsupported claims.
""".strip()

        result = self.client.generate_response(
            prompt=prompt,
            temperature=0.0,
            max_tokens=800,
        )

        response_text = result["response"]

        # Extract JSON if the model adds Markdown code fences.
        match = re.search(
            r"\{.*\}",
            response_text,
            re.DOTALL,
        )

        if not match:
            raise ValueError("Judge did not return valid JSON.")

        try:
            scores = json.loads(match.group())
        except json.JSONDecodeError as exc:
            raise ValueError("Judge returned malformed JSON.") from exc

        required_fields = {
            "correctness",
            "relevance",
            "faithfulness",
            "completeness",
            "reason",
        }

        if not required_fields.issubset(scores):
            raise ValueError("Judge response is missing required fields.")

        for field in required_fields - {"reason"}:
            value = scores[field]

            if (
                isinstance(value, bool)
                or not isinstance(value, int)
                or not 0 <= value <= 10
            ):
                raise ValueError(f"Invalid judge score: {field}")

        if not isinstance(scores["reason"], str):
            raise ValueError("Judge reason must be a string.")

        scores["judge_model"] = result["model"]
        scores["judge_latency_seconds"] = result["latency_seconds"]

        return scores
