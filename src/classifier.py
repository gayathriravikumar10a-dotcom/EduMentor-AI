
import re

from src.llm_client import OllamaClient

from prompts.zero_shot import build_zero_shot_prompt
from prompts.one_shot import build_one_shot_prompt
from prompts.few_shot import build_few_shot_prompt


PROMPT_BUILDERS = {
    "zero_shot": build_zero_shot_prompt,
    "one_shot": build_one_shot_prompt,
    "few_shot": build_few_shot_prompt
}


def parse_sentiment(response):
    """
    Extract Positive or Negative from the LLM response.
    """

    if not response:
        return "Invalid"

    # Prefer the explicitly requested output format.
    match = re.search(
        r"Sentiment\s*:\s*(Positive|Negative)\b",
        response,
        re.IGNORECASE
    )

    if match:
        return match.group(1).capitalize()

    # Handle a response containing only the label.
    cleaned = response.strip().strip(" .!*\"'`")

    if cleaned.lower() == "positive":
        return "Positive"

    if cleaned.lower() == "negative":
        return "Negative"

    return "Invalid"


class SentimentClassifier:

    def __init__(self, llm_client=None):

        self.llm = llm_client or OllamaClient()

    def classify(self, text, strategy):
        """
        Classify a movie review using the selected prompt strategy.
        """

        if strategy not in PROMPT_BUILDERS:
            raise ValueError(
                f"Unsupported prompting strategy: {strategy}"
            )

        prompt = PROMPT_BUILDERS[strategy](text)

        result = self.llm.generate(prompt)

        if not result["success"]:
            result["prediction"] = "Error"
            result["strategy"] = strategy
            result["input_text"] = text
            return result

        prediction = parse_sentiment(result["response"])

        result["prediction"] = prediction
        result["strategy"] = strategy
        result["input_text"] = text

        return result


if __name__ == "__main__":

    classifier = SentimentClassifier()

    sample = "This movie was absolutely fantastic!"

    for strategy in PROMPT_BUILDERS:

        result = classifier.classify(
            sample,
            strategy
        )

        print(f"\n========== {strategy.upper()} ==========")

        print("Review:", sample)
        print("Prediction:", result["prediction"])
        print("Response:", result["response"])
        print("Input tokens:", result["input_tokens"])
        print("Output tokens:", result["output_tokens"])
        print("Total tokens:", result["total_tokens"])
        print("Latency:", result["latency_seconds"])
