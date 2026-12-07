
import json
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parent.parent

EXAMPLES_PATH = ROOT_DIR / "data" / "prompt_examples.json"


def load_examples():
    """Load training examples selected during dataset preparation."""

    with open(EXAMPLES_PATH, "r", encoding="utf-8") as file:
        return json.load(file)


def get_classification_instruction():
    """Return common classification instructions."""

    return """
You are a professional sentiment classification system.

Your task is to classify movie reviews into exactly one of
the following sentiment categories:

1. Positive
2. Negative

Rules:
- Understand the overall sentiment of the review.
- Consider the complete meaning of the text.
- Do not explain your reasoning.
- Do not generate additional information.
- Return only the classification in this exact format:

Sentiment: Positive

or

Sentiment: Negative
"""


def format_examples(examples):
    """Format demonstration examples consistently."""

    formatted = []

    for index, example in enumerate(examples, start=1):

        formatted.append(
            f"""
Example {index}:
Review: {example['text']}
Sentiment: {example['label']}
"""
        )

    return "\n".join(formatted)
