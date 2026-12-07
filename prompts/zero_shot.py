
from prompts.common import get_classification_instruction


def build_zero_shot_prompt(text):

    instruction = get_classification_instruction()

    prompt = f"""
{instruction}

Classify the following movie review.

Review: {text}

Sentiment:
"""

    return prompt.strip()
