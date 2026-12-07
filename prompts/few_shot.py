
from prompts.common import (
    get_classification_instruction,
    load_examples,
    format_examples
)


def build_few_shot_prompt(text):

    instruction = get_classification_instruction()

    examples = load_examples()["few_shot"]

    formatted_examples = format_examples(examples)

    prompt = f"""
{instruction}

Learn from the following examples:

{formatted_examples}

Now classify this movie review.

Review: {text}

Sentiment:
"""

    return prompt.strip()
