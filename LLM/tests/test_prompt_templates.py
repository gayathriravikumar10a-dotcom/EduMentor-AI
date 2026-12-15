
import pytest

from src.prompts.prompt_templates import (
    PROMPT_STRATEGIES,
    generate_prompt,
)
from src.utils.dataset_loader import (
    load_qa_dataset,
    load_summarization_dataset,
)


@pytest.mark.parametrize(
    "strategy",
    list(PROMPT_STRATEGIES.keys()),
)
def test_qa_prompt_generation(strategy):
    dataset = load_qa_dataset()
    item = dataset[0]

    prompt = generate_prompt(strategy, "qa", item)

    assert isinstance(prompt, str)
    assert len(prompt) > 0
    assert item["question"] in prompt
    assert item["context"] in prompt


@pytest.mark.parametrize(
    "strategy",
    list(PROMPT_STRATEGIES.keys()),
)
def test_summarization_prompt_generation(strategy):
    dataset = load_summarization_dataset()
    item = dataset[0]

    prompt = generate_prompt(strategy, "summarization", item)

    assert isinstance(prompt, str)
    assert len(prompt) > 0
    assert item["document"] in prompt


def test_unknown_strategy_raises_error():
    with pytest.raises(ValueError):
        generate_prompt("invalid_strategy", "qa", {})


@pytest.mark.parametrize(
    "strategy",
    list(PROMPT_STRATEGIES.keys()),
)
def test_invalid_task_raises_error(strategy):
    with pytest.raises(ValueError):
        generate_prompt(strategy, "invalid_task", {})
