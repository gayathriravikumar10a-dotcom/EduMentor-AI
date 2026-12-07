
from prompts.zero_shot import build_zero_shot_prompt
from prompts.one_shot import build_one_shot_prompt
from prompts.few_shot import build_few_shot_prompt


SAMPLE_TEXT = "This movie was absolutely fantastic and entertaining!"


def test_zero_shot_prompt():

    prompt = build_zero_shot_prompt(SAMPLE_TEXT)

    assert SAMPLE_TEXT in prompt
    assert "Positive" in prompt
    assert "Negative" in prompt

    # Zero-shot must not contain demonstration examples.
    assert "Example 1:" not in prompt


def test_one_shot_prompt():

    prompt = build_one_shot_prompt(SAMPLE_TEXT)

    assert SAMPLE_TEXT in prompt
    assert prompt.count("Example ") == 2


def test_few_shot_prompt():

    prompt = build_few_shot_prompt(SAMPLE_TEXT)

    assert SAMPLE_TEXT in prompt
    assert prompt.count("Example ") == 4


def test_all_prompts_have_same_instructions():

    prompts = [
        build_zero_shot_prompt(SAMPLE_TEXT),
        build_one_shot_prompt(SAMPLE_TEXT),
        build_few_shot_prompt(SAMPLE_TEXT)
    ]

    for prompt in prompts:

        assert "professional sentiment classification system" in prompt
        assert "Sentiment: Positive" in prompt
        assert "Sentiment: Negative" in prompt


def test_all_prompts_contain_input():

    prompts = [
        build_zero_shot_prompt(SAMPLE_TEXT),
        build_one_shot_prompt(SAMPLE_TEXT),
        build_few_shot_prompt(SAMPLE_TEXT)
    ]

    for prompt in prompts:
        assert SAMPLE_TEXT in prompt
