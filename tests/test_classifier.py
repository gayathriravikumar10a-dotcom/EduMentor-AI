
from src.classifier import (
    SentimentClassifier,
    parse_sentiment
)


class MockLLM:

    def generate(self, prompt):

        return {
            "response": "Sentiment: Positive",
            "input_tokens": 100,
            "output_tokens": 5,
            "total_tokens": 105,
            "latency_seconds": 0.5,
            "model": "mock-model",
            "temperature": 0.0,
            "success": True,
            "error": None
        }


def test_parse_positive():

    assert parse_sentiment(
        "Sentiment: Positive"
    ) == "Positive"


def test_parse_negative():

    assert parse_sentiment(
        "Sentiment: Negative"
    ) == "Negative"


def test_parse_invalid():

    assert parse_sentiment(
        "I cannot classify this."
    ) == "Invalid"


def test_classifier_prediction():

    classifier = SentimentClassifier(
        llm_client=MockLLM()
    )

    result = classifier.classify(
        "This movie is wonderful.",
        "zero_shot"
    )

    assert result["prediction"] == "Positive"
    assert result["success"] is True


def test_classifier_token_tracking():

    classifier = SentimentClassifier(
        llm_client=MockLLM()
    )

    result = classifier.classify(
        "Amazing movie!",
        "few_shot"
    )

    assert result["input_tokens"] == 100
    assert result["output_tokens"] == 5
    assert result["total_tokens"] == 105


def test_invalid_strategy():

    classifier = SentimentClassifier(
        llm_client=MockLLM()
    )

    try:
        classifier.classify(
            "Good movie",
            "invalid_strategy"
        )
        assert False, "Expected ValueError"

    except ValueError:
        assert True
