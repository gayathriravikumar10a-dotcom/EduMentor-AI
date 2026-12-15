from evaluation.metrics import (
    normalize_text,
    exact_match,
    token_f1,
    calculate_metrics
)


def test_normalize_text():
    assert normalize_text("Hello, World!") == "hello world"


def test_exact_match():
    assert exact_match("Machine Learning!", "machine learning") == 1.0


def test_exact_match_failure():
    assert exact_match("Deep Learning", "Machine Learning") == 0.0


def test_token_f1_perfect_match():
    assert token_f1("AI is useful", "AI is useful") == 1.0


def test_token_f1_partial_match():
    score = token_f1("AI is useful", "AI is powerful")
    assert 0 < score < 1


def test_token_f1_no_match():
    assert token_f1("Python programming", "Java development") == 0.0


def test_calculate_metrics():
    result = calculate_metrics(
        "Retrieval Augmented Generation",
        "Retrieval Augmented Generation"
    )

    assert result["exact_match"] == 1.0
    assert result["token_f1"] == 1.0
