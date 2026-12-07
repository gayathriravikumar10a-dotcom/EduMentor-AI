
from src.evaluator import (
    evaluate_predictions,
    create_confusion_matrix
)


def make_result(actual, predicted):

    return {
        "actual_label": actual,
        "prediction": predicted,
        "success": True,
        "input_tokens": 100,
        "output_tokens": 10,
        "total_tokens": 110,
        "latency_seconds": 1.0
    }


def test_perfect_accuracy():

    results = [
        make_result("Positive", "Positive"),
        make_result("Negative", "Negative")
    ]

    metrics = evaluate_predictions(results)

    assert metrics["accuracy"] == 1.0


def test_incorrect_prediction():

    results = [
        make_result("Positive", "Negative"),
        make_result("Negative", "Negative")
    ]

    metrics = evaluate_predictions(results)

    assert metrics["accuracy"] == 0.5


def test_invalid_prediction():

    results = [
        make_result("Positive", "Invalid"),
        make_result("Negative", "Negative")
    ]

    metrics = evaluate_predictions(results)

    assert metrics["accuracy"] == 0.5
    assert metrics["invalid_predictions"] == 1


def test_token_calculation():

    results = [
        make_result("Positive", "Positive"),
        make_result("Negative", "Negative")
    ]

    metrics = evaluate_predictions(results)

    assert metrics["average_total_tokens"] == 110
    assert metrics["total_tokens"] == 220


def test_confusion_matrix():

    results = [
        make_result("Negative", "Negative"),
        make_result("Positive", "Positive"),
        make_result("Positive", "Invalid")
    ]

    matrix = create_confusion_matrix(results)

    assert matrix.shape == (3, 3)
    assert matrix[0, 0] == 1
    assert matrix[1, 1] == 1
    assert matrix[1, 2] == 1
