
from src.consistency_evaluator import calculate_consistency


def make_result(strategy, review_id, attempt, prediction, success=True):
    return {
        "strategy": strategy,
        "review_id": review_id,
        "attempt": attempt,
        "prediction": prediction,
        "success": success
    }


def test_identical_predictions_are_consistent():
    results = [
        make_result("zero_shot", 0, 1, "Positive"),
        make_result("zero_shot", 0, 2, "Positive"),
        make_result("zero_shot", 0, 3, "Positive")
    ]

    summary = calculate_consistency(results)

    assert summary["zero_shot"]["consistency_rate"] == 1.0
    assert summary["zero_shot"]["consistent_reviews"] == 1


def test_different_predictions_are_inconsistent():
    results = [
        make_result("zero_shot", 0, 1, "Positive"),
        make_result("zero_shot", 0, 2, "Negative"),
        make_result("zero_shot", 0, 3, "Positive")
    ]

    summary = calculate_consistency(results)

    assert summary["zero_shot"]["consistency_rate"] == 0.0
    assert summary["zero_shot"]["inconsistent_reviews"] == 1


def test_failed_call_is_not_consistent():
    results = [
        make_result("zero_shot", 0, 1, "Positive"),
        make_result("zero_shot", 0, 2, "Error", False),
        make_result("zero_shot", 0, 3, "Positive")
    ]

    summary = calculate_consistency(results)

    assert summary["zero_shot"]["consistency_rate"] == 0.0
    assert summary["zero_shot"]["failed_calls"] == 1
