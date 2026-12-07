
import pandas as pd

from sklearn.metrics import accuracy_score, confusion_matrix


def evaluate_predictions(results):

    df = pd.DataFrame(results)

    successful = df[df["success"] == True].copy()

    if successful.empty:

        return {
            "total_samples": len(df),
            "successful_predictions": 0,
            "failed_predictions": len(df),
            "accuracy": 0,
            "precision": 0,
            "recall": 0,
            "f1_score": 0,
            "valid_prediction_rate": 0,
            "average_input_tokens": 0,
            "average_output_tokens": 0,
            "average_total_tokens": 0,
            "average_latency": 0,
            "total_tokens": 0
        }

    y_true = successful["actual_label"].tolist()
    y_pred = successful["prediction"].tolist()

    # Invalid outputs count as incorrect.
    accuracy = accuracy_score(y_true, y_pred)

    # Calculate binary metrics explicitly.
    tp = sum(
        actual == "Positive" and predicted == "Positive"
        for actual, predicted in zip(y_true, y_pred)
    )

    fp = sum(
        actual == "Negative" and predicted == "Positive"
        for actual, predicted in zip(y_true, y_pred)
    )

    fn = sum(
        actual == "Positive" and predicted != "Positive"
        for actual, predicted in zip(y_true, y_pred)
    )

    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    valid = successful[
        successful["prediction"].isin(
            ["Positive", "Negative"]
        )
    ]

    return {
        "total_samples": len(df),
        "successful_predictions": len(successful),
        "failed_predictions": len(df) - len(successful),
        "valid_predictions": len(valid),
        "invalid_predictions": len(successful) - len(valid),

        "accuracy": round(accuracy, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4),

        "valid_prediction_rate": round(
            len(valid) / len(df), 4
        ),

        "average_input_tokens": round(
            successful["input_tokens"].mean(), 2
        ),

        "average_output_tokens": round(
            successful["output_tokens"].mean(), 2
        ),

        "average_total_tokens": round(
            successful["total_tokens"].mean(), 2
        ),

        "average_latency": round(
            successful["latency_seconds"].mean(), 4
        ),

        "total_tokens": int(
            successful["total_tokens"].sum()
        )
    }


def create_confusion_matrix(results):

    df = pd.DataFrame(results)

    successful = df[df["success"] == True]

    return confusion_matrix(
        successful["actual_label"],
        successful["prediction"],
        labels=["Negative", "Positive", "Invalid"]
    )
