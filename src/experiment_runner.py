
import json
import time

import pandas as pd

from pathlib import Path
from tqdm import tqdm

from src.classifier import SentimentClassifier
from src.evaluator import (
    evaluate_predictions,
    create_confusion_matrix
)


ROOT_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = ROOT_DIR / "data" / "test_data.csv"
OUTPUT_DIR = ROOT_DIR / "outputs"

OUTPUT_DIR.mkdir(exist_ok=True)

# Start with 30 balanced samples.
# Set to None later to run the complete 200-sample experiment.
SAMPLE_LIMIT = 30

STRATEGIES = [
    "zero_shot",
    "one_shot",
    "few_shot"
]


def load_test_data():

    df = pd.read_csv(DATA_PATH)

    if SAMPLE_LIMIT is not None:

        df = (
            df.groupby("label", group_keys=False)
            .sample(
                n=SAMPLE_LIMIT // 2,
                random_state=42
            )
            .sample(frac=1, random_state=42)
            .reset_index(drop=True)
        )

    return df


def run_experiment():

    print("\nLoading test dataset...")

    test_data = load_test_data()

    print(f"Samples selected: {len(test_data)}")

    classifier = SentimentClassifier()

    all_results = []
    comparison = {}

    for strategy in STRATEGIES:

        print(f"\n{'=' * 50}")
        print(f"RUNNING: {strategy.upper()}")
        print(f"{'=' * 50}")

        strategy_results = []

        for _, row in tqdm(
            test_data.iterrows(),
            total=len(test_data),
            desc=strategy
        ):

            result = classifier.classify(
                text=row["text"],
                strategy=strategy
            )

            result["actual_label"] = row["label_name"]

            strategy_results.append(result)
            all_results.append(result)

        metrics = evaluate_predictions(
            strategy_results
        )

        comparison[strategy] = metrics

        matrix = create_confusion_matrix(
            strategy_results
        )

        print("\nEvaluation results:")

        for metric, value in metrics.items():
            print(f"{metric}: {value}")

        print("\nConfusion Matrix:")
        print(matrix)

        print("\nCompleted:", strategy)

    # Save individual predictions.
    results_df = pd.DataFrame(all_results)

    results_df.to_csv(
        OUTPUT_DIR / "results.csv",
        index=False
    )

    # Save comparison metrics.
    with open(
        OUTPUT_DIR / "comparison.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            comparison,
            file,
            indent=4
        )

    # Save a readable comparison table.
    comparison_df = pd.DataFrame(
        comparison
    ).T

    comparison_df.to_csv(
        OUTPUT_DIR / "comparison.csv"
    )

    print("\n" + "=" * 55)
    print("FINAL PROMPTING STRATEGY COMPARISON")
    print("=" * 55)

    print(
        comparison_df[
            [
                "accuracy",
                "precision",
                "recall",
                "f1_score",
                "average_total_tokens",
                "average_latency"
            ]
        ].to_string()
    )

    print("\nAll experiment results saved successfully!")

    print("Files:")
    print("outputs/results.csv")
    print("outputs/comparison.json")
    print("outputs/comparison.csv")


if __name__ == "__main__":

    start = time.perf_counter()

    run_experiment()

    print(
        "\nTotal experiment duration:",
        round(time.perf_counter() - start, 2),
        "seconds"
    )
