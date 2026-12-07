
import json
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from src.classifier import SentimentClassifier

ROOT_DIR = Path(__file__).resolve().parent.parent
RESULTS_PATH = ROOT_DIR / "outputs" / "results.csv"
OUTPUT_DIR = ROOT_DIR / "outputs"

REPETITIONS = 2
SAMPLE_COUNT = 3
STRATEGIES = ["zero_shot", "one_shot", "few_shot"]


def is_success(value):
    return str(value).strip().lower() in ["true", "1"]


def select_reviews():
    df = pd.read_csv(RESULTS_PATH)

    zero_shot = df[df["strategy"] == "zero_shot"].copy()
    zero_shot = zero_shot.drop_duplicates(subset=["input_text"])

    # Select a small, reproducible set of reviews.
    selected = (
        zero_shot.groupby("actual_label", group_keys=False)
        .head(2)
        .head(SAMPLE_COUNT)
        .reset_index(drop=True)
    )

    if len(selected) < SAMPLE_COUNT:
        raise ValueError("Not enough unique reviews in the saved benchmark results.")

    return df, selected


def calculate_consistency(results):
    df = pd.DataFrame(results)
    summaries = {}

    for strategy in STRATEGIES:
        strategy_df = df[df["strategy"] == strategy]
        groups = strategy_df.groupby("review_id")

        consistent_reviews = 0
        failed_calls = 0

        for _, group in groups:
            predictions = group["prediction"].tolist()
            successes = group["success"].apply(is_success).tolist()

            if not all(successes):
                failed_calls += sum(not success for success in successes)
                continue

            if (
                len(set(predictions)) == 1
                and predictions[0] in ["Positive", "Negative"]
            ):
                consistent_reviews += 1

        total_reviews = groups.ngroups

        summaries[strategy] = {
            "total_reviews": total_reviews,
            "consistent_reviews": consistent_reviews,
            "inconsistent_reviews": total_reviews - consistent_reviews,
            "consistency_rate": round(
                consistent_reviews / total_reviews, 4
            ) if total_reviews else 0,
            "failed_calls": failed_calls
        }

    return summaries


def run_consistency_experiment():
    print("\nLoading previous benchmark results...")
    original_results, selected_reviews = select_reviews()

    print(f"Reviews selected: {len(selected_reviews)}")
    print(f"Additional LLM calls: {len(selected_reviews) * len(STRATEGIES) * REPETITIONS}")

    classifier = SentimentClassifier()
    consistency_results = []

    for strategy in STRATEGIES:
        print(f"\n{'=' * 50}")
        print(f"CONSISTENCY TEST: {strategy.upper()}")
        print(f"{'=' * 50}")

        for review_id, row in selected_reviews.iterrows():
            text = row["input_text"]
            actual_label = row["actual_label"]

            # Reuse the original benchmark prediction as attempt 1.
            baseline = original_results[
                (original_results["strategy"] == strategy)
                & (original_results["input_text"] == text)
            ]

            if baseline.empty:
                raise ValueError(
                    f"Missing baseline prediction for {strategy}, review {review_id}"
                )

            baseline = baseline.iloc[0]

            consistency_results.append({
                "review_id": int(review_id),
                "strategy": strategy,
                "attempt": 1,
                "prediction": baseline["prediction"],
                "success": is_success(baseline["success"]),
                "actual_label": actual_label
            })

            # Generate two new predictions for the same review.
            for attempt in range(2, REPETITIONS + 2):
                result = classifier.classify(text=text, strategy=strategy)

                consistency_results.append({
                    "review_id": int(review_id),
                    "strategy": strategy,
                    "attempt": attempt,
                    "prediction": result["prediction"],
                    "success": result["success"],
                    "actual_label": actual_label
                })

                print(
                    f"Review {review_id + 1} | Attempt {attempt} | "
                    f"Prediction: {result['prediction']}"
                )

    summary = calculate_consistency(consistency_results)

    results_df = pd.DataFrame(consistency_results)
    results_df.to_csv(
        OUTPUT_DIR / "consistency_results.csv",
        index=False
    )

    with open(
        OUTPUT_DIR / "consistency_summary.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(summary, file, indent=4)

    print("\n" + "=" * 60)
    print("CONSISTENCY EVALUATION SUMMARY")
    print("=" * 60)

    summary_df = pd.DataFrame(summary).T
    print(summary_df.to_string())

    print("\nSaved:")
    print("outputs/consistency_results.csv")
    print("outputs/consistency_summary.json")


if __name__ == "__main__":
    run_consistency_experiment()
