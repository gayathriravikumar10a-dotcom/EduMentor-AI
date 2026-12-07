
import json
from pathlib import Path

import pandas as pd
from datasets import load_dataset


# Project paths
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
OUTPUT_DIR = ROOT_DIR / "outputs"

DATA_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

RANDOM_STATE = 42
TEST_SAMPLES_PER_CLASS = 100


def load_rotten_tomatoes():
    """Download and load the Rotten Tomatoes dataset."""

    print("Loading Rotten Tomatoes dataset...")

    dataset = load_dataset(
        "cornell-movie-review-data/rotten_tomatoes"
    )

    train_df = pd.DataFrame(dataset["train"])
    test_df = pd.DataFrame(dataset["test"])

    print(f"Training samples: {len(train_df)}")
    print(f"Testing samples: {len(test_df)}")

    return train_df, test_df


def prepare_balanced_test_data(test_df):
    """Select an equal number of positive and negative samples."""

    balanced_samples = []

    for label in [0, 1]:
        class_data = test_df[test_df["label"] == label]

        samples = class_data.sample(
            n=TEST_SAMPLES_PER_CLASS,
            random_state=RANDOM_STATE
        )

        balanced_samples.append(samples)

    result = pd.concat(
        balanced_samples,
        ignore_index=True
    )

    result = result.sample(
        frac=1,
        random_state=RANDOM_STATE
    ).reset_index(drop=True)

    result["label_name"] = result["label"].map({
        0: "Negative",
        1: "Positive"
    })

    return result


def prepare_prompt_examples(train_df):
    """
    Select demonstrations from training data only.

    One-shot: one example per class.
    Few-shot: two examples per class.
    """

    examples = {}

    for label, sentiment in [(0, "Negative"), (1, "Positive")]:

        class_data = train_df[
            train_df["label"] == label
        ]

        selected = class_data.sample(
            n=2,
            random_state=RANDOM_STATE
        )

        examples[sentiment] = [
            {
                "text": row["text"],
                "label": sentiment
            }
            for _, row in selected.iterrows()
        ]

    # One example per class = one-shot classification
    one_shot = [
        examples["Negative"][0],
        examples["Positive"][0]
    ]

    # Two examples per class = four-shot classification
    few_shot = [
        examples["Negative"][0],
        examples["Negative"][1],
        examples["Positive"][0],
        examples["Positive"][1]
    ]

    return {
        "one_shot": one_shot,
        "few_shot": few_shot
    }


def save_dataset(test_data, prompt_examples):

    test_path = DATA_DIR / "test_data.csv"
    examples_path = DATA_DIR / "prompt_examples.json"

    test_data.to_csv(test_path, index=False)

    with open(examples_path, "w", encoding="utf-8") as file:
        json.dump(
            prompt_examples,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\nDataset saved successfully!")
    print(f"Test data: {test_path}")
    print(f"Prompt examples: {examples_path}")


def main():

    train_df, test_df = load_rotten_tomatoes()

    balanced_test = prepare_balanced_test_data(test_df)

    prompt_examples = prepare_prompt_examples(train_df)

    save_dataset(
        balanced_test,
        prompt_examples
    )

    print("\n========== DATASET SUMMARY ==========")

    print(f"Total test samples: {len(balanced_test)}")

    print("\nClass distribution:")
    print(balanced_test["label_name"].value_counts())

    print("\nOne-shot examples:")
    print(json.dumps(
        prompt_examples["one_shot"],
        indent=4
    ))

    print("\nFew-shot examples:")
    print(json.dumps(
        prompt_examples["few_shot"],
        indent=4
    ))

    print("\nSTAGE 2 COMPLETED SUCCESSFULLY!")


if __name__ == "__main__":
    main()
