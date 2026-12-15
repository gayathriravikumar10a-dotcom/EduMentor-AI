
from collections import Counter
from src.utils.dataset_loader import (
    load_qa_dataset,
    load_summarization_dataset,
)


def analyze_qa_dataset(dataset):
    print("\n========== QA DATASET STATISTICS ==========")

    print("Total questions:", len(dataset))

    categories = Counter(
        item["category"] for item in dataset
    )

    difficulties = Counter(
        item["difficulty"] for item in dataset
    )

    answerable = sum(
        item["answerable"] for item in dataset
    )

    unanswerable = len(dataset) - answerable

    print("\nCategory distribution:")
    for category, count in categories.items():
        print(f"{category}: {count}")

    print("\nDifficulty distribution:")
    for difficulty, count in difficulties.items():
        print(f"{difficulty}: {count}")

    print("\nAnswerability:")
    print("Answerable:", answerable)
    print("Unanswerable:", unanswerable)


def analyze_summarization_dataset(dataset):
    print("\n========== SUMMARIZATION STATISTICS ==========")

    print("Total documents:", len(dataset))

    categories = Counter(
        item["category"] for item in dataset
    )

    difficulties = Counter(
        item["difficulty"] for item in dataset
    )

    avg_document_length = sum(
        len(item["document"].split())
        for item in dataset
    ) / len(dataset)

    avg_summary_length = sum(
        len(item["reference_summary"].split())
        for item in dataset
    ) / len(dataset)

    print("\nCategory distribution:")
    for category, count in categories.items():
        print(f"{category}: {count}")

    print("\nDifficulty distribution:")
    for difficulty, count in difficulties.items():
        print(f"{difficulty}: {count}")

    print("\nAverage document words:", round(avg_document_length, 2))
    print("Average summary words:", round(avg_summary_length, 2))


if __name__ == "__main__":

    qa_data = load_qa_dataset()
    summary_data = load_summarization_dataset()

    analyze_qa_dataset(qa_data)
    analyze_summarization_dataset(summary_data)

