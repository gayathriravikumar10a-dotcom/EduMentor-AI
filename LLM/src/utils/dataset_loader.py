
import json
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]

QA_DATASET_PATH = PROJECT_ROOT / "data" / "qa" / "qa_dataset.json"

SUMMARIZATION_DATASET_PATH = (
    PROJECT_ROOT
    / "data"
    / "summarization"
    / "summarization_dataset.json"
)


def load_json_dataset(file_path: Path) -> list[dict[str, Any]]:
    """Load a JSON dataset from the specified path."""

    if not file_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {file_path}"
        )

    with file_path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    if not isinstance(data, list):
        raise ValueError("Dataset must contain a JSON list.")

    return data


def load_qa_dataset() -> list[dict[str, Any]]:
    """Load the Question Answering benchmark dataset."""

    return load_json_dataset(QA_DATASET_PATH)


def load_summarization_dataset() -> list[dict[str, Any]]:
    """Load the Summarization benchmark dataset."""

    return load_json_dataset(SUMMARIZATION_DATASET_PATH)


if __name__ == "__main__":

    qa_data = load_qa_dataset()

    summarization_data = load_summarization_dataset()

    print("Dataset loading successful!")

    print(f"QA samples: {len(qa_data)}")

    print(
        f"Summarization samples: {len(summarization_data)}"
    )
