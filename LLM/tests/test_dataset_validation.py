
import pytest

from src.utils.dataset_loader import (
    load_qa_dataset,
    load_summarization_dataset,
)

from src.utils.dataset_validator import (
    validate_qa_dataset,
    validate_summarization_dataset,
)


def test_qa_dataset_loads():
    dataset = load_qa_dataset()

    assert len(dataset) == 12


def test_summarization_dataset_loads():
    dataset = load_summarization_dataset()

    assert len(dataset) == 6


def test_qa_dataset_is_valid():
    dataset = load_qa_dataset()

    errors = validate_qa_dataset(dataset)

    assert errors == []


def test_summarization_dataset_is_valid():
    dataset = load_summarization_dataset()

    errors = validate_summarization_dataset(dataset)

    assert errors == []


def test_qa_dataset_has_unique_ids():
    dataset = load_qa_dataset()

    ids = [item["id"] for item in dataset]

    assert len(ids) == len(set(ids))


def test_summarization_dataset_has_unique_ids():
    dataset = load_summarization_dataset()

    ids = [item["id"] for item in dataset]

    assert len(ids) == len(set(ids))


def test_qa_unanswerable_samples_exist():
    dataset = load_qa_dataset()

    unanswerable = [
        item for item in dataset
        if item["answerable"] is False
    ]

    assert len(unanswerable) >= 1


def test_invalid_qa_dataset_is_detected():
    invalid_data = [
        {
            "id": "qa_invalid",
            "question": "",
            "context": "Some context",
            "reference_answer": "Some answer",
            "category": "testing",
            "difficulty": "easy",
            "answerable": True,
        }
    ]

    errors = validate_qa_dataset(invalid_data)

    assert len(errors) > 0


def test_invalid_summarization_dataset_is_detected():
    invalid_data = [
        {
            "id": "sum_invalid",
            "document": "",
            "reference_summary": "Summary",
            "category": "testing",
            "difficulty": "easy",
            "key_points": ["Valid point"],
        }
    ]

    errors = validate_summarization_dataset(invalid_data)

    assert len(errors) > 0
