
from typing import Any


VALID_DIFFICULTIES = {"easy", "medium", "hard"}


def validate_qa_dataset(
    dataset: list[dict[str, Any]]
) -> list[str]:
    """Validate Question Answering benchmark data."""

    errors = []
    seen_ids = set()

    required_fields = {
        "id",
        "question",
        "context",
        "reference_answer",
        "category",
        "difficulty",
        "answerable",
    }

    if not dataset:
        errors.append("QA dataset is empty.")
        return errors

    for index, item in enumerate(dataset):

        missing = required_fields - item.keys()

        if missing:
            errors.append(
                f"QA item {index}: Missing fields {missing}"
            )
            continue

        item_id = item["id"]

        if item_id in seen_ids:
            errors.append(f"Duplicate QA ID: {item_id}")

        seen_ids.add(item_id)

        for field in [
            "id",
            "question",
            "context",
            "reference_answer",
            "category",
        ]:
            if not isinstance(item[field], str) or not item[field].strip():
                errors.append(
                    f"QA item {item_id}: Invalid {field}"
                )

        if item["difficulty"] not in VALID_DIFFICULTIES:
            errors.append(
                f"QA item {item_id}: Invalid difficulty"
            )

        if not isinstance(item["answerable"], bool):
            errors.append(
                f"QA item {item_id}: answerable must be boolean"
            )

        if (
            isinstance(item["answerable"], bool)
            and item["answerable"]
            and item["reference_answer"] == "Insufficient information."
        ):
            errors.append(
                f"QA item {item_id}: Answerable sample has insufficient reference"
            )

        if (
            isinstance(item["answerable"], bool)
            and not item["answerable"]
            and item["reference_answer"] != "Insufficient information."
        ):
            errors.append(
                f"QA item {item_id}: Unanswerable sample has unexpected reference"
            )

    return errors


def validate_summarization_dataset(
    dataset: list[dict[str, Any]]
) -> list[str]:
    """Validate summarization benchmark data."""

    errors = []
    seen_ids = set()

    required_fields = {
        "id",
        "document",
        "reference_summary",
        "category",
        "difficulty",
        "key_points",
    }

    if not dataset:
        errors.append("Summarization dataset is empty.")
        return errors

    for index, item in enumerate(dataset):

        missing = required_fields - item.keys()

        if missing:
            errors.append(
                f"Summary item {index}: Missing fields {missing}"
            )
            continue

        item_id = item["id"]

        if item_id in seen_ids:
            errors.append(f"Duplicate summary ID: {item_id}")

        seen_ids.add(item_id)

        for field in [
            "id",
            "document",
            "reference_summary",
            "category",
        ]:
            if not isinstance(item[field], str) or not item[field].strip():
                errors.append(
                    f"Summary item {item_id}: Invalid {field}"
                )

        if item["difficulty"] not in VALID_DIFFICULTIES:
            errors.append(
                f"Summary item {item_id}: Invalid difficulty"
            )

        if (
            not isinstance(item["key_points"], list)
            or not item["key_points"]
            or not all(
                isinstance(point, str) and point.strip()
                for point in item["key_points"]
            )
        ):
            errors.append(
                f"Summary item {item_id}: Invalid key_points"
            )

    return errors
