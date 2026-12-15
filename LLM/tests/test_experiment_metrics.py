
import pytest

from src.experiments.experiment_metrics import (
    calculate_strategy_metrics,
)


@pytest.fixture
def sample_qa_results():
    return [
        {
            "strategy": "zero_shot",
            "status": "success",
            "latency_seconds": 2.0,
            "input_tokens": 50,
            "output_tokens": 100,
            "total_tokens": 150,
            "evaluation": {
                "exact_match": 1.0,
                "token_f1": 0.9,
                "semantic_similarity": 0.95,
                "grounding": {
                    "support_ratio": 0.8,
                },
            },
        },
        {
            "strategy": "zero_shot",
            "status": "success",
            "latency_seconds": 4.0,
            "input_tokens": 60,
            "output_tokens": 120,
            "total_tokens": 180,
            "evaluation": {
                "exact_match": 0.0,
                "token_f1": 0.5,
                "semantic_similarity": 0.7,
                "grounding": {
                    "support_ratio": 0.6,
                },
            },
        },
        {
            "strategy": "few_shot",
            "status": "failed",
        },
    ]


def test_qa_aggregate_metrics(sample_qa_results):
    summaries = calculate_strategy_metrics(sample_qa_results)

    assert len(summaries) == 1

    result = summaries[0]

    assert result["strategy"] == "zero_shot"
    assert result["successful_runs"] == 2
    assert result["average_latency"] == 3.0
    assert result["average_input_tokens"] == 55
    assert result["average_output_tokens"] == 110
    assert result["average_total_tokens"] == 165
    assert result["average_exact_match"] == 0.5
    assert result["average_token_f1"] == 0.7
    assert result["average_semantic_similarity"] == 0.825
    assert result["average_support_ratio"] == 0.7


def test_empty_results():
    assert calculate_strategy_metrics([]) == []


def test_failed_results_are_excluded():
    results = [
        {
            "strategy": "zero_shot",
            "status": "failed",
        }
    ]

    assert calculate_strategy_metrics(results) == []


def test_summarization_aggregate_metrics():
    results = [
        {
            "strategy": "structured",
            "status": "success",
            "latency_seconds": 3.0,
            "input_tokens": 80,
            "output_tokens": 50,
            "total_tokens": 130,
            "evaluation": {
                "semantic_similarity": 0.9,
                "summarization": {
                    "rouge1": 0.8,
                    "rouge2": 0.6,
                    "rougeL": 0.7,
                },
            },
        }
    ]

    summaries = calculate_strategy_metrics(results)

    assert summaries[0]["average_rouge1"] == 0.8
    assert summaries[0]["average_rouge2"] == 0.6
    assert summaries[0]["average_rougeL"] == 0.7
    assert summaries[0]["average_semantic_similarity"] == 0.9
