
from unittest.mock import Mock, patch

from src.experiments.experiment_runner import ExperimentRunner


@patch("src.experiments.experiment_runner.evaluate_response")
@patch("src.experiments.experiment_runner.OpenRouterClient")
def test_run_single_experiment(mock_client_class, mock_evaluate):
    mock_client = Mock()

    mock_client.generate_response.return_value = {
        "response": "RAG combines retrieval and generation.",
        "model": "openrouter/free",
        "latency_seconds": 2.5,
        "input_tokens": 50,
        "output_tokens": 20,
        "total_tokens": 70,
        "status": "success",
    }

    mock_client_class.return_value = mock_client

    mock_evaluate.return_value = {
        "task": "qa",
        "prediction": "RAG combines retrieval and generation.",
        "exact_match": 1.0,
        "token_f1": 1.0,
    }

    runner = ExperimentRunner()

    item = {
        "id": "qa_001",
        "question": "What is RAG?",
        "context": "RAG combines retrieval and generation.",
        "reference_answer": "RAG combines retrieval and generation.",
        "answerable": True,
    }

    result = runner.run_single_experiment(
        task="qa",
        item=item,
        strategy="zero_shot",
    )

    assert result["status"] == "success"
    assert result["sample_id"] == "qa_001"
    assert result["strategy"] == "zero_shot"
    assert result["prediction"] == "RAG combines retrieval and generation."
    mock_client.generate_response.assert_called_once()
    mock_evaluate.assert_called_once()
