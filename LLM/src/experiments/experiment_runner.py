
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any

from src.prompts.prompt_templates import PROMPT_STRATEGIES, generate_prompt
from src.llm.openrouter_client import OpenRouterClient
from src.utils.dataset_loader import (
    load_qa_dataset,
    load_summarization_dataset,
)
from src.evaluation.evaluation_engine import evaluate_response
from src.evaluation.llm_judge import LLMJudge
from src.experiments.experiment_metrics import calculate_strategy_metrics


PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPORT_DIR = PROJECT_ROOT / "results" / "reports"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)


class ExperimentRunner:

    def __init__(self, enable_llm_judge=False):
        self.client = OpenRouterClient()
        self.strategies = PROMPT_STRATEGIES

        self.enable_llm_judge = enable_llm_judge
        self.judge = LLMJudge() if enable_llm_judge else None

        REPORT_DIR.mkdir(parents=True, exist_ok=True)

    def run_single_experiment(
        self,
        task: str,
        item: dict[str, Any],
        strategy: str,
    ) -> dict[str, Any]:

        if strategy not in self.strategies:
            raise ValueError(f"Unknown strategy: {strategy}")

        prompt = generate_prompt(strategy, task, item)

        response_data = self.client.generate_response(
            prompt=prompt,
            temperature=0.0,
            max_tokens=1200,
        )

        prediction = response_data["response"]

        reference = item.get(
            "reference_answer",
            item.get("reference_summary", ""),
        )

        context = item.get("context", item.get("document", ""))

        evaluation = evaluate_response(
            task=task,
            prediction=prediction,
            reference=reference,
            context=context,
            answerable=item.get("answerable", True),
        )

        result = {
            "sample_id": item["id"],
            "task": task,
            "strategy": strategy,
            "model": response_data.get("model"),
            "prediction": prediction,
            "reference": reference,
            "latency_seconds": response_data["latency_seconds"],
            "input_tokens": response_data.get("input_tokens", 0),
            "output_tokens": response_data.get("output_tokens", 0),
            "total_tokens": response_data.get("total_tokens", 0),
            "evaluation": evaluation,
            "status": response_data.get("status", "success"),
        }

        # Optional LLM-as-a-Judge evaluation
        if self.enable_llm_judge:
            question = item.get(
                "question",
                "Summarize the supplied document.",
            )

            try:
                judge_scores = self.judge.evaluate(
                    task=task,
                    question=question,
                    context=context,
                    prediction=prediction,
                    reference=reference,
                )

                result["evaluation"]["llm_judge"] = judge_scores

                logger.info(
                    "LLM Judge completed for %s | %s",
                    item["id"],
                    strategy,
                )

            except Exception as error:
                logger.exception("LLM Judge evaluation failed")

                result["evaluation"]["llm_judge"] = {
                    "status": "failed",
                    "error": str(error),
                }

        return result

    def run_benchmark(
        self,
        task: str,
        dataset: list[dict[str, Any]],
        strategies: list[str] | None = None,
    ) -> list[dict[str, Any]]:

        if task not in ["qa", "summarization"]:
            raise ValueError("Invalid task.")

        selected_strategies = (
            strategies if strategies is not None
            else list(self.strategies.keys())
        )

        for strategy in selected_strategies:
            if strategy not in self.strategies:
                raise ValueError(f"Unknown strategy: {strategy}")

        results = []
        total = len(dataset) * len(selected_strategies)
        current = 0

        for strategy in selected_strategies:
            for item in dataset:
                current += 1

                print(
                    f"\nExperiment {current}/{total} | "
                    f"{task} | {strategy} | {item['id']}"
                )

                try:
                    result = self.run_single_experiment(
                        task=task,
                        item=item,
                        strategy=strategy,
                    )

                    results.append(result)
                    print("Status: SUCCESS")

                except Exception as error:
                    logger.exception("Experiment failed")

                    results.append({
                        "sample_id": item.get("id"),
                        "task": task,
                        "strategy": strategy,
                        "status": "failed",
                        "error": str(error),
                    })

                    print(f"Status: FAILED - {error}")

        return results

    def generate_summary(
        self,
        results: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:

        return calculate_strategy_metrics(results)

    def save_results(
        self,
        results: list[dict[str, Any]],
        task: str,
    ) -> Path:

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = REPORT_DIR / f"{task}_results_{timestamp}.json"

        with output_path.open("w", encoding="utf-8") as file:
            json.dump(results, file, indent=4, ensure_ascii=False)

        print(f"Results saved: {output_path}")
        return output_path

    def save_summary(
        self,
        summary: list[dict[str, Any]],
        task: str,
    ) -> Path:

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = REPORT_DIR / f"{task}_summary_{timestamp}.json"

        with output_path.open("w", encoding="utf-8") as file:
            json.dump(summary, file, indent=4, ensure_ascii=False)

        print(f"Summary saved: {output_path}")
        return output_path


if __name__ == "__main__":

    runner = ExperimentRunner()

    qa_dataset = load_qa_dataset()

    results = runner.run_benchmark(
        task="qa",
        dataset=qa_dataset[:1],
        strategies=["role_based"],
    )

    runner.save_results(results, "qa")

    summary = runner.generate_summary(results)
    runner.save_summary(summary, "qa")

    print("\nExperiment completed!")
    print(json.dumps(summary, indent=4))
