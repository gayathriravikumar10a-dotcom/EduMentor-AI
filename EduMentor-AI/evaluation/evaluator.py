import json
import csv
import time
from pathlib import Path

from assistant.tutor import ask_tutor
from evaluation.metrics import calculate_metrics
from evaluation.semantic_metrics import semantic_similarity
from evaluation.llm_judge import evaluate_with_judge

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_PATH = PROJECT_ROOT / "datasets" / "test_queries.json"
RESULTS_DIR = PROJECT_ROOT / "results"


def run_evaluation():
    RESULTS_DIR.mkdir(exist_ok=True)

    with open(DATASET_PATH, "r", encoding="utf-8-sig") as file:
        dataset = json.load(file)

    results = []

    for item in dataset:
        print(f"\nEvaluating: {item['id']}")

        start = time.perf_counter()

        try:
            response = ask_tutor(
                query=item["query"],
                level=item.get("difficulty", "beginner"),
                strategy="role_based"
            )

            answer = response["answer"]
            latency = time.perf_counter() - start

            reference = " ".join(item.get("expected_concepts", []))

            metrics = calculate_metrics(answer, reference)
            semantic_score = semantic_similarity(answer, reference)

            judge = evaluate_with_judge(
                item["query"],
                answer,
                reference
            )

            results.append({
                "id": item["id"],
                "category": item["category"],
                "latency_seconds": round(latency, 3),
                "input_tokens": response.get("input_tokens", 0),
                "output_tokens": response.get("output_tokens", 0),
                "exact_match": metrics["exact_match"],
                "token_f1": metrics["token_f1"],
                "semantic_similarity": semantic_score,
                "judge_correctness": judge["correctness"],
                "judge_relevance": judge["relevance"],
                "judge_completeness": judge["completeness"],
                "judge_clarity": judge["clarity"],
                "judge_overall_score": judge["overall_score"],
                "judge_feedback": judge["feedback"],
                "status": "success"
            })

        except Exception as error:
            print(f"Failed: {error}")

            results.append({
                "id": item["id"],
                "category": item["category"],
                "latency_seconds": 0,
                "input_tokens": 0,
                "output_tokens": 0,
                "exact_match": 0,
                "token_f1": 0,
                "semantic_similarity": 0,
                "judge_correctness": 0,
                "judge_relevance": 0,
                "judge_completeness": 0,
                "judge_clarity": 0,
                "judge_overall_score": 0,
                "judge_feedback": str(error),
                "status": "failed"
            })

    output_path = RESULTS_DIR / "evaluation_results.csv"

    with open(output_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)

    successful = sum(r["status"] == "success" for r in results)

    print("\nEvaluation completed!")
    print(f"Total: {len(results)}")
    print(f"Successful: {successful}")
    print(f"Failed: {len(results) - successful}")

    if successful:
        average_judge = sum(
            r["judge_overall_score"]
            for r in results if r["status"] == "success"
        ) / successful

        print(f"Average Judge Score: {average_judge:.2f}/10")

    print(f"Saved: {output_path}")


if __name__ == "__main__":
    run_evaluation()
