import csv
import json
import time
from pathlib import Path

from assistant.tutor import ask_tutor
from evaluation.metrics import calculate_metrics
from evaluation.semantic_metrics import semantic_similarity

ROOT = Path(__file__).resolve().parent.parent
DATASET = ROOT / "datasets" / "test_queries.json"
RESULTS = ROOT / "results"

STRATEGIES = [
    "zero_shot",
    "few_shot",
    "role_based",
    "structured",
    "context_aware"
]


def run_comparison():
    RESULTS.mkdir(exist_ok=True)

    with open(DATASET, "r", encoding="utf-8-sig") as file:
        queries = json.load(file)

    results = []

    for strategy in STRATEGIES:
        print(f"\n========== {strategy.upper()} ==========")

        for item in queries:
            print(f"Testing {item['id']}...")

            start = time.perf_counter()

            try:
                response = ask_tutor(
                    query=item["query"],
                    level=item.get("difficulty", "beginner"),
                    strategy=strategy
                )

                answer = response["answer"]
                latency = time.perf_counter() - start

                reference = " ".join(item.get("expected_concepts", []))

                metrics = calculate_metrics(answer, reference)
                similarity = semantic_similarity(answer, reference)

                results.append({
                    "id": item["id"],
                    "category": item["category"],
                    "strategy": strategy,
                    "latency_seconds": round(latency, 3),
                    "input_tokens": response.get("input_tokens", 0),
                    "output_tokens": response.get("output_tokens", 0),
                    "exact_match": metrics["exact_match"],
                    "token_f1": metrics["token_f1"],
                    "semantic_similarity": similarity,
                    "status": "success"
                })

            except Exception as error:
                print(f"Failed: {error}")

                results.append({
                    "id": item["id"],
                    "category": item["category"],
                    "strategy": strategy,
                    "latency_seconds": 0,
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "exact_match": 0,
                    "token_f1": 0,
                    "semantic_similarity": 0,
                    "status": "failed"
                })

    detailed_path = RESULTS / "prompt_comparison.csv"

    with open(detailed_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)

    successful = [r for r in results if r["status"] == "success"]

    summary = []

    for strategy in STRATEGIES:
        group = [
            r for r in successful
            if r["strategy"] == strategy
        ]

        if not group:
            continue

        summary.append({
            "strategy": strategy,
            "successful_runs": len(group),
            "failed_runs": len(queries) - len(group),
            "average_latency": round(
                sum(r["latency_seconds"] for r in group) / len(group), 3
            ),
            "average_input_tokens": round(
                sum(r["input_tokens"] for r in group) / len(group), 2
            ),
            "average_output_tokens": round(
                sum(r["output_tokens"] for r in group) / len(group), 2
            ),
            "average_token_f1": round(
                sum(r["token_f1"] for r in group) / len(group), 4
            ),
            "average_semantic_similarity": round(
                sum(r["semantic_similarity"] for r in group) / len(group), 4
            )
        })

    summary_path = RESULTS / "prompt_comparison_summary.csv"

    if summary:
        with open(summary_path, "w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=summary[0].keys())
            writer.writeheader()
            writer.writerows(summary)

    print("\n========== COMPARISON COMPLETED ==========")
    print(f"Total experiments: {len(results)}")
    print(f"Successful: {len(successful)}")
    print(f"Failed: {len(results) - len(successful)}")
    print("\nSTRATEGY PERFORMANCE:")

    for row in summary:
        print(row)

    print(f"\nDetailed results: {detailed_path}")
    print(f"Summary results: {summary_path}")


if __name__ == "__main__":
    run_comparison()
