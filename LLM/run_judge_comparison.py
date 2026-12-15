
from src.experiments.experiment_runner import ExperimentRunner
from src.utils.dataset_loader import load_qa_dataset


def main():
    dataset = load_qa_dataset()

    # Use the same QA sample for a fair strategy comparison.
    sample = next(item for item in dataset if item["id"] == "qa_001")

    strategies = [
        "zero_shot",
        "few_shot",
        "role_based",
        "structured",
        "context_grounded",
    ]

    runner = ExperimentRunner(enable_llm_judge=True)

    results = runner.run_benchmark(
        task="qa",
        dataset=[sample],
        strategies=strategies,
    )

    print("\nLLM-AS-A-JUDGE COMPARISON")
    print("=" * 55)

    for result in results:
        evaluation = result.get("evaluation", {})
        judge = evaluation.get("llm_judge", {})

        print(f"\nStrategy: {result.get('strategy')}")
        print(f"Status: {result.get('status')}")

        if isinstance(judge, dict) and "correctness" in judge:
            scores = [
                judge["correctness"],
                judge["relevance"],
                judge["faithfulness"],
                judge["completeness"],
            ]
            average = sum(scores) / len(scores)

            print(f"Correctness: {scores[0]}/10")
            print(f"Relevance: {scores[1]}/10")
            print(f"Faithfulness: {scores[2]}/10")
            print(f"Completeness: {scores[3]}/10")
            print(f"Average Judge Score: {average:.2f}/10")
        else:
            print(f"Judge result: {judge}")

    runner.save_results(results, "qa_judge_comparison")


if __name__ == "__main__":
    main()
