
from src.experiments.experiment_runner import ExperimentRunner
from src.utils.dataset_loader import load_qa_dataset


def main():
    print("Loading complete QA dataset...")

    dataset = load_qa_dataset()

    strategies = [
        "zero_shot",
        "few_shot",
        "role_based",
        "structured",
        "context_grounded"
    ]

    print(f"QA samples: {len(dataset)}")
    print(f"Prompting strategies: {len(strategies)}")
    print(f"Total experiments: {len(dataset) * len(strategies)}")

    runner = ExperimentRunner()

    results = runner.run_benchmark(
        task="qa",
        dataset=dataset,
        strategies=strategies
    )

    summary = runner.generate_summary(results)

    runner.save_results(results, "qa")
    runner.save_summary(summary, "qa")

    successful = sum(
        1 for result in results
        if result.get("status") == "success"
    )

    failed = len(results) - successful

    print("\nCOMPLETE QA BENCHMARK FINISHED")
    print(f"Total experiments: {len(results)}")
    print(f"Successful: {successful}")
    print(f"Failed: {failed}")

    print("\nSTRATEGY PERFORMANCE SUMMARY")

    for item in summary:
        print(item)


if __name__ == "__main__":
    main()

