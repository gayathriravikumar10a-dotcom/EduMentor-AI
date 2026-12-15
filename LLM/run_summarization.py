
from src.experiments.experiment_runner import ExperimentRunner
from src.utils.dataset_loader import load_summarization_dataset

def main():
    print("Loading summarization dataset...")

    dataset = load_summarization_dataset()

    # Start with one sample to verify all five strategies.
    test_dataset = dataset[:1]

    strategies = [
       "zero_shot",
       "few_shot",
       "context_grounded"
     ]

    print(f"Summarization samples: {len(test_dataset)}")
    print(f"Prompting strategies: {len(strategies)}")

    runner = ExperimentRunner()

    results = runner.run_benchmark(
        task="summarization",
        dataset=test_dataset,
        strategies=strategies
    )

    summary = runner.generate_summary(results)

    runner.save_results(results, "summarization")
    runner.save_summary(summary, "summarization")

    successful = sum(
        1 for result in results
        if result.get("status") == "success"
    )

    failed = len(results) - successful

    print("\nSummarization Benchmark Completed!")
    print(f"Total experiments: {len(results)}")
    print(f"Successful: {successful}")
    print(f"Failed: {failed}")

    print("\nSummary:")
    print(summary)


if __name__ == "__main__":
    main()
