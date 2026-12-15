
from src.experiments.experiment_runner import ExperimentRunner
from src.utils.dataset_loader import load_qa_dataset


def main():
    dataset = load_qa_dataset()

    # Test only one sample to control API usage.
    runner = ExperimentRunner(enable_llm_judge=True)

    results = runner.run_benchmark(
        task="qa",
        dataset=dataset[:1],
        strategies=["role_based"],
    )

    result = results[0]

    print("\nEXPERIMENT STATUS:")
    print(result["status"])

    print("\nLLM JUDGE RESULTS:")
    print(result.get("evaluation", {}).get("llm_judge"))

    runner.save_results(results, "qa_judge_test")


if __name__ == "__main__":
    main()
