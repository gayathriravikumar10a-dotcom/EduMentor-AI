from evaluation.llm_judge import evaluate_with_judge

result = evaluate_with_judge(
    question="What is machine learning?",
    answer="Machine learning enables computers to learn patterns from data without being explicitly programmed for every task.",
    expected_concepts="learning from data, identifying patterns, predictions"
)

print("\nLLM-as-a-Judge Results:")
for key, value in result.items():
    print(f"{key}: {value}")
