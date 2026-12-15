import json
from prompts.templates import build_prompt

with open("datasets/test_queries.json", encoding="utf-8-sig") as f:
    dataset = json.load(f)

strategies = [
    "zero_shot",
    "few_shot",
    "role_based",
    "structured",
    "context_aware"
]

for strategy in strategies:
    prompt = build_prompt(
        strategy=strategy,
        query="Explain machine learning.",
        level="beginner"
    )
    assert len(prompt) > 0

print("Dataset loaded:", len(dataset))
print("Prompt strategies:", len(strategies))
print("Total prompt combinations:", len(dataset) * len(strategies))
print("Phase 3 verification successful!")
