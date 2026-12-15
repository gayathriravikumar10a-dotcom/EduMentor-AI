
from typing import Any


def zero_shot_prompt(task: str, item: dict[str, Any]) -> str:
    """Generate a prompt without examples."""

    if task == "qa":
        return f"""
Answer the following question accurately.

Question:
{item['question']}

Context:
{item['context']}

If the context does not contain sufficient information, respond with:
Insufficient information.

Answer:
""".strip()

    if task == "summarization":
        return f"""
Summarize the following document clearly and accurately.
Include only the important information.

Document:
{item['document']}

Summary:
""".strip()

    raise ValueError(f"Unsupported task: {task}")


def few_shot_prompt(task: str, item: dict[str, Any]) -> str:
    """Generate a prompt containing example input-output pairs."""

    if task == "qa":
        return f"""
Answer questions using the provided context.

Example 1:
Context: Machine learning enables systems to learn patterns from data.
Question: What does machine learning enable?
Answer: It enables systems to learn patterns from data.

Example 2:
Context: RAG combines information retrieval with language generation.
Question: What does RAG combine?
Answer: Information retrieval and language generation.

Now answer this question.

Context:
{item['context']}

Question:
{item['question']}

If the context does not contain sufficient information, respond with:
Insufficient information.

Answer:
""".strip()

    if task == "summarization":
        return f"""
Summarize documents by retaining their main ideas.

Example:
Document: Deep learning uses neural networks with multiple layers to learn
complex patterns from large datasets.
Summary: Deep learning uses multilayer neural networks to learn complex
patterns from large datasets.

Now summarize this document.

Document:
{item['document']}

Summary:
""".strip()

    raise ValueError(f"Unsupported task: {task}")


def role_based_prompt(task: str, item: dict[str, Any]) -> str:
    """Generate a prompt that assigns a specific role to the LLM."""

    if task == "qa":
        return f"""
You are an expert AI research assistant.
Answer questions precisely using the supplied context.
Do not introduce unsupported information.

Context:
{item['context']}

Question:
{item['question']}

If the context does not contain sufficient information, respond with:
Insufficient information.

Answer:
""".strip()

    if task == "summarization":
        return f"""
You are an expert technical writer.
Create a concise, clear, and accurate summary of the document.
Preserve its essential ideas without adding new information.

Document:
{item['document']}

Summary:
""".strip()

    raise ValueError(f"Unsupported task: {task}")


def structured_prompt(task: str, item: dict[str, Any]) -> str:
    """Generate a prompt with explicit instructions and output structure."""

    if task == "qa":
        return f"""
Follow these instructions:
1. Read the context carefully.
2. Identify information relevant to the question.
3. Answer using only the context.
4. Do not guess or invent facts.
5. If the answer is unavailable, respond with:
   Insufficient information.

Return your answer in this format:
Answer: <your answer>

Context:
{item['context']}

Question:
{item['question']}
""".strip()

    if task == "summarization":
        return f"""
Follow these instructions:
1. Identify the main topic.
2. Extract the most important points.
3. Remove repetition and unnecessary details.
4. Do not introduce information absent from the document.

Return your response in this format:
Summary:
- Main idea
- Important supporting information
- Key conclusion

Document:
{item['document']}
""".strip()

    raise ValueError(f"Unsupported task: {task}")


def context_grounded_prompt(task: str, item: dict[str, Any]) -> str:
    """Generate a prompt emphasizing strict grounding in supplied content."""

    if task == "qa":
        return f"""
You are a context-grounded question answering system.

Your rules:
- Use only the supplied context.
- Every factual statement must be supported by the context.
- Never use outside knowledge to fill missing information.
- If the context does not provide the answer, respond exactly:
  Insufficient information.

Context:
{item['context']}

Question:
{item['question']}

Grounded answer:
""".strip()

    if task == "summarization":
        return f"""
You are a context-grounded summarization system.

Your rules:
- Use only information explicitly present in the document.
- Preserve the original meaning.
- Do not add assumptions or external facts.
- Include the most important points.

Document:
{item['document']}

Grounded summary:
""".strip()

    raise ValueError(f"Unsupported task: {task}")


PROMPT_STRATEGIES = {
    "zero_shot": zero_shot_prompt,
    "few_shot": few_shot_prompt,
    "role_based": role_based_prompt,
    "structured": structured_prompt,
    "context_grounded": context_grounded_prompt,
}


def generate_prompt(
    strategy: str,
    task: str,
    item: dict[str, Any],
) -> str:
    """Generate a prompt using the selected strategy."""

    if strategy not in PROMPT_STRATEGIES:
        raise ValueError(f"Unknown prompting strategy: {strategy}")

    return PROMPT_STRATEGIES[strategy](task, item)
