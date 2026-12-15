
from src.llm.openrouter_client import OpenRouterClient


def main():
    client = OpenRouterClient()

    prompt = """
    Explain Retrieval-Augmented Generation (RAG)
    in simple terms using no more than 80 words.
    """

    print("Sending request to OpenRouter...\n")

    result = client.generate_response(
        prompt=prompt,
        temperature=0.0,
        max_tokens=150,
    )

    print("========== LLM RESPONSE ==========")
    print(result["response"])

    print("\n========== PERFORMANCE METRICS ==========")
    print("Model:", result["model"])
    print("Latency:", result["latency_seconds"], "seconds")
    print("Input tokens:", result["input_tokens"])
    print("Output tokens:", result["output_tokens"])
    print("Total tokens:", result["total_tokens"])
    print("Status:", result["status"])


if __name__ == "__main__":
    main()
