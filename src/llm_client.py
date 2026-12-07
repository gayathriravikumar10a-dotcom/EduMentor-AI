
import time
import ollama


class OllamaClient:
    """Reusable client for local Ollama LLM inference."""

    def __init__(
        self,
        model="qwen3:1.7b",
        temperature=0.0,
        seed=42
    ):
        self.model = model
        self.temperature = temperature
        self.seed = seed

        self.client = ollama.Client()

    def generate(self, prompt):
        """
        Generate an LLM response and capture actual usage metrics.
        """

        start_time = time.perf_counter()

        try:
            response = self.client.chat(
                model=self.model,
                messages=[
                    {
                        "role": "user",
                        "content": prompt + "\n/no_think"
                    }
                ],
                options={
                    "temperature": self.temperature,
                    "seed": self.seed,
                    "top_p": 1.0
                }
            )

            end_time = time.perf_counter()

            response_text = response.message.content or ""

            input_tokens = response.prompt_eval_count or 0
            output_tokens = response.eval_count or 0

            latency = end_time - start_time

            return {
                "response": response_text.strip(),
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "total_tokens": input_tokens + output_tokens,
                "latency_seconds": round(latency, 4),
                "model": self.model,
                "temperature": self.temperature,
                "success": True,
                "error": None
            }

        except Exception as error:

            return {
                "response": "",
                "input_tokens": 0,
                "output_tokens": 0,
                "total_tokens": 0,
                "latency_seconds": round(
                    time.perf_counter() - start_time, 4
                ),
                "model": self.model,
                "temperature": self.temperature,
                "success": False,
                "error": str(error)
            }


if __name__ == "__main__":

    llm = OllamaClient()

    test_prompt = """
    Classify this movie review as Positive or Negative.

    Review: This movie was wonderful and entertaining.

    Return only:
    Sentiment: Positive
    or
    Sentiment: Negative
    """

    result = llm.generate(test_prompt)

    print("\n========== LLM TEST ==========")

    for key, value in result.items():
        print(f"{key}: {value}")
