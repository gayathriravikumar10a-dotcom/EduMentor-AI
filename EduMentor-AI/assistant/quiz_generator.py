from assistant.llm_client import generate_response

def generate_quiz(topic, difficulty="beginner", count=5):

    if not topic.strip():
        raise ValueError("Topic cannot be empty")

    if not 1 <= count <= 20:
        raise ValueError("Question count must be between 1 and 20")

    prompt = f"""
Generate {count} multiple-choice questions about {topic}.

Difficulty: {difficulty}

For every question provide:
1. Question
2. Four options (A, B, C, D)
3. Correct answer
4. Short explanation

Ensure the questions are educational and factually accurate.
Clearly separate each question.
"""

    return generate_response(prompt)
