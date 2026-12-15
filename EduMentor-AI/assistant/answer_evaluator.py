from assistant.llm_client import generate_response

def evaluate_answer(question, student_answer):

    if not question.strip() or not student_answer.strip():
        raise ValueError("Question and answer cannot be empty")

    prompt = f"""
Act as a fair university instructor.

Evaluate the student's answer.

Question:
{question}

Student answer:
{student_answer}

Provide:
1. Correctness assessment
2. Score out of 10
3. Correct concepts identified
4. Missing concepts
5. Constructive feedback
6. An improved model answer

Be fair, educational and specific.
"""

    return generate_response(prompt)
