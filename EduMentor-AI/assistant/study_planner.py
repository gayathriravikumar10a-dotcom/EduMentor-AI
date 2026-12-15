from assistant.llm_client import generate_response

def create_study_plan(topic, days=7, level="beginner"):

    if not topic.strip():
        raise ValueError("Topic cannot be empty")

    if not 1 <= days <= 30:
        raise ValueError("Days must be between 1 and 30")

    prompt = f"""
Act as an experienced academic mentor.

Create a {days}-day study plan.

Topic: {topic}
Student level: {level}

Include for each day:
- Learning objectives
- Topics to study
- Practical exercises
- Revision activities

Make the plan realistic and progressively challenging.
"""

    return generate_response(prompt)
