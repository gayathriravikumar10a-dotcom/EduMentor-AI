import streamlit as st

from assistant.tutor import ask_tutor
from assistant.quiz_generator import generate_quiz
from assistant.answer_evaluator import evaluate_answer
from assistant.study_planner import create_study_plan

st.set_page_config(
    page_title="EduMentor AI",
    page_icon="🎓",
    layout="wide"
)

st.title("🎓 EduMentor AI")
st.caption("Your personalized AI-powered learning assistant")

st.sidebar.title("Learning Dashboard")

feature = st.sidebar.selectbox(
    "Choose a learning feature",
    [
        "Concept Explanation",
        "Quiz Generator",
        "Answer Evaluation",
        "Study Planner"
    ]
)

level = st.sidebar.selectbox(
    "Student difficulty level",
    ["beginner", "intermediate", "advanced"]
)

def display_result(result):
    st.markdown("### AI Generated Response")
    st.markdown(result["answer"])

    with st.expander("Performance details"):
        st.write("Model:", result["model"])
        st.write("Latency:", result["latency_seconds"], "seconds")
        st.write("Input tokens:", result["input_tokens"])
        st.write("Output tokens:", result["output_tokens"])
        st.write("Total tokens:", result["total_tokens"])

def execute_request(function, *args, **kwargs):
    try:
        with st.spinner("EduMentor AI is generating your response..."):
            result = function(*args, **kwargs)
        display_result(result)

    except Exception as error:
        st.error(f"Request failed: {error}")

if feature == "Concept Explanation":

    st.header("📚 Intelligent Concept Explanation")

    query = st.text_area(
        "Enter your educational question",
        placeholder="Explain transformer architecture..."
    )

    strategy = st.selectbox(
        "Prompt engineering strategy",
        [
            "zero_shot",
            "few_shot",
            "role_based",
            "structured",
            "context_aware"
        ]
    )

    context = st.text_area("Previous learning context (optional)")

    if st.button("Explain Concept", type="primary"):
        if query.strip():
            execute_request(
                ask_tutor,
                query,
                level,
                strategy,
                context
            )
        else:
            st.warning("Please enter a question.")

elif feature == "Quiz Generator":

    st.header("📝 AI Quiz Generator")

    topic = st.text_input("Enter quiz topic")

    count = st.slider("Number of questions", 1, 20, 5)

    if st.button("Generate Quiz", type="primary"):
        if topic.strip():
            execute_request(generate_quiz, topic, level, count)
        else:
            st.warning("Enter a topic.")

elif feature == "Answer Evaluation":

    st.header("📊 Evaluate Your Answer")

    question = st.text_area("Enter the original question")
    answer = st.text_area("Enter your answer")

    if st.button("Evaluate Answer", type="primary"):
        if question.strip() and answer.strip():
            execute_request(evaluate_answer, question, answer)
        else:
            st.warning("Enter both question and answer.")

elif feature == "Study Planner":

    st.header("📅 Personalized Study Planner")

    topic = st.text_input("What do you want to learn?")
    days = st.slider("Study duration (days)", 1, 30, 7)

    if st.button("Create Study Plan", type="primary"):
        if topic.strip():
            execute_request(create_study_plan, topic, days, level)
        else:
            st.warning("Enter a learning topic.")
