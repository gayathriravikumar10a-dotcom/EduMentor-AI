from pathlib import Path
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_PATH = PROJECT_ROOT / "results" / "evaluation_results.csv"

st.set_page_config(page_title="EduMentor AI Evaluation", page_icon="??", layout="wide")

st.title("EduMentor AI - Evaluation Dashboard")
st.caption("LLM performance, semantic quality and judge evaluation")

if not RESULTS_PATH.exists():
    st.error("Run the evaluation first.")
    st.stop()

df = pd.read_csv(RESULTS_PATH)
success_df = df[df["status"] == "success"]

total = len(df)
successful = len(success_df)
failed = total - successful

c1, c2, c3, c4 = st.columns(4)
c1.metric("Total Queries", total)
c2.metric("Successful", successful)
c3.metric("Failed", failed)
c4.metric("Success Rate", f"{successful / total * 100:.1f}%" if total else "0%")

st.divider()
st.subheader("Performance Metrics")

if not success_df.empty:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Average Latency", f"{success_df['latency_seconds'].mean():.2f} sec")
    c2.metric("Average Token F1", f"{success_df['token_f1'].mean():.4f}")
    c3.metric("Semantic Similarity", f"{success_df['semantic_similarity'].mean():.4f}")
    c4.metric("Average Judge Score", f"{success_df['judge_overall_score'].mean():.2f}/10")

    st.subheader("LLM-as-a-Judge Breakdown")
    judge_columns = [
        "judge_correctness", "judge_relevance",
        "judge_completeness", "judge_clarity"
    ]
    judge_metrics = success_df[judge_columns].mean()
    st.bar_chart(judge_metrics)

    st.subheader("Latency by Query")
    st.bar_chart(success_df.set_index("id")["latency_seconds"])

    st.subheader("Semantic Similarity by Query")
    st.bar_chart(success_df.set_index("id")["semantic_similarity"])

    st.subheader("Category-wise Performance")
    category_metrics = success_df.groupby("category").agg(
        average_latency=("latency_seconds", "mean"),
        average_token_f1=("token_f1", "mean"),
        average_semantic_similarity=("semantic_similarity", "mean"),
        average_judge_score=("judge_overall_score", "mean"),
        query_count=("id", "count")
    )
    st.dataframe(category_metrics, use_container_width=True)

    st.subheader("Judge Feedback")
    st.dataframe(
        success_df[["id", "judge_overall_score", "judge_feedback"]],
        use_container_width=True
    )

st.subheader("Detailed Results")
st.dataframe(df, use_container_width=True)

st.download_button(
    "Download Evaluation CSV",
    data=df.to_csv(index=False).encode("utf-8"),
    file_name="edumentor_evaluation_results.csv",
    mime="text/csv"
)
