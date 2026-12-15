from pathlib import Path
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"

DETAIL_PATH = RESULTS / "prompt_comparison.csv"
SUMMARY_PATH = RESULTS / "prompt_comparison_summary.csv"

st.set_page_config(
    page_title="Prompt Strategy Comparison",
    page_icon="??",
    layout="wide"
)

st.title("EduMentor AI - Prompt Strategy Benchmark")
st.caption("Comparing five prompt engineering strategies")

if not SUMMARY_PATH.exists():
    st.error("Run prompt comparison first.")
    st.stop()

summary = pd.read_csv(SUMMARY_PATH)
details = pd.read_csv(DETAIL_PATH)

st.subheader("Experiment Overview")

c1, c2, c3 = st.columns(3)
c1.metric("Total Experiments", len(details))
c2.metric("Successful", (details["status"] == "success").sum())
c3.metric("Failed", (details["status"] == "failed").sum())

st.divider()

st.subheader("Strategy Performance")

metric = st.selectbox(
    "Select evaluation metric",
    [
        "average_semantic_similarity",
        "average_token_f1",
        "average_latency",
        "average_output_tokens"
    ],
    format_func=lambda x: x.replace("average_", "").replace("_", " ").title()
)

st.bar_chart(summary.set_index("strategy")[metric])

st.subheader("Complete Strategy Comparison")
st.dataframe(summary, use_container_width=True)

st.subheader("Detailed Experiments")

strategy = st.selectbox(
    "Filter by strategy",
    ["All"] + summary["strategy"].tolist()
)

if strategy == "All":
    filtered = details
else:
    filtered = details[details["strategy"] == strategy]

st.dataframe(filtered, use_container_width=True)

st.download_button(
    "Download Benchmark Results",
    details.to_csv(index=False).encode("utf-8"),
    file_name="edumentor_prompt_benchmark.csv",
    mime="text/csv"
)

st.download_button(
    "Download Strategy Summary",
    summary.to_csv(index=False).encode("utf-8"),
    file_name="edumentor_strategy_summary.csv",
    mime="text/csv"
)
