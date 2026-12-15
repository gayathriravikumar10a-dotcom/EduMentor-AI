
import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPORT_DIR = PROJECT_ROOT / "results" / "reports"

st.set_page_config(
    page_title="LLM Prompt Evaluation Dashboard",
    page_icon="📊",
    layout="wide"
)


def load_reports(task):
    records = []

    if not REPORT_DIR.exists():
        return records

    files = sorted(REPORT_DIR.glob(f"{task}*_results_*.json"))

    for file in files:
        try:
            with open(file, "r", encoding="utf-8") as f:
                data = json.load(f)

            if isinstance(data, list):
                for item in data:
                    item["report_file"] = file.name
                    records.append(item)

        except (json.JSONDecodeError, OSError) as error:
            st.warning(f"Could not load {file.name}: {error}")

    return records


def safe_float(value):
    try:
        return float(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def prepare_dataframe(records):
    rows = []

    for record in records:
        evaluation = record.get("evaluation") or {}
        grounding = evaluation.get("grounding") or {}
        metrics = evaluation.get("metrics") or {}
        summary = evaluation.get("summarization") or {}
        judge = evaluation.get("llm_judge") or {}

        rows.append({
            "Sample ID": record.get("sample_id"),
            "Strategy": record.get("strategy"),
            "Status": record.get("status"),
            "Model": record.get("model"),
            "Latency (s)": safe_float(record.get("latency_seconds")),
            "Input Tokens": record.get("input_tokens", 0),
            "Output Tokens": record.get("output_tokens", 0),
            "Total Tokens": record.get("total_tokens", 0),

            "Exact Match": safe_float(
                evaluation.get("exact_match", metrics.get("exact_match"))
            ),
            "Token F1": safe_float(
                evaluation.get("token_f1", metrics.get("token_f1"))
            ),
            "Semantic Similarity": safe_float(
                evaluation.get(
                    "semantic_similarity",
                    metrics.get("semantic_similarity")
                )
            ),
            "Support Ratio": safe_float(
                grounding.get(
                    "support_ratio",
                    evaluation.get("support_ratio")
                )
            ),
            "ROUGE-1": safe_float(
                summary.get("rouge1", metrics.get("rouge1"))
            ),
            "ROUGE-2": safe_float(
                summary.get("rouge2", metrics.get("rouge2"))
            ),
            "ROUGE-L": safe_float(
                summary.get("rougeL", metrics.get("rougeL"))
            ),

            # LLM Judge metrics
            "Judge Correctness": safe_float(judge.get("correctness")),
            "Judge Relevance": safe_float(judge.get("relevance")),
            "Judge Faithfulness": safe_float(judge.get("faithfulness")),
            "Judge Completeness": safe_float(judge.get("completeness")),

            "Judge Average": (
                sum(
                    safe_float(judge.get(key)) or 0
                    for key in (
                        "correctness",
                        "relevance",
                        "faithfulness",
                        "completeness"
                    )
                ) / 4
                if all(
                    safe_float(judge.get(key)) is not None
                    for key in (
                        "correctness",
                        "relevance",
                        "faithfulness",
                        "completeness"
                    )
                )
                and judge.get("status") != "failed"
                else None
            ),

            "Judge Reason": judge.get("reason", ""),
            "Judge Model": judge.get("judge_model", ""),
            "Judge Latency (s)": safe_float(
                judge.get("judge_latency_seconds")
            ),

            "Prediction": record.get("prediction", ""),
            "Reference": record.get("reference", ""),
            "Error": record.get("error", ""),
            "Report": record.get("report_file", "")
        })

    return pd.DataFrame(rows)


st.title("LLM Prompt Evaluation Framework")
st.caption(
    "Compare prompting strategies using QA, summarization "
    "and LLM-as-a-Judge evaluation."
)

st.sidebar.header("Dashboard Settings")

task = st.sidebar.selectbox(
    "Select evaluation task",
    ["qa", "summarization"]
)

records = load_reports(task)

if not records:
    st.info(
        f"No {task.upper()} experiment reports found yet. "
        "Run the corresponding benchmark to populate this dashboard."
    )
    st.stop()

df = prepare_dataframe(records)

successful = df[df["Status"] == "success"].copy()
failed = df[df["Status"] != "success"].copy()

st.caption(
    "Each row represents an individual experiment run. "
    "Retry attempts may appear more than once."
)

# KPI metrics
col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Runs", len(df))
col2.metric("Successful Runs", len(successful))
col3.metric("Failed Runs", len(failed))

avg_latency = successful["Latency (s)"].mean()

col4.metric(
    "Average Latency",
    f"{avg_latency:.2f} sec"
    if pd.notna(avg_latency)
    else "N/A"
)

st.divider()

if successful.empty:
    st.warning("No successful experiments are available to compare.")
    st.dataframe(df, use_container_width=True)
    st.stop()

# Standard strategy comparison
st.subheader("Strategy Performance Comparison")

if task == "qa":
    metric_columns = [
        "Token F1",
        "Semantic Similarity",
        "Exact Match",
        "Support Ratio"
    ]
else:
    metric_columns = [
        "ROUGE-1",
        "ROUGE-2",
        "ROUGE-L",
        "Semantic Similarity"
    ]

available_metrics = [
    column for column in metric_columns
    if successful[column].notna().any()
]

if available_metrics:
    strategy_metrics = (
        successful.groupby("Strategy")[available_metrics]
        .mean()
        .reset_index()
    )

    selected_metric = st.selectbox(
        "Choose evaluation metric",
        available_metrics
    )

    fig = px.bar(
        strategy_metrics,
        x="Strategy",
        y=selected_metric,
        color="Strategy",
        title=f"Average {selected_metric} by Strategy",
        text_auto=".3f"
    )

    st.plotly_chart(fig, use_container_width=True)
else:
    st.info("Evaluation metrics are not available yet.")

# LLM Judge section
st.divider()
st.header("LLM-as-a-Judge Evaluation")

judge_columns = [
    "Judge Correctness",
    "Judge Relevance",
    "Judge Faithfulness",
    "Judge Completeness"
]

judge_available = successful[
    "Judge Average"
].notna().any()

if judge_available:

    judge_data = successful[
        successful["Judge Average"].notna()
    ].copy()

    judge_col1, judge_col2 = st.columns(2)

    judge_col1.metric(
        "Successful Judge Evaluations",
        len(judge_data)
    )

    judge_col2.metric(
        "Overall Judge Score",
        f"{judge_data['Judge Average'].mean():.2f}/10"
    )

    st.subheader("Judge Score Comparison")

    judge_strategy_metrics = (
        judge_data.groupby("Strategy")[judge_columns]
        .mean()
        .reset_index()
    )

    judge_strategy_metrics.columns = [
        "Strategy",
        "Correctness",
        "Relevance",
        "Faithfulness",
        "Completeness"
    ]

    judge_chart = judge_strategy_metrics.melt(
        id_vars="Strategy",
        var_name="Evaluation Dimension",
        value_name="Average Score"
    )

    fig_judge = px.bar(
        judge_chart,
        x="Strategy",
        y="Average Score",
        color="Evaluation Dimension",
        barmode="group",
        title="LLM Judge Scores by Prompting Strategy",
        range_y=[0, 10],
        text_auto=".2f"
    )

    st.plotly_chart(fig_judge, use_container_width=True)

    st.subheader("Average Judge Scores")

    st.dataframe(
        judge_strategy_metrics,
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Individual Judge Evaluations")

    judge_display = judge_data[
        [
            "Sample ID",
            "Strategy",
            "Judge Correctness",
            "Judge Relevance",
            "Judge Faithfulness",
            "Judge Completeness",
            "Judge Average",
            "Judge Model",
            "Judge Latency (s)"
        ]
    ]

    st.dataframe(
        judge_display,
        use_container_width=True,
        hide_index=True
    )

    for _, row in judge_data.iterrows():
        with st.expander(
            f"{row['Sample ID']} | {row['Strategy']} | "
            f"Judge score: {row['Judge Average']:.2f}/10"
        ):
            st.write("**Judge reasoning:**")
            st.write(row["Judge Reason"])

else:
    st.info(
        "No successful LLM Judge evaluations found. "
        "Run test_llm_judge_integration.py to generate judge results."
    )

# Latency comparison
st.divider()
st.subheader("Latency Comparison")

latency_data = (
    successful.groupby("Strategy")["Latency (s)"]
    .mean()
    .reset_index()
)

fig_latency = px.bar(
    latency_data,
    x="Strategy",
    y="Latency (s)",
    color="Strategy",
    title="Average Response Latency by Strategy"
)

st.plotly_chart(fig_latency, use_container_width=True)

# Token usage
st.subheader("Token Usage Comparison")

token_data = (
    successful.groupby("Strategy")[
        ["Input Tokens", "Output Tokens", "Total Tokens"]
    ]
    .mean()
    .reset_index()
)

fig_tokens = px.bar(
    token_data,
    x="Strategy",
    y=["Input Tokens", "Output Tokens"],
    barmode="group",
    title="Average Input and Output Tokens"
)

st.plotly_chart(fig_tokens, use_container_width=True)

# Detailed results
st.subheader("Experiment Results")

display_columns = [
    "Sample ID",
    "Strategy",
    "Status",
    "Latency (s)",
    "Input Tokens",
    "Output Tokens",
    "Total Tokens"
] + available_metrics

st.dataframe(
    df[display_columns],
    use_container_width=True,
    hide_index=True
)

# Individual predictions
st.subheader("Prediction Details")

for _, row in df.iterrows():
    with st.expander(
        f"{row['Sample ID']} | {row['Strategy']} | {row['Status']}"
    ):
        st.write("**Prediction:**")
        st.write(row["Prediction"])

        st.write("**Reference:**")
        st.write(row["Reference"])

        if row["Error"]:
            st.error(row["Error"])

        st.caption(f"Report: {row['Report']}")

st.success("Dashboard loaded successfully.")
