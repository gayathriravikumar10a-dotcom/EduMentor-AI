
import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.metrics import confusion_matrix

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT_DIR / "outputs"

st.set_page_config(
    page_title="Prompt Engineering Benchmark",
    page_icon="🧪",
    layout="wide"
)

STRATEGY_NAMES = {
    "zero_shot": "Zero-shot",
    "one_shot": "One-shot",
    "few_shot": "Few-shot"
}

# --------------------------------------------------
# LOAD EXPERIMENT DATA
# --------------------------------------------------

@st.cache_data
def load_data():
    results_path = OUTPUT_DIR / "results.csv"
    comparison_path = OUTPUT_DIR / "comparison.csv"
    consistency_path = OUTPUT_DIR / "consistency_summary.json"

    required_files = [
        results_path,
        comparison_path,
        consistency_path
    ]

    missing = [str(path) for path in required_files if not path.exists()]

    if missing:
        return None, None, None, missing

    results = pd.read_csv(results_path)
    comparison = pd.read_csv(comparison_path, index_col=0)

    with open(consistency_path, "r", encoding="utf-8") as file:
        consistency = json.load(file)

    return results, comparison, consistency, []


results, comparison, consistency, missing_files = load_data()

# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.title("🧪 Prompt Engineering Benchmark")
st.markdown(
    "### Zero-shot vs One-shot vs Few-shot"
)
st.write(
    "An experimental comparison of prompting strategies "
    "for LLM-based movie review sentiment classification."
)

st.divider()

if missing_files:
    st.error("Some experiment output files are missing.")
    for file in missing_files:
        st.write(f"- {file}")
    st.stop()

# --------------------------------------------------
# PREPARE DATA
# --------------------------------------------------

results["strategy_name"] = results["strategy"].map(
    STRATEGY_NAMES
).fillna(results["strategy"])
comparison["strategy_name"] = [
    STRATEGY_NAMES.get(strategy, strategy)
    for strategy in comparison.index
]


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

st.sidebar.header("Dashboard Controls")

available_strategies = [
    strategy for strategy in STRATEGY_NAMES
    if strategy in results["strategy"].unique()
]

selected_strategies = st.sidebar.multiselect(
    "Select prompting strategies",
    options=available_strategies,
    default=available_strategies,
    format_func=lambda value: STRATEGY_NAMES[value]
)

if not selected_strategies:
    st.warning("Select at least one prompting strategy.")
    st.stop()

filtered_results = results[
    results["strategy"].isin(selected_strategies)
].copy()

filtered_comparison = comparison[
    comparison.index.isin(selected_strategies)
].copy()

# --------------------------------------------------
# OVERVIEW METRICS
# --------------------------------------------------

st.subheader("Benchmark Overview")

total_reviews = (
    results[results["strategy"] == "zero_shot"]["input_text"].nunique()
)

total_calls = len(results)
successful_calls = results["success"].astype(str).str.lower().isin(
    ["true", "1"]
).sum()

best_accuracy_strategy = comparison["accuracy"].idxmax()
best_f1_strategy = comparison["f1_score"].idxmax()
fastest_strategy = comparison["average_latency"].idxmin()

col1, col2, col3, col4 = st.columns(4)

col1.metric("Test Reviews", total_reviews)
col2.metric("Total LLM Calls", total_calls)
col3.metric("Successful Calls", successful_calls)
col4.metric(
    "Best Accuracy",
    f"{comparison.loc[best_accuracy_strategy, 'accuracy'] * 100:.2f}%",
    STRATEGY_NAMES[best_accuracy_strategy]
)

st.caption(
    "Model: Qwen3 1.7B (local Ollama) | "
    "Dataset: Rotten Tomatoes | "
    "Test subset: 30 balanced reviews"
)

st.divider()

# --------------------------------------------------
# TABS
# --------------------------------------------------

overview_tab, efficiency_tab, predictions_tab, consistency_tab = st.tabs(
    [
        "📊 Performance",
        "⚡ Efficiency",
        "🔍 Predictions",
        "🔁 Consistency"
    ]
)

# --------------------------------------------------
# PERFORMANCE TAB
# --------------------------------------------------

with overview_tab:
    st.subheader("Prompting Strategy Performance")

    metric_options = {
        "Accuracy": "accuracy",
        "Precision": "precision",
        "Recall": "recall",
        "F1-score": "f1_score"
    }

    selected_metric = st.selectbox(
        "Choose evaluation metric",
        list(metric_options.keys())
    )

    metric_column = metric_options[selected_metric]

    chart_data = filtered_comparison.reset_index()
    chart_data["Strategy"] = chart_data["index"].map(
        STRATEGY_NAMES
    )

    fig = px.bar(
        chart_data,
        x="Strategy",
        y=metric_column,
        color="Strategy",
        text=metric_column,
        title=f"{selected_metric} Comparison",
        range_y=[0, 1.05]
    )

    fig.update_traces(
        texttemplate="%{text:.2%}",
        textposition="outside"
    )

    fig.update_layout(
        showlegend=False,
        yaxis_title=selected_metric,
        xaxis_title="Prompting Strategy"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Complete Evaluation Metrics")

    display_columns = [
        "accuracy",
        "precision",
        "recall",
        "f1_score",
        "valid_prediction_rate",
        "average_total_tokens",
        "average_latency"
    ]

    available_columns = [
        column for column in display_columns
        if column in filtered_comparison.columns
    ]

    st.dataframe(
        filtered_comparison[available_columns].rename(
            columns={
                "accuracy": "Accuracy",
                "precision": "Precision",
                "recall": "Recall",
                "f1_score": "F1-score",
                "valid_prediction_rate": "Valid Prediction Rate",
                "average_total_tokens": "Average Tokens",
                "average_latency": "Average Latency (s)"
            }
        ).style.format({
            "Accuracy": "{:.2%}",
            "Precision": "{:.2%}",
            "Recall": "{:.2%}",
            "F1-score": "{:.2%}",
            "Valid Prediction Rate": "{:.2%}",
            "Average Tokens": "{:.2f}",
            "Average Latency (s)": "{:.2f}"
        }),
        use_container_width=True
    )

    st.subheader("Confusion Matrices")

    selected_matrix_strategy = st.selectbox(
        "Choose strategy for confusion matrix",
        selected_strategies,
        format_func=lambda value: STRATEGY_NAMES[value],
        key="matrix_strategy"
    )

    matrix_data = filtered_results[
        (filtered_results["strategy"] == selected_matrix_strategy)
        & (filtered_results["success"].astype(str).str.lower().isin(["true", "1"]))
    ]

    labels = ["Negative", "Positive", "Invalid"]

    matrix = confusion_matrix(
        matrix_data["actual_label"],
        matrix_data["prediction"],
        labels=labels
    )

    matrix_df = pd.DataFrame(
        matrix,
        index=labels,
        columns=labels
    )

    fig_matrix = px.imshow(
        matrix_df,
        text_auto=True,
        labels={
            "x": "Predicted Sentiment",
            "y": "Actual Sentiment",
            "color": "Count"
        },
        title=f"{STRATEGY_NAMES[selected_matrix_strategy]} Confusion Matrix",
        aspect="auto"
    )

    st.plotly_chart(fig_matrix, use_container_width=True)

# --------------------------------------------------
# EFFICIENCY TAB
# --------------------------------------------------

with efficiency_tab:
    st.subheader("Token Usage Comparison")

    token_data = filtered_comparison.reset_index()
    token_data["Strategy"] = token_data["index"].map(
        STRATEGY_NAMES
    )

    fig_tokens = px.bar(
        token_data,
        x="Strategy",
        y="average_total_tokens",
        color="Strategy",
        text="average_total_tokens",
        title="Average Tokens per Review"
    )

    fig_tokens.update_traces(
        texttemplate="%{text:.0f}",
        textposition="outside"
    )

    fig_tokens.update_layout(showlegend=False)

    st.plotly_chart(fig_tokens, use_container_width=True)

    st.subheader("Inference Latency Comparison")

    fig_latency = px.bar(
        token_data,
        x="Strategy",
        y="average_latency",
        color="Strategy",
        text="average_latency",
        title="Average Inference Latency"
    )

    fig_latency.update_traces(
        texttemplate="%{text:.2f} s",
        textposition="outside"
    )

    fig_latency.update_layout(
        showlegend=False,
        yaxis_title="Seconds"
    )

    st.plotly_chart(fig_latency, use_container_width=True)

    st.subheader("Efficiency Summary")

    efficiency_columns = [
        "average_input_tokens",
        "average_output_tokens",
        "average_total_tokens",
        "average_latency",
        "total_tokens"
    ]

    st.dataframe(
        filtered_comparison[
            [c for c in efficiency_columns if c in filtered_comparison.columns]
        ],
        use_container_width=True
    )

# --------------------------------------------------
# PREDICTIONS TAB
# --------------------------------------------------

with predictions_tab:
    st.subheader("Individual Classification Results")

    selected_outcome = st.selectbox(
        "Filter by prediction",
        ["All", "Correct", "Incorrect", "Invalid"]
    )

    prediction_data = filtered_results.copy()

    if selected_outcome == "Correct":
        prediction_data = prediction_data[
            prediction_data["prediction"] == prediction_data["actual_label"]
        ]

    elif selected_outcome == "Incorrect":
        prediction_data = prediction_data[
            prediction_data["prediction"].isin(["Positive", "Negative"])
            & (prediction_data["prediction"] != prediction_data["actual_label"])
        ]

    elif selected_outcome == "Invalid":
        prediction_data = prediction_data[
            ~prediction_data["prediction"].isin(["Positive", "Negative"])
        ]

    display_data = prediction_data[
        [
            "strategy_name",
            "input_text",
            "actual_label",
            "prediction",
            "input_tokens",
            "output_tokens",
            "total_tokens",
            "latency_seconds"
        ]
    ].rename(
        columns={
            "strategy_name": "Strategy",
            "input_text": "Movie Review",
            "actual_label": "Actual Sentiment",
            "prediction": "Predicted Sentiment",
            "input_tokens": "Input Tokens",
            "output_tokens": "Output Tokens",
            "total_tokens": "Total Tokens",
            "latency_seconds": "Latency (s)"
        }
    )

    st.write(f"Showing {len(display_data)} predictions.")

    st.dataframe(
        display_data,
        use_container_width=True,
        hide_index=True
    )

    csv_data = display_data.to_csv(index=False).encode("utf-8")

    st.download_button(
        "Download filtered predictions",
        data=csv_data,
        file_name="filtered_predictions.csv",
        mime="text/csv"
    )

# --------------------------------------------------
# CONSISTENCY TAB
# --------------------------------------------------

with consistency_tab:
    st.subheader("Repeated Prediction Consistency")

    consistency_data = []

    for strategy in selected_strategies:
        details = consistency[strategy]

        consistency_data.append({
            "Strategy": STRATEGY_NAMES[strategy],
            "Reviews Tested": details["total_reviews"],
            "Consistent Reviews": details["consistent_reviews"],
            "Inconsistent Reviews": details["inconsistent_reviews"],
            "Consistency Rate": details["consistency_rate"],
            "Failed Calls": details["failed_calls"]
        })

    consistency_df = pd.DataFrame(consistency_data)

    col1, col2 = st.columns(2)

    for _, row in consistency_df.iterrows():
        pass

    overall_consistency = (
        consistency_df["Consistent Reviews"].sum()
        / consistency_df["Reviews Tested"].sum()
        if consistency_df["Reviews Tested"].sum() else 0
    )

    col1.metric(
        "Overall Consistency",
        f"{overall_consistency:.0%}"
    )

    col2.metric(
        "Repeated Reviews per Strategy",
        int(consistency_df["Reviews Tested"].iloc[0])
    )

    fig_consistency = px.bar(
        consistency_df,
        x="Strategy",
        y="Consistency Rate",
        color="Strategy",
        text="Consistency Rate",
        title="Consistency Rate by Prompting Strategy",
        range_y=[0, 1.05]
    )

    fig_consistency.update_traces(
        texttemplate="%{text:.0%}",
        textposition="outside"
    )

    fig_consistency.update_layout(showlegend=False)

    st.plotly_chart(fig_consistency, use_container_width=True)

    st.dataframe(
        consistency_df,
        use_container_width=True,
        hide_index=True
    )

    st.info(
        "Consistency was evaluated using three reviews per strategy, "
        "with one original prediction and two repeated predictions. "
        "This is a small preliminary reliability test."
    )

# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "Prompt Engineering Benchmark | "
    "Local LLM Evaluation using Ollama and Qwen3"
)
