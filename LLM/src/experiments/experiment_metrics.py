
def calculate_strategy_metrics(results):
    """Calculate average experiment and LLM Judge metrics per strategy."""

    strategies = {}

    for result in results:
        if result.get("status") != "success":
            continue

        strategy = result.get("strategy", "unknown")
        strategies.setdefault(strategy, []).append(result)

    summaries = []

    for strategy, records in strategies.items():
        summary = {
            "strategy": strategy,
            "successful_runs": len(records),
        }

        # Average latency and token metrics.
        basic_metrics = {
            "latency_seconds": "average_latency",
            "input_tokens": "average_input_tokens",
            "output_tokens": "average_output_tokens",
            "total_tokens": "average_total_tokens",
        }

        for source_key, output_key in basic_metrics.items():
            values = [
                record[source_key]
                for record in records
                if isinstance(record.get(source_key), (int, float))
            ]

            if values:
                summary[output_key] = round(
                    sum(values) / len(values), 4
                )

        # Aggregate evaluation metrics.
        evaluation_keys = {
            "exact_match": "average_exact_match",
            "token_f1": "average_token_f1",
            "semantic_similarity": "average_semantic_similarity",
            "support_ratio": "average_support_ratio",
            "rouge1": "average_rouge1",
            "rouge2": "average_rouge2",
            "rougeL": "average_rougeL",
        }

        metric_values = {
            key: [] for key in evaluation_keys
        }

        judge_records = []

        for record in records:
            evaluation = record.get("evaluation", {})

            # Direct QA metrics.
            for key in ("exact_match", "token_f1", "semantic_similarity"):
                value = evaluation.get(key)

                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    metric_values[key].append(value)

            # Grounding metrics.
            grounding = evaluation.get("grounding", {})

            if isinstance(grounding, dict):
                value = grounding.get("support_ratio")

                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    metric_values["support_ratio"].append(value)

            # Summarization metrics.
            summarization = evaluation.get("summarization", {})

            if isinstance(summarization, dict):
                for key in ("rouge1", "rouge2", "rougeL"):
                    value = summarization.get(key)

                    if isinstance(value, (int, float)) and not isinstance(value, bool):
                        metric_values[key].append(value)

            # LLM Judge metrics.
            judge = evaluation.get("llm_judge", {})

            judge_fields = (
                "correctness",
                "relevance",
                "faithfulness",
                "completeness",
            )

            if (
                isinstance(judge, dict)
                and judge.get("status") != "failed"
                and all(
                    isinstance(judge.get(key), int)
                    and not isinstance(judge.get(key), bool)
                    and 0 <= judge[key] <= 10
                    for key in judge_fields
                )
            ):
                judge_records.append(judge)

        for key, values in metric_values.items():
            if values:
                summary[evaluation_keys[key]] = round(
                    sum(values) / len(values), 4
                )

        # Aggregate judge scores, excluding failed judge evaluations.
        if judge_records:
            judge_summary = {}

            for key in (
                "correctness",
                "relevance",
                "faithfulness",
                "completeness",
            ):
                scores = [record[key] for record in judge_records]

                judge_summary[f"average_{key}"] = round(
                    sum(scores) / len(scores), 2
                )

            judge_summary["average_score"] = round(
                sum(
                    sum(record[key] for key in (
                        "correctness",
                        "relevance",
                        "faithfulness",
                        "completeness",
                    )) / 4
                    for record in judge_records
                ) / len(judge_records),
                2,
            )

            judge_summary["successful_judge_evaluations"] = len(
                judge_records
            )

            summary["llm_judge"] = judge_summary

        summaries.append(summary)

    return summaries
