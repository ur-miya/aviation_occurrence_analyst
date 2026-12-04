import csv
import json
import math
import re

from statistics import mean


def norm(text):
    """Normalize factor labels for exact-match evaluation."""

    text = text.lower().strip()

    for dash in (
        "\u2010",
        "\u2011",
        "\u2012",
        "\u2013",
        "\u2014",
        "\u2212"
    ):
        text = text.replace(dash, "-")

    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"\s*-\s*", "-", text)

    return text


def f1(expected, predicted):
    """Set-based exact-match F1."""

    if not expected and not predicted:
        return 1.0

    return (
        2 * len(expected & predicted)
        / (len(expected) + len(predicted))
    )


def avg(values):
    values = [
        value for value in values
        if value is not None
    ]

    return mean(values) if values else None


def ratio(numerator, denominator):
    return (
        numerator / denominator
        if denominator
        else None
    )


def recall_at_k(relevant, retrieved):
    if not relevant:
        return None

    return len(
        relevant & set(retrieved)
    ) / len(relevant)


def ndcg_at_k(relevant, retrieved, k):
    if not relevant:
        return None

    dcg = sum(
        int(report_id in relevant)
        / math.log2(position + 2)
        for position, report_id
        in enumerate(retrieved[:k])
    )

    idcg = sum(
        1 / math.log2(position + 2)
        for position
        in range(min(k, len(relevant)))
    )

    return ratio(dcg, idcg)


def evaluate(records, predpath, out, k=5):

    prediction_list = [
        json.loads(line)
        for line in predpath.read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]

    predictions = {
        prediction["id"]: prediction
        for prediction in prediction_list
    }

    if len(predictions) != len(prediction_list):
        raise ValueError(
            "Duplicate prediction IDs"
        )

    golden_ids = [
        record["id"] for record in records
    ]

    if len(golden_ids) != len(set(golden_ids)):
        raise ValueError(
            "Duplicate golden-set IDs"
        )

    if set(predictions) != set(golden_ids):
        raise ValueError(
            "Prediction coverage mismatch"
        )

    rows = []

    for record in records:

        rid = record["id"]
        prediction = predictions[rid]
        reference = record["reference"]

        response = prediction.get("response")
        success = response is not None

        response = response or {}

        expected_refusal = reference["refusal"]

        predicted_refusal = (
            response.get("refusal")
            if success
            else None
        )

        reference_cases = reference["similar_cases"]

        relevant = {
            case["report_id"]
            for case in reference_cases
        }

        retrieved = prediction["retrieved"][:k]

        if rid in retrieved:
            raise ValueError(
                f"Self-retrieval detected: {rid}"
            )

        if len(retrieved) != len(set(retrieved)):
            raise ValueError(
                f"Duplicate retrieved IDs: {rid}"
            )

        retrieval_eligible = (
            bool(relevant)
            and not expected_refusal
        )

        expected_factors = {
            (
                case["report_id"],
                norm(factor["factor"])
            )
            for case in reference_cases
            for factor in case[
                "contributing_factors"
            ]
        }

        predicted_factors = {
            (
                case["report_id"],
                norm(factor["factor"])
            )
            for case in response.get(
                "similar_cases", []
            )
            for factor in case[
                "contributing_factors"
            ]
        }

        expected_names = {
            factor
            for _, factor in expected_factors
        }

        named_predictions = {
            item
            for item in predicted_factors
            if item[1] in expected_names
        }

        # Evaluate extraction separately from refusal.
        factor_eligible = (
            not expected_refusal
            and bool(expected_factors)
        )

        attributed_f1 = (
            f1(expected_factors, predicted_factors)
            if factor_eligible
            else None
        )

        # Retain the original all-query metric for
        # comparison with previous V1 smoke tests.
        legacy_f1 = (
            f1(expected_factors, predicted_factors)
            if success
            else 0.0
        )

        # End-to-end per-case F1:
        # missed relevant reports receive zero.
        per_case_scores = []

        if retrieval_eligible:

            for report_id in sorted(relevant):

                expected_case = {
                    item
                    for item in expected_factors
                    if item[0] == report_id
                }

                predicted_case = {
                    item
                    for item in predicted_factors
                    if item[0] == report_id
                }

                if expected_case:
                    per_case_scores.append(
                        f1(
                            expected_case,
                            predicted_case
                        )
                    )

        # Conditional extraction quality for
        # relevant reports actually retrieved.
        retrieved_case_scores = []

        if retrieval_eligible:

            for report_id in sorted(
                relevant & set(retrieved)
            ):

                expected_case = {
                    item
                    for item in expected_factors
                    if item[0] == report_id
                }

                predicted_case = {
                    item
                    for item in predicted_factors
                    if item[0] == report_id
                }

                if expected_case:
                    retrieved_case_scores.append(
                        f1(
                            expected_case,
                            predicted_case
                        )
                    )

        attribution_accuracy = (
            ratio(
                len(
                    expected_factors
                    & named_predictions
                ),
                len(named_predictions)
            )
            if factor_eligible
            else None
        )

        covered_reports = {
            report_id
            for report_id, _
            in predicted_factors
        }

        citations = prediction.get(
            "citation_stats", {}
        )

        prompt_tokens = prediction.get(
            "prompt_tokens"
        )

        completion_tokens = prediction.get(
            "completion_tokens"
        )

        total_tokens = (
            prompt_tokens + completion_tokens
            if prompt_tokens is not None
            and completion_tokens is not None
            else None
        )

        row = {
            "id": rid,

            "response_success": int(success),

            "retrieval_eligible": int(
                retrieval_eligible
            ),

            "factor_eligible": int(
                factor_eligible
            ),

            "recall": (
                recall_at_k(relevant, retrieved)
                if retrieval_eligible
                else None
            ),

            "ndcg": (
                ndcg_at_k(relevant, retrieved, k)
                if retrieval_eligible
                else None
            ),

            "attributed_f1": attributed_f1,

            "legacy_attributed_f1_all_queries": (
                legacy_f1
            ),

            "per_case_f1": avg(
                per_case_scores
            ),

            "retrieved_case_f1": avg(
                retrieved_case_scores
            ),

            "attribution_accuracy": (
                attribution_accuracy
            ),

            "coverage": ratio(
                len(
                    covered_reports
                    & set(retrieved)
                ),
                len(retrieved)
            ),

            "expected_refusal": int(
                expected_refusal
            ),

            "predicted_refusal": (
                int(predicted_refusal)
                if predicted_refusal is not None
                else None
            ),

            "refusal_correct": int(
                success
                and predicted_refusal
                == expected_refusal
            ),

            "schema_valid": int(
                prediction.get(
                    "schema_valid", False
                )
            ),

            "raw_json_valid": (
                int(prediction["raw_json_valid"])
                if "raw_json_valid" in prediction
                else None
            ),

            "format_normalized": (
                int(prediction["format_normalized"])
                if "format_normalized" in prediction
                else None
            ),

            "final_schema_valid": int(
                prediction.get(
                    "final_schema_valid",
                    success
                )
            ),

            "guardrail_triggered": (
                int(
                    prediction[
                        "guardrail_triggered"
                    ]
                )
                if "guardrail_triggered"
                in prediction
                else None
            ),

            "citation_total": citations.get(
                "total", 0
            ),

            "citation_valid": citations.get(
                "valid", 0
            ),

            "citation_invalid": (
                citations.get("total", 0)
                - citations.get("valid", 0)
            ),

            "latency_ms": prediction.get(
                "latency_ms"
            ),

            "retrieval_ms": prediction.get(
                "retrieval_ms"
            ),

            "lookup_ms": prediction.get(
                "lookup_ms"
            ),

            "prompt_tokens": prompt_tokens,

            "completion_tokens": completion_tokens,

            "total_tokens": total_tokens,

            "uncertainty_correct": (
                int(
                    success
                    and response.get("uncertainty")
                    == reference["uncertainty"]
                )
                if "uncertainty" in reference
                else None
            ),

            "insufficient_evidence_correct": (
                int(
                    success
                    and response.get(
                        "insufficient_evidence_status"
                    )
                    == reference[
                        "insufficient_evidence_status"
                    ]
                )
                if "insufficient_evidence_status"
                in reference
                else None
            )
        }

        rows.append(row)

    if not rows:
        raise ValueError("No evaluation records")

    # Aggregate query-level metrics.
    excluded_columns = {
        "id",
        "expected_refusal",
        "predicted_refusal",
        "retrieval_eligible",
        "factor_eligible"
    }

    metrics = {
        key: avg([
            row[key] for row in rows
        ])
        for key in rows[0]
        if key not in excluded_columns
    }

    metrics["count"] = len(rows)

    metrics["retrieval_eligible_count"] = sum(
        row["retrieval_eligible"]
        for row in rows
    )

    metrics["factor_eligible_count"] = sum(
        row["factor_eligible"]
        for row in rows
    )

    metrics["retrieved_case_f1_count"] = sum(
        row["retrieved_case_f1"] is not None
        for row in rows
    )

    metrics["attribution_accuracy_count"] = sum(
        row["attribution_accuracy"] is not None
        for row in rows
    )

    metrics["successful_responses"] = sum(
        row["response_success"]
        for row in rows
    )

    metrics["failed_responses"] = (
        len(rows)
        - metrics["successful_responses"]
    )

    # Citation totals and micro-averaged validity.
    metrics["citations_total"] = sum(
        row["citation_total"]
        for row in rows
    )

    metrics["citations_valid"] = sum(
        row["citation_valid"]
        for row in rows
    )

    metrics["citations_invalid"] = sum(
        row["citation_invalid"]
        for row in rows
    )

    metrics["citation_validity"] = ratio(
        metrics["citations_valid"],
        metrics["citations_total"]
    )

    # Refusal evaluation.
    positive_rows = [
        row for row in rows
        if row["expected_refusal"] == 1
    ]

    negative_rows = [
        row for row in rows
        if row["expected_refusal"] == 0
    ]

    true_positive = sum(
        row["predicted_refusal"] == 1
        for row in positive_rows
    )

    false_positive = sum(
        row["predicted_refusal"] == 1
        for row in negative_rows
    )

    true_negative = sum(
        row["predicted_refusal"] == 0
        for row in negative_rows
    )

    false_negative = sum(
        row["predicted_refusal"] == 0
        for row in positive_rows
    )

    metrics["refusal_evaluation"] = {
        "expected_refusals": len(positive_rows),

        "expected_non_refusals": len(
            negative_rows
        ),

        "true_positive": true_positive,

        "true_negative": true_negative,

        "false_positive": false_positive,

        "false_negative": false_negative,

        "failed_responses": (
            metrics["failed_responses"]
        ),

        "accuracy": metrics["refusal_correct"],

        "refusal_recall": ratio(
            true_positive,
            len(positive_rows)
        ),

        "refusal_precision": ratio(
            true_positive,
            true_positive + false_positive
        ),

        "false_refusal_rate": ratio(
            false_positive,
            len(negative_rows)
        ),

        "non_refusal_success_rate": ratio(
            true_negative,
            len(negative_rows)
        )
    }

    # Token consumption.
    metrics["token_usage"] = {
        "total_prompt_tokens": sum(
            row["prompt_tokens"] or 0
            for row in rows
        ),

        "total_completion_tokens": sum(
            row["completion_tokens"] or 0
            for row in rows
        ),

        "total_tokens": sum(
            row["total_tokens"] or 0
            for row in rows
        ),

        "queries_with_token_usage": sum(
            row["total_tokens"] is not None
            for row in rows
        )
    }

    # ITMO endpoint is provided for course use.
    # Monetary infrastructure cost is not measured.
    metrics["cost"] = {
        "provider": "ITMO course LLM endpoint",
        "monetary_cost": None,
        "note": (
            "No per-token monetary tariff supplied. "
            "Token consumption reported separately."
        )
    }

    out.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    out.write_text(
        json.dumps(
            metrics,
            indent=2,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    csv_path = out.parent / "v1_per_query.csv"

    with csv_path.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as handle:

        writer = csv.DictWriter(
            handle,
            fieldnames=rows[0].keys()
        )

        writer.writeheader()
        writer.writerows(rows)

    return metrics
