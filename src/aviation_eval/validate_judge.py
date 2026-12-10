import json
from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
)

from aviation_eval.adapters import (
    load_golden,
    load_jsonl,
)

from aviation_eval.config import JudgeConfig
from aviation_eval.judge import AviationJudge
from aviation_eval.report_context import ReportContextLoader


LABELS = [
    "none",
    "partial",
    "full",
]

VALIDATION_MODES = {
    "narrative_only",
    "reference_context",
    "full_reference_context",
}


def calculate_validation_metrics(
    rows: list[dict],
) -> dict:

    if not rows:
        raise ValueError(
            "No validation examples"
        )

    y_true = [
        row["human_label"]
        for row in rows
    ]

    # Failed judge calls count as incorrect.
    y_pred = [
        row.get("judge_label") or "INVALID"
        for row in rows
    ]

    valid_count = sum(
        label in LABELS
        for label in y_pred
    )

    matrix_labels = LABELS + ["INVALID"]

    majority_label = max(
        LABELS,
        key=y_true.count,
    )

    majority_predictions = [
        majority_label
    ] * len(y_true)

    return {
        "count": len(rows),

        "valid_predictions": valid_count,

        "failed_predictions": (
            len(rows) - valid_count
        ),

        "schema_validity": (
            valid_count / len(rows)
        ),

        "accuracy": float(
            accuracy_score(y_true, y_pred)
        ),

        "macro_f1": float(
            f1_score(
                y_true,
                y_pred,
                labels=LABELS,
                average="macro",
                zero_division=0,
            )
        ),

        "weighted_f1": float(
            f1_score(
                y_true,
                y_pred,
                labels=LABELS,
                average="weighted",
                zero_division=0,
            )
        ),

        "cohen_kappa": float(
            cohen_kappa_score(
                y_true,
                y_pred,
                labels=matrix_labels,
            )
        ) if len(set(y_true + y_pred)) > 1 else None,

        "classification_report": (
            classification_report(
                y_true,
                y_pred,
                labels=LABELS,
                output_dict=True,
                zero_division=0,
            )
        ),

        "confusion_matrix_labels": matrix_labels,

        "confusion_matrix": confusion_matrix(
            y_true,
            y_pred,
            labels=matrix_labels,
        ).tolist(),

        "majority_baseline": {
            "label": majority_label,

            "accuracy": float(
                accuracy_score(
                    y_true,
                    majority_predictions,
                )
            ),

            "macro_f1": float(
                f1_score(
                    y_true,
                    majority_predictions,
                    labels=LABELS,
                    average="macro",
                    zero_division=0,
                )
            ),
        },
    }


def validate_sufficiency_judge(
    config: JudgeConfig,
    mode: str = "narrative_only",
    limit: int | None = None,
) -> dict:

    # ==========================================
    # 1. Validate experiment configuration
    # ==========================================

    if mode not in VALIDATION_MODES:
        raise ValueError(
            f"Unknown validation mode: {mode}. "
            f"Expected one of "
            f"{sorted(VALIDATION_MODES)}"
        )

    if limit is not None and limit <= 0:
        raise ValueError(
            "limit must be positive"
        )

    golden = load_golden(
        config.golden_path
    )

    rows = list(golden.values())

    if limit is not None:
        rows = rows[:limit]

    if not rows:
        raise ValueError(
            "No examples selected for validation"
        )

    # ==========================================
    # 2. Prepare output paths
    # ==========================================

    output_dir = (
        config.output_dir / mode
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    prediction_path = (
        output_dir
        / "judge_validation_predictions.jsonl"
    )

    trace_path = (
        output_dir
        / "judge_validation_traces.jsonl"
    )

    metrics_path = (
        output_dir
        / "judge_validation_metrics.json"
    )

    errors_path = (
        output_dir
        / "judge_validation_errors.json"
    )

    output_paths = [
        prediction_path,
        trace_path,
        metrics_path,
        errors_path,
    ]

    if any(path.exists() for path in output_paths):
        raise FileExistsError(
            f"Validation output already exists in "
            f"{output_dir}. "
            f"Use a new output directory."
        )

    # ==========================================
    # 3. Load original investigation context
    # ==========================================

    report_context_loader = None
    original_contexts = {}

    if mode == "full_reference_context":

        selected_ids = {
            row["id"]
            for row in rows
        }

        print(
            "\nLoading original investigation context..."
        )

        report_context_loader = ReportContextLoader(
            report_ids=selected_ids
        )

        # Validate all selected contexts before
        # making any LLM calls.
        for query_id in sorted(selected_ids):

            original_contexts[query_id] = (
                report_context_loader.get_context(
                    query_id
                )
            )

        print(
            "Loaded original investigation context for",
            len(original_contexts),
            "reports."
        )

    # ==========================================
    # 4. Initialize judge
    # ==========================================

    judge = AviationJudge(
        config=config,
        trace_path=trace_path,
    )

    results = []

    print("\n" + "=" * 60)
    print("SUFFICIENCY JUDGE VALIDATION")
    print("=" * 60)
    print("Model:", config.model)
    print("Mode:", mode)
    print("Dataset:", config.golden_path)
    print("Examples:", len(rows))
    print("Output:", output_dir)
    print("=" * 60 + "\n")

    # ==========================================
    # 5. Evaluate selected examples
    # ==========================================

    for index, row in enumerate(rows, 1):

        query_id = row["id"]

        reference = row["reference"]

        human_label = reference[
            "insufficient_evidence_status"
        ]

        if human_label not in LABELS:
            raise ValueError(
                f"Invalid human label: {human_label}"
            )

        # Human labels and their rationales
        # are never included in the judge input.

        investigation_evidence = None

        # --------------------------------------
        # Mode A: narrative_only
        # --------------------------------------

        # No additional investigation evidence.
        # investigation_evidence remains None.

        # --------------------------------------
        # Mode B: reference_context
        # --------------------------------------

        if mode == "reference_context":

            ground_truth = (
                reference.get("query_ground_truth")
                or {}
            )

            investigation_evidence = {
                "probable_cause": ground_truth.get(
                    "probable_cause"
                ),

                "contributing_factors": (
                    ground_truth.get(
                        "contributing_factors",
                        [],
                    )
                ),
            }

        # --------------------------------------
        # Mode C: full_reference_context
        # --------------------------------------

        elif mode == "full_reference_context":

            investigation_evidence = (
                original_contexts[query_id]
            )

        # --------------------------------------
        # Initialize prediction record
        # --------------------------------------

        result = {
            "query_id": query_id,
            "human_label": human_label,
            "judge_label": None,
            "judge_rationale": None,
            "correct": False,
            "mode": mode,
        }

        try:

            verdict = judge.judge_sufficiency(
                query_id=query_id,

                narrative=row["input"]["narrative"],

                metadata=row["input"].get(
                    "metadata", {}
                ),

                investigation_evidence=(
                    investigation_evidence
                ),
            )

            result["judge_label"] = (
                verdict.insufficient_evidence_status
            )

            result["judge_rationale"] = (
                verdict.rationale
            )

            result["correct"] = (
                human_label
                == result["judge_label"]
            )

        except Exception as exc:

            result["error"] = str(exc)

            result["error_type"] = (
                type(exc).__name__
            )

        results.append(result)

        # Save each prediction immediately.
        with prediction_path.open(
            "a",
            encoding="utf-8",
        ) as f:

            f.write(
                json.dumps(
                    result,
                    ensure_ascii=False,
                )
                + "\n"
            )

        print(
            f"[{index}/{len(rows)}] "
            f"{query_id} | "
            f"human={human_label} | "
            f"judge={result['judge_label']} | "
            f"correct={result['correct']}"
        )

    # ==========================================
    # 6. Calculate validation metrics
    # ==========================================

    metrics = calculate_validation_metrics(
        results
    )

    metrics["mode"] = mode
    metrics["judge_model"] = config.model
    metrics["dataset_path"] = str(
        config.golden_path
    )

    # ==========================================
    # 7. Aggregate model usage
    # ==========================================

    traces = (
        load_jsonl(trace_path)
        if trace_path.exists()
        else []
    )

    metrics["llm_usage"] = {
        "calls": len(traces),

        "prompt_tokens": sum(
            t.get("prompt_tokens", 0)
            for t in traces
        ),

        "completion_tokens": sum(
            t.get("completion_tokens", 0)
            for t in traces
        ),

        "mean_wall_latency_ms": (
            sum(
                t["wall_latency_ms"]
                for t in traces
            ) / len(traces)
        ) if traces else None,

        # No monetary tariff is currently known.
        "cost_usd": None,
    }

    metrics["llm_usage"]["total_tokens"] = (
        metrics["llm_usage"]["prompt_tokens"]
        + metrics["llm_usage"]["completion_tokens"]
    )

    # ==========================================
    # 8. Save evaluation metrics
    # ==========================================

    metrics_path.write_text(
        json.dumps(
            metrics,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    # ==========================================
    # 9. Save incorrectly classified examples
    # ==========================================

    errors = [
        row
        for row in results
        if not row["correct"]
    ]

    errors_path.write_text(
        json.dumps(
            errors,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    # ==========================================
    # 10. Print final summary
    # ==========================================

    print("\n" + "=" * 60)
    print("VALIDATION RESULTS")
    print("=" * 60)

    print("Mode:", mode)
    print("Examples:", metrics["count"])

    print(
        "Accuracy:",
        f"{metrics['accuracy']:.4f}"
    )

    print(
        "Macro F1:",
        f"{metrics['macro_f1']:.4f}"
    )

    print(
        "Weighted F1:",
        f"{metrics['weighted_f1']:.4f}"
    )

    print(
        "Cohen's kappa:",
        metrics["cohen_kappa"]
    )

    print(
        "Schema validity:",
        f"{metrics['schema_validity']:.4f}"
    )

    print(
        "Incorrect predictions:",
        len(errors)
    )

    print("\nPer-class recall:")

    for label in LABELS:

        recall = metrics[
            "classification_report"
        ][label]["recall"]

        print(
            f"  {label}: {recall:.4f}"
        )

    print("\nResults saved to:", output_dir)

    return metrics