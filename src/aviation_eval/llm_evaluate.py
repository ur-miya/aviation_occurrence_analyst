
import csv
import json

from collections import Counter
from pathlib import Path
from statistics import mean

from aviation_eval.adapters import (
    load_golden,
    load_predictions,
    get_reference_factors,
    validate_prediction_coverage,
)

from aviation_eval.evaluate import (
    CorpusEvidence,
    evaluate_evidence,
    evaluate_query,
    read_raw_predictions,
    summarize_system,
    write_json,
)

from aviation_eval.judge_cache import JudgeCache

from aviation_eval.semantic_matching import (
    semantic_factor_metrics,
)


SUPPORT_LABELS = [
    "supported",
    "partially_supported",
    "unsupported",
    "contradicted",
]


def safe_mean(values):

    values = [
        value for value in values
        if value is not None
    ]

    return mean(values) if values else None


# ==========================================
# Evidence support and groundedness
# ==========================================

def judge_evidence(
    factors,
    corpus,
    query_id,
    cache,
):

    deterministic = evaluate_evidence(
        factors,
        corpus,
        query_id,
    )

    results = []

    for factor, item in zip(
        factors,
        deterministic,
    ):

        result = dict(item)

        result.update({
            "support": None,
            "support_rationale": None,
            "grounded": None,
            "judge_failed": False,
        })

        if not item["historical"]:

            result["excluded_reason"] = (
                "Nonhistorical attribution"
            )

            results.append(result)
            continue

        if not item["evidence_available"]:

            result["support"] = "unsupported"
            result["support_rationale"] = (
                "No evidence supplied."
            )
            result["grounded"] = False

            results.append(result)
            continue

        verdict = cache.evidence_support(
            report_id=factor.report_id,
            factor=factor.factor,
            evidence=factor.evidence,
        )

        if verdict is None:

            result["judge_failed"] = True

        else:

            result["support"] = verdict.support

            result["support_rationale"] = (
                verdict.rationale
            )

        # Strict groundedness requires BOTH
        # authenticity and full semantic support.
        if item["authentic"] is False:

            result["grounded"] = False

        elif (
            item["authentic"] is True
            and verdict is not None
        ):

            result["grounded"] = (
                verdict.support == "supported"
            )

        results.append(result)

    return results


# ==========================================
# Aggregate semantic and evidence metrics
# ==========================================

def summarize_llm_metrics(summary, rows):

    semantic = [
        row["semantic"]
        for row in rows
        if row.get("semantic") is not None
    ]

    complete = [
        item for item in semantic
        if item["complete"]
    ]

    all_complete = (
        len(semantic) == len(complete)
    )

    summary.update({
        "semantic_eligible_queries": len(semantic),
        "semantic_completed_queries": len(complete),
        "semantic_failed_pairs": sum(
            item["failed_pairs"]
            for item in semantic
        ),
        "semantic_factor_precision": (
            safe_mean([
                item["precision"]
                for item in semantic
            ])
            if all_complete else None
        ),
        "semantic_factor_recall": (
            safe_mean([
                item["recall"]
                for item in semantic
            ])
            if all_complete else None
        ),
        "semantic_factor_f1": (
            safe_mean([
                item["f1"]
                for item in semantic
            ])
            if all_complete else None
        ),
        "semantic_f1_lower_bound": safe_mean([
            item["f1_lower_bound"]
            for item in semantic
        ]),
        "semantic_f1_upper_bound": safe_mean([
            item["f1_upper_bound"]
            for item in semantic
        ]),
    })

    evidence = [
        item
        for row in rows
        for item in row.get(
            "judged_evidence", []
        )
        if item["historical"]
    ]

    judged = [
        item for item in evidence
        if item["support"] is not None
    ]

    counts = Counter(
        item["support"]
        for item in judged
    )

    grounded_known = [
        item for item in evidence
        if item["grounded"] is not None
    ]

    summary.update({
        "historical_evidence_count": len(evidence),
        "evidence_judged_count": len(judged),
        "evidence_failed_count": sum(
            item["judge_failed"]
            for item in evidence
        ),
        "evidence_judgment_coverage": (
            len(judged) / len(evidence)
            if evidence else None
        ),
        "evidence_support_counts": {
            label: counts.get(label, 0)
            for label in SUPPORT_LABELS
        },
        "evidence_support": (
            counts["supported"] / len(judged)
            if judged else None
        ),
        "evidence_partial_support": (
            counts["partially_supported"]
            / len(judged)
            if judged else None
        ),
        "evidence_unsupported": (
            counts["unsupported"] / len(judged)
            if judged else None
        ),
        "evidence_contradicted": (
            counts["contradicted"] / len(judged)
            if judged else None
        ),
        "evidence_groundedness": (
            safe_mean([
                item["grounded"]
                for item in grounded_known
            ])
            if len(grounded_known) == len(evidence)
            else None
        ),
        "groundedness_unknown_count": (
            len(evidence) - len(grounded_known)
        ),
    })

    return summary


# ==========================================
# Judge resource consumption
# ==========================================

def judge_usage(trace_path):

    trace_path = Path(trace_path)

    traces = []

    if trace_path.exists():

        with trace_path.open(
            "r", encoding="utf-8"
        ) as f:

            for line in f:

                if not line.strip():
                    continue

                try:
                    traces.append(json.loads(line))
                except json.JSONDecodeError:
                    continue

    usage_traces = [
        row for row in traces
        if row.get("usage_available")
    ]

    prompt_tokens = sum(
        row.get("prompt_tokens", 0)
        for row in usage_traces
    )

    completion_tokens = sum(
        row.get("completion_tokens", 0)
        for row in usage_traces
    )

    return {
        "total_traced_calls": len(traces),
        "schema_valid_calls": sum(
            bool(row.get("schema_valid"))
            for row in traces
        ),
        "usage_available_calls": len(usage_traces),
        "recorded_prompt_tokens": prompt_tokens,
        "recorded_completion_tokens": completion_tokens,
        "recorded_total_tokens": (
            prompt_tokens + completion_tokens
        ),
        "mean_latency_ms": safe_mean([
            row.get("wall_latency_ms")
            for row in traces
        ]),
        "total_latency_seconds": sum(
            row.get("wall_latency_ms") or 0
            for row in traces
        ) / 1000,
        "estimated_cost_usd": None,
    }


# ==========================================
# Main LLM evaluation
# ==========================================

def run_llm_evaluation(
    config,
    corpus_path,
    output_dir,
    systems=None,
    query_ids=None,
    limit=None,
    cache_dir=None,
):

    systems = systems or [
        "B0", "B1", "V1", "V2"
    ]

    output_dir = Path(output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    cache_dir = Path(
        cache_dir or output_dir
    )

    golden = load_golden(
        config.golden_path
    )

    if query_ids is None:

        query_ids = list(golden)

    else:

        query_ids = list(
            dict.fromkeys(query_ids)
        )

        unknown = set(query_ids) - set(golden)

        if unknown:

            raise ValueError(
                f"Unknown query IDs: {sorted(unknown)}"
            )

    if limit is not None:

        query_ids = query_ids[:limit]

    if not query_ids:

        raise ValueError("No queries selected")

    predictions = {}
    raw_predictions = {}

    for system in systems:

        path = config.prediction_paths[system]

        predictions[system] = load_predictions(
            path,
            system,
        )

        validate_prediction_coverage(
            golden,
            predictions[system],
        )

        raw_predictions[system] = (
            read_raw_predictions(path)
        )

    report_ids = {
        factor.report_id
        for system in systems
        for query_id in query_ids
        for factor in predictions[
            system
        ][query_id].factors
        if factor.report_id not in {
            "QUERY",
            "UNATTRIBUTED",
            query_id,
        }
    }

    corpus = CorpusEvidence(
        corpus_path,
        report_ids,
    )

    print("Queries:", len(query_ids))
    print("Systems:", systems)
    print("Loaded reports:", len(corpus.reports))
    print("Missing reports:", len(corpus.missing_ids))

    write_json(
        output_dir / "evaluation_config.json",
        {
            "judge_model": config.model,
            "judge_base_url": config.base_url,
            "temperature": config.temperature,
            "max_tokens": config.max_tokens,
            "golden_path": str(config.golden_path),
            "corpus_path": str(corpus_path),
            "systems": systems,
            "query_ids": query_ids,
            "cache_dir": str(cache_dir),
            "missing_report_ids": corpus.missing_ids,
        },
    )

    cache = JudgeCache(
        config,
        cache_dir,
    )

    summaries = []

    for system in systems:

        print(f"\nEvaluating {system}")

        rows = []

        per_query_path = (
            output_dir
            / f"{system.lower()}_per_query.jsonl"
        )

        with per_query_path.open(
            "w", encoding="utf-8"
        ) as f:

            for index, query_id in enumerate(
                query_ids,
                start=1,
            ):

                print(
                    f"[{system}] "
                    f"{index}/{len(query_ids)} "
                    f"{query_id}",
                    flush=True,
                )

                golden_row = golden[query_id]

                prediction = predictions[
                    system
                ][query_id]

                raw_row = raw_predictions[
                    system
                ][query_id]

                result = evaluate_query(
                    golden_row=golden_row,
                    prediction=prediction,
                    raw_row=raw_row,
                    system=system,
                    corpus=corpus,
                )

                result["semantic"] = None
                result["judged_evidence"] = []

                if system != "B0":

                    reference = get_reference_factors(
                        golden_row
                    )

                    human_refusal = golden_row[
                        "reference"
                    ].get("refusal", False)

                    if (
                        not human_refusal
                        and reference
                    ):

                        result["semantic"] = (
                            semantic_factor_metrics(
                                predicted=prediction.factors,
                                reference=reference,
                                cache=cache,
                            )
                        )

                    result["judged_evidence"] = (
                        judge_evidence(
                            factors=prediction.factors,
                            corpus=corpus,
                            query_id=query_id,
                            cache=cache,
                        )
                    )

                rows.append(result)

                f.write(
                    json.dumps(
                        result,
                        ensure_ascii=False,
                    ) + "\n"
                )

                f.flush()

                write_json(
                    output_dir / "progress.json",
                    {
                        "current_system": system,
                        "completed_queries": index,
                        "total_queries": len(query_ids),
                        **cache.statistics(),
                    },
                )

        summary = summarize_system(
            system,
            rows,
        )

        summary = summarize_llm_metrics(
            summary,
            rows,
        )

        if system == "B0":

            # Generation metrics are not applicable.
            for key in [
                "semantic_eligible_queries",
                "semantic_completed_queries",
                "semantic_failed_pairs",
                "historical_evidence_count",
                "evidence_judged_count",
                "evidence_failed_count",
                "evidence_support_counts",
                "groundedness_unknown_count",
            ]:

                summary[key] = None

        summaries.append(summary)

        write_json(
            output_dir
            / f"{system.lower()}_metrics.json",
            summary,
        )

        print(
            json.dumps(summary, indent=2)
        )

    write_json(
        output_dir / "comparison.json",
        summaries,
    )

    with (
        output_dir / "comparison.csv"
    ).open(
        "w",
        encoding="utf-8",
        newline="",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(
                summaries[0].keys()
            ),
        )

        writer.writeheader()
        writer.writerows(summaries)

    usage = judge_usage(
        cache_dir / "judge_traces.jsonl"
    )

    write_json(
        output_dir / "judge_usage.json",
        {
            "current_run_cache_statistics": (
                cache.statistics()
            ),
            "cumulative_trace_usage": usage,
        },
    )

    print("\nLLM evaluation completed.")

    print(
        json.dumps(
            cache.statistics(),
            indent=2,
        )
    )

    print("Output directory:", output_dir)

    return summaries
