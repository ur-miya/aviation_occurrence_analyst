
import json
import csv
import argparse

from pathlib import Path
from collections import Counter
from statistics import mean

from aviation_eval.evaluate import normalize_factor


SYSTEMS = ["B0", "B1", "V1", "V2"]


def load_jsonl(path):

    with Path(path).open(
        encoding="utf-8-sig"
    ) as f:

        return [
            json.loads(line)
            for line in f
            if line.strip()
        ]


def write_json(path, data):

    Path(path).write_text(
        json.dumps(
            data,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )


def write_csv(path, rows):

    if not rows:
        return

    fields = list(
        dict.fromkeys(
            key
            for row in rows
            for key in row
        )
    )

    with Path(path).open(
        "w",
        encoding="utf-8-sig",
        newline="",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fields,
        )

        writer.writeheader()
        writer.writerows(rows)


def safe_divide(a, b):

    return a / b if b else None


def index_rows(rows, key):

    result = {}

    for row in rows:

        value = row[key]

        if value in result:
            raise ValueError(
                f"Duplicate ID: {value}"
            )

        result[value] = row

    return result


def reference_factor_keys(golden_row):

    factors = set()

    for case in golden_row["reference"].get(
        "similar_cases", []
    ):

        report_id = case["report_id"]

        for item in case.get(
            "contributing_factors", []
        ):

            factors.add(
                (
                    report_id,
                    normalize_factor(item["factor"]),
                )
            )

    return factors


def predicted_factor_keys(row):

    return {
        (
            item["report_id"],
            normalize_factor(item["factor"]),
        )
        for item in row["evidence_results"]
    }


def analyze_retrieval(rows):

    errors = []

    for row in rows:

        if row["recall_at_5"] is None:
            continue

        retrieved = set(row["retrieved"][:5])
        relevant = set(row["relevant"])

        hits = retrieved & relevant
        missed = relevant - retrieved
        unannotated = retrieved - relevant

        errors.append({
            "system": row["system"],
            "query_id": row["query_id"],
            "retrieved_count": len(retrieved),
            "reference_count": len(relevant),
            "retrieval_hits": len(hits),
            "missed_reference_reports": len(missed),
            "unannotated_retrieved_reports": len(
                unannotated
            ),
            "recall_at_5": row["recall_at_5"],
            "ndcg_at_5": row["ndcg_at_5"],
            "retrieved_ids": ";".join(
                row["retrieved"][:5]
            ),
            "matched_ids": ";".join(sorted(hits)),
            "missed_ids": ";".join(sorted(missed)),
            "unannotated_ids": ";".join(
                sorted(unannotated)
            ),
            "zero_recall": len(hits) == 0,
        })

    return errors


def summarize_retrieval(rows):

    total_reference = sum(
        r["reference_count"] for r in rows
    )

    total_hits = sum(
        r["retrieval_hits"] for r in rows
    )

    return {
        "eligible_queries": len(rows),

        "zero_recall_queries": sum(
            r["zero_recall"] for r in rows
        ),

        "nonzero_recall_queries": sum(
            r["retrieval_hits"] > 0
            for r in rows
        ),

        "perfect_recall_queries": sum(
            r["recall_at_5"] == 1.0
            for r in rows
        ),

        "total_reference_report_occurrences":
            total_reference,

        "total_retrieved_reference_occurrences":
            total_hits,

        "total_missed_reference_occurrences":
            total_reference - total_hits,

        "macro_recall_at_5": mean(
            r["recall_at_5"] for r in rows
        ) if rows else None,

        "micro_recall_at_5": safe_divide(
            total_hits,
            total_reference,
        ),

        "macro_ndcg_at_5": mean(
            r["ndcg_at_5"] for r in rows
        ) if rows else None,
    }


def compare_retrieval(all_rows):

    comparisons = []

    pairs = [
        ("B0", "B1"),
        ("B0", "V1"),
        ("B0", "V2"),
        ("V1", "V2"),
    ]

    for baseline, candidate in pairs:

        for query_id, old in all_rows[
            baseline
        ].items():

            new = all_rows[candidate][query_id]

            if old["recall_at_5"] is None:
                continue

            if new["recall_at_5"] is None:
                raise ValueError(
                    f"Eligibility mismatch: {query_id}"
                )

            delta = (
                new["recall_at_5"]
                - old["recall_at_5"]
            )

            if delta > 1e-10:
                status = "improved"

            elif delta < -1e-10:
                status = "regressed"

            else:
                status = "unchanged"

            old_hits = (
                set(old["retrieved"][:5])
                & set(old["relevant"])
            )

            new_hits = (
                set(new["retrieved"][:5])
                & set(new["relevant"])
            )

            comparisons.append({
                "baseline": baseline,
                "candidate": candidate,
                "query_id": query_id,
                "baseline_recall":
                    old["recall_at_5"],
                "candidate_recall":
                    new["recall_at_5"],
                "recall_delta": delta,
                "ndcg_delta": (
                    new["ndcg_at_5"]
                    - old["ndcg_at_5"]
                ),
                "status": status,
                "gained_relevant_ids": ";".join(
                    sorted(new_hits - old_hits)
                ),
                "lost_relevant_ids": ";".join(
                    sorted(old_hits - new_hits)
                ),
                "identical_rankings": (
                    old["retrieved"][:5]
                    == new["retrieved"][:5]
                ),
            })

    return comparisons


def analyze_factors(rows, golden):

    results = []
    detailed_misses = []

    for row in rows:

        if row["exact_factor_f1"] is None:
            continue

        query_id = row["query_id"]

        references = reference_factor_keys(
            golden[query_id]
        )

        predictions = predicted_factor_keys(row)

        retrieved = set(row["retrieved"][:5])

        accessible = {
            key for key in references
            if key[0] in retrieved
        }

        inaccessible = references - accessible

        matched = references & predictions

        matched_accessible = matched & accessible

        matched_outside_retrieval = (
            matched - accessible
        )

        retrieval_misses = (
            inaccessible - matched
        )

        generation_misses = (
            accessible - matched
        )

        false_positives = (
            predictions - references
        )

        # Reconcile with the common evaluator.
        if len(matched) != row["exact_tp"]:
            raise ValueError(
                f"Exact TP mismatch: "
                f"{row['system']} {query_id}"
            )

        if len(false_positives) != row["exact_fp"]:
            raise ValueError(
                f"Exact FP mismatch: "
                f"{row['system']} {query_id}"
            )

        if (
            len(retrieval_misses)
            + len(generation_misses)
            != row["exact_fn"]
        ):
            raise ValueError(
                f"Exact FN mismatch: "
                f"{row['system']} {query_id}"
            )

        assert (
            len(matched)
            + len(retrieval_misses)
            + len(generation_misses)
            == len(references)
        )

        results.append({
            "system": row["system"],
            "query_id": query_id,

            "reference_factors": len(references),

            "predicted_unique_factors":
                len(predictions),

            "accessible_reference_factors":
                len(accessible),

            "inaccessible_reference_factors":
                len(inaccessible),

            "exact_matches": len(matched),

            "matched_accessible_factors":
                len(matched_accessible),

            "matched_outside_retrieval":
                len(matched_outside_retrieval),

            "retrieval_stage_misses":
                len(retrieval_misses),

            "generation_stage_exact_misses":
                len(generation_misses),

            "unmatched_predictions":
                len(false_positives),

            "factor_retrieval_ceiling":
                safe_divide(
                    len(accessible),
                    len(references),
                ),

            "conditional_exact_recall":
                safe_divide(
                    len(matched_accessible),
                    len(accessible),
                ),

            "exact_f1": row["exact_factor_f1"],

            "semantic_f1_exploratory": (
                row["semantic"]["f1"]
                if row.get("semantic")
                else None
            ),
        })

        categories = [
            (
                "reference_report_not_retrieved",
                retrieval_misses,
            ),
            (
                "retrieved_but_no_exact_factor_match",
                generation_misses,
            ),
            (
                "prediction_not_in_reference",
                false_positives,
            ),
        ]

        for category, keys in categories:

            for report_id, factor in sorted(keys):

                detailed_misses.append({
                    "system": row["system"],
                    "query_id": query_id,
                    "report_id": report_id,
                    "factor": factor,
                    "category": category,
                })

    return results, detailed_misses


def summarize_factors(rows):

    keys = [
        "reference_factors",
        "predicted_unique_factors",
        "accessible_reference_factors",
        "inaccessible_reference_factors",
        "exact_matches",
        "matched_accessible_factors",
        "matched_outside_retrieval",
        "retrieval_stage_misses",
        "generation_stage_exact_misses",
        "unmatched_predictions",
    ]

    totals = {
        key: sum(row[key] for row in rows)
        for key in keys
    }

    missed = (
        totals["retrieval_stage_misses"]
        + totals["generation_stage_exact_misses"]
    )

    return {
        "eligible_queries": len(rows),

        **totals,

        "factor_retrieval_ceiling_micro":
            safe_divide(
                totals["accessible_reference_factors"],
                totals["reference_factors"],
            ),

        "conditional_exact_recall_micro":
            safe_divide(
                totals["matched_accessible_factors"],
                totals["accessible_reference_factors"],
            ),

        "retrieval_share_of_exact_misses":
            safe_divide(
                totals["retrieval_stage_misses"],
                missed,
            ),

        "generation_share_of_exact_misses":
            safe_divide(
                totals["generation_stage_exact_misses"],
                missed,
            ),

        "overall_exact_factor_recall_micro":
            safe_divide(
                totals["exact_matches"],
                totals["reference_factors"],
            ),
    }


def analyze_decisions(rows, golden):

    refusal_errors = []
    sufficiency_errors = []

    for row in rows:

        query_id = row["query_id"]

        gold = golden[query_id]

        reference = gold["reference"]

        base = {
            "system": row["system"],
            "query_id": query_id,
            "narrative": gold["input"]["narrative"],
            "metadata": gold["input"].get(
                "metadata", {}
            ),
            "retrieved": row["retrieved"],
        }

        if row["refusal_correct"] is False:

            predicted = row["predicted_refusal"]

            if predicted is None:
                error_type = "missing_decision"

            elif row["human_refusal"]:
                error_type = "false_negative"

            else:
                error_type = "false_positive"

            refusal_errors.append({
                **base,
                "error_type": error_type,
                "human_refusal":
                    row["human_refusal"],
                "predicted_refusal": predicted,
                "human_refusal_reason":
                    reference.get("refusal_reason"),
                "human_sufficiency":
                    row["human_sufficiency"],
                "predicted_sufficiency":
                    row["predicted_sufficiency"],
            })

        if row["sufficiency_correct"] is False:

            sufficiency_errors.append({
                **base,
                "human_sufficiency":
                    row["human_sufficiency"],
                "predicted_sufficiency":
                    row["predicted_sufficiency"],
                "human_reason": reference.get(
                    "insufficient_evidence_reason"
                ),
            })

    return refusal_errors, sufficiency_errors


def analyze_evidence(rows):

    authenticity_errors = []
    exploratory_judge_errors = []
    citation_errors = []

    for row in rows:

        base = {
            "system": row["system"],
            "query_id": row["query_id"],
        }

        for item in row["evidence_results"]:

            if not item["historical"]:
                continue

            if item["authentic"] is not True:

                authenticity_errors.append({
                    **base,
                    **item,
                })

        for item in row.get("judged_evidence", []):

            if item.get("support") in {
                "unsupported",
                "partially_supported",
                "contradicted",
            }:

                exploratory_judge_errors.append({
                    **base,
                    **item,
                    "evaluation_status":
                        "unvalidated_judge_label",
                })

        if (
            (row["citation_invalid"] or 0) > 0
            or row["guardrail_triggered"] is True
        ):

            citation_errors.append({
                **base,
                "citation_total":
                    row["citation_total"],
                "citation_valid":
                    row["citation_valid"],
                "citation_invalid":
                    row["citation_invalid"],
                "guardrail_triggered":
                    row["guardrail_triggered"],
            })

    return (
        authenticity_errors,
        exploratory_judge_errors,
        citation_errors,
    )


def create_figures(summary, output_dir):

    import matplotlib

    matplotlib.use("Agg")

    import matplotlib.pyplot as plt

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Figure 1: queries with zero retrieval recall.

    systems = SYSTEMS

    zero = [
        summary[s]["retrieval"][
            "zero_recall_queries"
        ]
        for s in systems
    ]

    nonzero = [
        summary[s]["retrieval"][
            "nonzero_recall_queries"
        ]
        for s in systems
    ]

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.bar(
        systems,
        zero,
        label="Zero recall",
    )

    ax.bar(
        systems,
        nonzero,
        bottom=zero,
        label="Nonzero recall",
    )

    ax.set_ylabel("Number of eligible queries")
    ax.set_title("Retrieval failure distribution")
    ax.legend()

    fig.tight_layout()

    fig.savefig(
        output_dir / "retrieval_failures.png",
        dpi=200,
    )

    plt.close(fig)

    # Figure 2: reference-factor outcomes.

    systems = ["B1", "V1", "V2"]

    retrieval = [
        summary[s]["factors"][
            "retrieval_stage_misses"
        ]
        for s in systems
    ]

    generation = [
        summary[s]["factors"][
            "generation_stage_exact_misses"
        ]
        for s in systems
    ]

    matches = [
        summary[s]["factors"]["exact_matches"]
        for s in systems
    ]

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.bar(
        systems,
        retrieval,
        label="Report not retrieved",
    )

    ax.bar(
        systems,
        generation,
        bottom=retrieval,
        label="Retrieved, no exact match",
    )

    ax.bar(
        systems,
        matches,
        bottom=[
            a + b
            for a, b in zip(
                retrieval,
                generation,
            )
        ],
        label="Exact match",
    )

    ax.set_ylabel("Unique reference factor instances")
    ax.set_title("Reference factor outcome decomposition")
    ax.legend()

    fig.tight_layout()

    fig.savefig(
        output_dir / "factor_error_decomposition.png",
        dpi=200,
    )

    plt.close(fig)

    # Figure 3: paired retrieval comparison.

    pairs = [
        ("B0", "V1"),
        ("B0", "V2"),
        ("V1", "V2"),
    ]

    labels = [
        f"{a} to {b}"
        for a, b in pairs
    ]

    counts = [
        summary["retrieval_comparisons"][
            f"{a}_vs_{b}"
        ]
        for a, b in pairs
    ]

    improved = [
        r.get("improved", 0)
        for r in counts
    ]

    unchanged = [
        r.get("unchanged", 0)
        for r in counts
    ]

    regressed = [
        r.get("regressed", 0)
        for r in counts
    ]

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.bar(
        labels,
        improved,
        label="Improved",
    )

    ax.bar(
        labels,
        unchanged,
        bottom=improved,
        label="Unchanged",
    )

    ax.bar(
        labels,
        regressed,
        bottom=[
            a + b
            for a, b in zip(
                improved,
                unchanged,
            )
        ],
        label="Regressed",
    )

    ax.set_ylabel("Number of queries")
    ax.set_title("Paired Recall@5 comparison")
    ax.legend()

    fig.tight_layout()

    fig.savefig(
        output_dir / "retrieval_comparison.png",
        dpi=200,
    )

    plt.close(fig)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--evaluation-dir",
        type=Path,
        default=Path("outputs/common_final"),
    )

    parser.add_argument(
        "--golden",
        type=Path,
        default=Path("data/golden_set_final.jsonl"),
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/error_analysis"),
    )

    args = parser.parse_args()

    args.output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    golden = index_rows(
        load_jsonl(args.golden),
        "id",
    )

    all_rows = {}

    summary = {
        "golden_queries": len(golden),
    }

    all_retrieval_errors = []
    all_factor_errors = []
    all_factor_details = []
    all_refusal_errors = []
    all_sufficiency_errors = []
    all_authenticity_errors = []
    all_exploratory_judge_errors = []
    all_citation_errors = []

    for system in SYSTEMS:

        path = (
            args.evaluation_dir
            / f"{system.lower()}_per_query.jsonl"
        )

        rows = load_jsonl(path)

        indexed = index_rows(
            rows,
            "query_id",
        )

        if set(indexed) != set(golden):

            raise ValueError(
                f"Query coverage mismatch: {system}"
            )

        all_rows[system] = indexed

        print(
            f"Analyzing {system}: "
            f"{len(rows)} queries"
        )

        retrieval_errors = analyze_retrieval(
            rows
        )

        all_retrieval_errors.extend(
            retrieval_errors
        )

        summary[system] = {
            "retrieval": summarize_retrieval(
                retrieval_errors
            )
        }

        if system == "B0":
            continue

        factor_errors, factor_details = (
            analyze_factors(rows, golden)
        )

        all_factor_errors.extend(
            factor_errors
        )

        all_factor_details.extend(
            factor_details
        )

        summary[system]["factors"] = (
            summarize_factors(factor_errors)
        )

        refusal_errors, sufficiency_errors = (
            analyze_decisions(rows, golden)
        )

        all_refusal_errors.extend(
            refusal_errors
        )

        all_sufficiency_errors.extend(
            sufficiency_errors
        )

        (
            authenticity_errors,
            exploratory_judge_errors,
            citation_errors,
        ) = analyze_evidence(rows)

        all_authenticity_errors.extend(
            authenticity_errors
        )

        all_exploratory_judge_errors.extend(
            exploratory_judge_errors
        )

        all_citation_errors.extend(
            citation_errors
        )

        summary[system]["decisions"] = {

            "refusal_evaluated_queries": sum(
                r["refusal_correct"] is not None
                for r in rows
            ),

            "refusal_errors": len(
                refusal_errors
            ),

            "refusal_error_types": dict(
                Counter(
                    r["error_type"]
                    for r in refusal_errors
                )
            ),

            "sufficiency_evaluated_queries": sum(
                r["sufficiency_correct"] is not None
                for r in rows
            ),

            "sufficiency_errors": len(
                sufficiency_errors
            ),

            "sufficiency_error_types": dict(
                Counter(
                    (
                        f"{r['human_sufficiency']}"
                        f" -> "
                        f"{r['predicted_sufficiency']}"
                    )
                    for r in sufficiency_errors
                )
            ),
        }

        summary[system]["evidence"] = {

            "nonverbatim_or_unverified_passages":
                len(authenticity_errors),

            "queries_with_citation_or_guardrail_errors":
                len(citation_errors),

            "exploratory_judge_label_counts": dict(
                Counter(
                    r["support"]
                    for r in exploratory_judge_errors
                )
            ),
        }

    comparisons = compare_retrieval(all_rows)

    comparison_summary = {}

    for row in comparisons:

        key = (
            f"{row['baseline']}"
            f"_vs_{row['candidate']}"
        )

        if key not in comparison_summary:

            comparison_summary[key] = {
                "improved": 0,
                "unchanged": 0,
                "regressed": 0,
                "identical_rankings": 0,
            }

        comparison_summary[key][
            row["status"]
        ] += 1

        comparison_summary[key][
            "identical_rankings"
        ] += int(row["identical_rankings"])

    summary["retrieval_comparisons"] = (
        comparison_summary
    )

    summary["methodological_notes"] = [
        "Relevance annotations may be incomplete.",
        "Unannotated reports are not necessarily irrelevant.",
        "Exact factor misses may include valid paraphrases.",
        "Retrieved report availability does not guarantee "
        "that its required evidence was supplied to the model.",
        "The factor decomposition uses unique normalized "
        "report-factor pairs within each query.",
        "Micro and macro averages are different.",
        "Evidence authenticity checks verbatim presence, "
        "not logical entailment.",
        "Evidence-support judge labels are exploratory "
        "and must not be treated as confirmed system errors.",
        "Semantic matching has not been independently "
        "human-validated.",
    ]

    out = args.output_dir

    write_csv(
        out / "retrieval_errors.csv",
        all_retrieval_errors,
    )

    write_csv(
        out / "retrieval_comparison.csv",
        comparisons,
    )

    write_csv(
        out / "factor_errors.csv",
        all_factor_errors,
    )

    write_csv(
        out / "factor_error_details.csv",
        all_factor_details,
    )

    write_json(
        out / "refusal_errors.json",
        all_refusal_errors,
    )

    write_json(
        out / "sufficiency_errors.json",
        all_sufficiency_errors,
    )

    write_json(
        out / "authenticity_errors.json",
        all_authenticity_errors,
    )

    write_json(
        out / "exploratory_judge_errors.json",
        all_exploratory_judge_errors,
    )

    write_json(
        out / "citation_errors.json",
        all_citation_errors,
    )

    write_json(
        out / "error_summary.json",
        summary,
    )

    create_figures(
        summary,
        out / "figures",
    )

    print("\n===== ERROR ANALYSIS SUMMARY =====")

    print(
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False,
        )
    )

    print(f"\nResults saved to: {out}")


if __name__ == "__main__":
    main()
