
import csv
import json
import math
import re

from pathlib import Path
from statistics import mean

from aviation_eval.config import JudgeConfig

from aviation_eval.adapters import (
    load_golden,
    load_predictions,
    get_reference_factors,
    validate_prediction_coverage,
)


def safe_mean(values):
    values = [v for v in values if v is not None]
    return mean(values) if values else None


def safe_divide(numerator, denominator):
    return numerator / denominator if denominator else None


def normalize_factor(text):
    text = text.lower().strip()
    text = re.sub(r"[–—−]", "-", text)
    text = re.sub(r"\s*-\s*", "-", text)
    return re.sub(r"\s+", " ", text)


def normalize_passage(text):
    return re.sub(r"\s+", " ", text).strip()


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as f:
        json.dump(
            data,
            f,
            indent=2,
            ensure_ascii=False,
        )


def read_raw_predictions(path):
    rows = {}

    with path.open("r", encoding="utf-8-sig") as f:
        for line in f:
            if not line.strip():
                continue

            row = json.loads(line)
            query_id = row["id"]

            if query_id in rows:
                raise ValueError(
                    f"Duplicate prediction: {query_id}"
                )

            rows[query_id] = row

    return rows


# ==========================================
# Retrieval metrics
# ==========================================

def retrieval_metrics(retrieved, relevant, k=5):
    relevant = set(relevant)

    if not relevant:
        return {
            "recall": None,
            "ndcg": None,
            "hits": None,
        }

    retrieved = retrieved[:k]

    seen = set()
    relevance = []

    for report_id in retrieved:
        hit = (
            report_id in relevant
            and report_id not in seen
        )

        relevance.append(int(hit))
        seen.add(report_id)

    hits = sum(relevance)

    recall = hits / len(relevant)

    dcg = sum(
        rel / math.log2(rank + 2)
        for rank, rel in enumerate(relevance)
    )

    idcg = sum(
        1 / math.log2(rank + 2)
        for rank in range(min(k, len(relevant)))
    )

    return {
        "recall": recall,
        "ndcg": dcg / idcg,
        "hits": hits,
    }


# ==========================================
# Exact factor evaluation
# ==========================================

def factor_key(factor):
    return (
        factor.report_id,
        normalize_factor(factor.factor),
    )


def exact_factor_metrics(predicted, reference):
    predicted_set = {
        factor_key(f) for f in predicted
    }

    reference_set = {
        factor_key(f) for f in reference
    }

    tp = len(predicted_set & reference_set)
    fp = len(predicted_set - reference_set)
    fn = len(reference_set - predicted_set)

    precision = (
        tp / (tp + fp)
        if tp + fp else 0.0
    )

    recall = (
        tp / (tp + fn)
        if tp + fn else 0.0
    )

    denominator = 2 * tp + fp + fn

    f1 = (
        2 * tp / denominator
        if denominator else None
    )

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


# ==========================================
# Original corpus evidence verification
# ==========================================

class CorpusEvidence:

    def __init__(self, corpus_path, report_ids):

        self.reports = {}

        csv.field_size_limit(100_000_000)

        with Path(corpus_path).open(
            "r",
            encoding="utf-8-sig",
            newline="",
        ) as f:

            reader = csv.DictReader(
                f,
                delimiter=";",
            )

            required = {"NtsbNo", "rep_text"}

            if not required.issubset(
                reader.fieldnames or []
            ):
                raise ValueError(
                    "Required corpus columns are missing"
                )

            for row in reader:

                report_id = row["NtsbNo"]

                if report_id not in report_ids:
                    continue

                if report_id in self.reports:
                    raise ValueError(
                        f"Duplicate corpus ID: {report_id}"
                    )

                self.reports[report_id] = (
                    normalize_passage(
                        row["rep_text"] or ""
                    )
                )

        self.missing_ids = sorted(
            set(report_ids) - set(self.reports)
        )

    def contains(self, report_id, passage):

        if not passage or not passage.strip():
            return False

        if report_id not in self.reports:
            return None

        return (
            normalize_passage(passage)
            in self.reports[report_id]
        )


def evaluate_evidence(factors, corpus, query_id):

    results = []

    for factor in factors:

        evidence = factor.evidence

        available = bool(
            evidence and evidence.strip()
        )

        # QUERY refers to the current occurrence,
        # not a retrieved historical report.
        historical = factor.report_id not in {
            "QUERY",
            "UNATTRIBUTED",
            query_id,
        }

        authentic = None

        if historical:
            authentic = corpus.contains(
                factor.report_id,
                evidence,
            )

        results.append({
            "report_id": factor.report_id,
            "factor": factor.factor,
            "evidence": evidence,
            "historical": historical,
            "evidence_available": available,
            "authentic": authentic,
        })

    return results


# ==========================================
# Schema and citation metrics
# ==========================================

def structured_metrics(raw_row, system):

    if system not in {"V1", "V2"}:
        return {
            "schema_valid": None,
            "raw_json_valid": None,
            "final_schema_valid": None,
            "guardrail_triggered": None,
            "repair_attempted": None,
            "repair_success": None,
            "citation_total": None,
            "citation_valid": None,
            "citation_invalid": None,
        }

    citations = raw_row.get("citation_stats") or {}

    total = citations.get("total")
    valid = citations.get("valid")
    invalid = citations.get("invalid")

    if all(
        v is not None
        for v in [total, valid, invalid]
    ):
        if total != valid + invalid:
            raise ValueError(
                f"Inconsistent citation counts: "
                f"{raw_row['id']}"
            )

    return {
        "schema_valid": raw_row.get("schema_valid"),
        "raw_json_valid": raw_row.get("raw_json_valid"),
        "final_schema_valid": raw_row.get(
            "final_schema_valid"
        ),
        "guardrail_triggered": raw_row.get(
            "guardrail_triggered"
        ),
        "repair_attempted": raw_row.get(
            "repair_attempted"
        ),
        "repair_success": raw_row.get(
            "repair_success"
        ),
        "citation_total": total,
        "citation_valid": valid,
        "citation_invalid": invalid,
    }


# ==========================================
# Per-query evaluation
# ==========================================

def evaluate_query(
    golden_row,
    prediction,
    raw_row,
    system,
    corpus,
):

    reference = golden_row["reference"]

    human_refusal = reference.get("refusal", False)

    human_sufficiency = reference.get(
        "insufficient_evidence_status"
    )

    relevant = [
        case["report_id"]
        for case in reference.get("similar_cases", [])
    ]

    retrieval = retrieval_metrics(
        prediction.retrieved,
        [] if human_refusal else relevant,
    )

    result = {
        "query_id": prediction.query_id,
        "system": system,
        "retrieved": prediction.retrieved,
        "relevant": relevant,
        "recall_at_5": retrieval["recall"],
        "ndcg_at_5": retrieval["ndcg"],
        "retrieval_hits": retrieval["hits"],
        "response_available": (
            prediction.response_available
            if system != "B0" else None
        ),
        "latency_ms": prediction.latency_ms,
        "prompt_tokens": prediction.prompt_tokens,
        "completion_tokens": prediction.completion_tokens,
        "exact_factor_f1": None,
        "exact_factor_precision": None,
        "exact_factor_recall": None,
        "exact_tp": None,
        "exact_fp": None,
        "exact_fn": None,
        "predicted_factor_count": (
            len(prediction.factors)
            if system != "B0" else None
        ),
        "reference_factor_count": None,
        "evidence_results": [],
        "human_refusal": human_refusal,
        "predicted_refusal": prediction.refusal,
        "refusal_correct": None,
        "human_sufficiency": human_sufficiency,
        "predicted_sufficiency": (
            prediction.insufficient_evidence_status
        ),
        "sufficiency_correct": None,
    }

    result.update(
        structured_metrics(raw_row, system)
    )

    if system == "B0":
        return result

    reference_factors = get_reference_factors(
        golden_row
    )

    result["reference_factor_count"] = len(
        reference_factors
    )

    # Evaluate factor quality on answerable queries
    # with human-annotated reference factors.
    if not human_refusal and reference_factors:

        exact = exact_factor_metrics(
            prediction.factors,
            reference_factors,
        )

        result.update({
            "exact_factor_f1": exact["f1"],
            "exact_factor_precision": exact["precision"],
            "exact_factor_recall": exact["recall"],
            "exact_tp": exact["tp"],
            "exact_fp": exact["fp"],
            "exact_fn": exact["fn"],
        })

    result["evidence_results"] = evaluate_evidence(
        prediction.factors,
        corpus,
        prediction.query_id,
    )

    if system in {"V1", "V2"}:

        result["refusal_correct"] = (
            prediction.response_available
            and prediction.refusal is not None
            and prediction.refusal == human_refusal
        )

        result["sufficiency_correct"] = (
            prediction.response_available
            and prediction.insufficient_evidence_status
            is not None
            and prediction.insufficient_evidence_status
            == human_sufficiency
        )

    return result


# ==========================================
# Aggregate system metrics
# ==========================================

def summarize_system(system, rows):

    def avg(key):
        return safe_mean(
            [row.get(key) for row in rows]
        )

    def count_available(key):
        return sum(
            row.get(key) is not None
            for row in rows
        )

    def total(key):
        values = [
            row.get(key) for row in rows
        ]

        if any(v is None for v in values):
            return None

        return sum(values)

    summary = {
        "system": system,
        "queries": len(rows),
        "retrieval_eligible": count_available(
            "recall_at_5"
        ),
        "recall_at_5": avg("recall_at_5"),
        "ndcg_at_5": avg("ndcg_at_5"),
        "factor_eligible": count_available(
            "exact_factor_f1"
        ),
        "exact_factor_f1": avg("exact_factor_f1"),
        "exact_factor_precision": avg(
            "exact_factor_precision"
        ),
        "exact_factor_recall": avg(
            "exact_factor_recall"
        ),
        "predicted_factors": total(
            "predicted_factor_count"
        ),
        "response_availability": avg(
            "response_available"
        ),
        "schema_valid_rate": avg("schema_valid"),
        "raw_json_valid_rate": avg("raw_json_valid"),
        "final_schema_valid_rate": avg(
            "final_schema_valid"
        ),
        "guardrail_rate": avg(
            "guardrail_triggered"
        ),
        "repair_attempt_rate": avg(
            "repair_attempted"
        ),
        "refusal_accuracy": avg(
            "refusal_correct"
        ),
        "sufficiency_accuracy": avg(
            "sufficiency_correct"
        ),
        "mean_latency_ms": avg("latency_ms"),
        "latency_count": count_available(
            "latency_ms"
        ),
        "prompt_tokens": total("prompt_tokens"),
        "completion_tokens": total(
            "completion_tokens"
        ),
        "total_tokens": None,
        "estimated_cost_usd": None,
        "citation_total": total("citation_total"),
        "citation_valid": total("citation_valid"),
        "citation_invalid": total("citation_invalid"),
        "citation_validity": None,
        "evidence_availability": None,
        "evidence_authenticity": None,
        "evidence_authenticity_count": None,
        "evidence_unknown_count": None,
        "nonhistorical_factor_count": None,
        "semantic_factor_f1": None,
        "evidence_support": None,
        "evidence_groundedness": None,
    }

    if (
        summary["prompt_tokens"] is not None
        and summary["completion_tokens"] is not None
    ):
        summary["total_tokens"] = (
            summary["prompt_tokens"]
            + summary["completion_tokens"]
        )

    if summary["citation_total"] is not None:

        summary["citation_validity"] = safe_divide(
            summary["citation_valid"],
            summary["citation_total"],
        )

    if system == "B0":
        return summary

    evidence = [
        item
        for row in rows
        for item in row["evidence_results"]
    ]

    historical = [
        item for item in evidence
        if item["historical"]
    ]

    known = [
        item for item in historical
        if item["authentic"] is not None
    ]

    summary["evidence_availability"] = safe_mean([
        item["evidence_available"]
        for item in evidence
    ])

    summary["evidence_authenticity"] = safe_mean([
        item["authentic"]
        for item in known
    ])

    summary["evidence_authenticity_count"] = len(
        known
    )

    summary["evidence_unknown_count"] = (
        len(historical) - len(known)
    )

    summary["nonhistorical_factor_count"] = (
        len(evidence) - len(historical)
    )

    return summary


# ==========================================
# LLM workload estimation
# ==========================================

def estimate_workload(golden, predictions):

    semantic_requests = set()
    evidence_requests = set()

    by_system = {}

    for system, system_predictions in (
        predictions.items()
    ):

        semantic_pairs = 0
        evidence_items = 0

        for query_id, prediction in (
            system_predictions.items()
        ):

            if system == "B0":
                continue

            row = golden[query_id]

            reference = get_reference_factors(row)

            if not row["reference"].get("refusal"):

                for predicted in prediction.factors:

                    for expected in reference:

                        if (
                            predicted.report_id
                            != expected.report_id
                        ):
                            continue

                        if (
                            normalize_factor(
                                predicted.factor
                            )
                            == normalize_factor(
                                expected.factor
                            )
                        ):
                            continue

                        semantic_pairs += 1

                        semantic_requests.add((
                            predicted.report_id,
                            expected.factor,
                            predicted.factor,
                        ))

            for factor in prediction.factors:

                if factor.evidence:

                    evidence_items += 1

                    evidence_requests.add((
                        factor.report_id,
                        factor.factor,
                        factor.evidence,
                    ))

        by_system[system] = {
            "semantic_pairs": semantic_pairs,
            "evidence_items": evidence_items,
        }

    return {
        "by_system": by_system,
        "unique_semantic_requests": len(
            semantic_requests
        ),
        "unique_evidence_requests": len(
            evidence_requests
        ),
        "estimated_unique_calls": (
            len(semantic_requests)
            + len(evidence_requests)
        ),
    }


# ==========================================
# Main evaluation pipeline
# ==========================================

def run_evaluation(
    config: JudgeConfig,
    corpus_path: Path,
    output_dir: Path,
    systems=None,
    limit=None,
    estimate_only=False,
):

    systems = systems or [
        "B0", "B1", "V1", "V2"
    ]

    output_dir = Path(output_dir)
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    golden = load_golden(config.golden_path)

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

    query_ids = list(golden)

    if limit is not None:
        query_ids = query_ids[:limit]

    selected_golden = {
        qid: golden[qid]
        for qid in query_ids
    }

    selected_predictions = {
        system: {
            qid: predictions[system][qid]
            for qid in query_ids
        }
        for system in systems
    }

    workload = estimate_workload(
        selected_golden,
        selected_predictions,
    )

    write_json(
        output_dir / "workload_estimate.json",
        workload,
    )

    print("\nLLM workload estimate:")
    print(json.dumps(workload, indent=2))

    if estimate_only:
        return workload

    report_ids = {
        factor.report_id
        for system_predictions
        in selected_predictions.values()
        for prediction in system_predictions.values()
        for factor in prediction.factors
        if factor.report_id not in {
            "QUERY",
            "UNATTRIBUTED",
            prediction.query_id,
        }
    }

    print("\nLoading original report evidence...")

    corpus = CorpusEvidence(
        corpus_path,
        report_ids,
    )

    print("Loaded reports:", len(corpus.reports))
    print("Missing reports:", len(corpus.missing_ids))

    write_json(
        output_dir / "corpus_evidence_check.json",
        {
            "requested_reports": len(report_ids),
            "loaded_reports": len(corpus.reports),
            "missing_report_ids": corpus.missing_ids,
        },
    )

    summaries = []

    for system in systems:

        print(f"\nEvaluating {system}...")

        rows = []

        for query_id in query_ids:

            result = evaluate_query(
                golden_row=golden[query_id],
                prediction=predictions[system][query_id],
                raw_row=raw_predictions[system][query_id],
                system=system,
                corpus=corpus,
            )

            rows.append(result)

        summary = summarize_system(
            system,
            rows,
        )

        summaries.append(summary)

        with (
            output_dir / f"{system.lower()}_per_query.jsonl"
        ).open("w", encoding="utf-8") as f:

            for row in rows:
                f.write(
                    json.dumps(
                        row,
                        ensure_ascii=False,
                    ) + "\n"
                )

        write_json(
            output_dir / f"{system.lower()}_metrics.json",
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
            fieldnames=list(summaries[0].keys()),
        )

        writer.writeheader()
        writer.writerows(summaries)

    print("\nEvaluation completed.")
    print("Output directory:", output_dir)

    return summaries
