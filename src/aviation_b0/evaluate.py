"""Golden-set loading and retrieval metric evaluation."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import mean, pstdev
from typing import Iterable

from aviation_b0.config import B0Config
from aviation_b0.models import GoldenRecord, MetricsSummary, Prediction


def load_golden_records(path: Path) -> list[GoldenRecord]:
    """Load and validate golden records from JSONL."""
    if not path.exists():
        raise FileNotFoundError(f"Golden set file not found: {path}")
    records: list[GoldenRecord] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            raw = line.strip()
            if not raw:
                continue
            obj = json.loads(raw)
            record_id = obj.get("id", f"<unknown@line {line_no}>")
            try:
                records.append(GoldenRecord.model_validate(obj))
            except Exception as exc:
                raise ValueError(f"Invalid golden record id={record_id}: {exc}") from exc
    return records


def load_predictions(path: Path) -> dict[str, Prediction]:
    """Load predictions keyed by query id."""
    if not path.exists():
        raise FileNotFoundError(f"Predictions file not found: {path}")
    by_id: dict[str, Prediction] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            raw = line.strip()
            if not raw:
                continue
            pred = Prediction.model_validate(json.loads(raw))
            by_id[pred.id] = pred
    return by_id


def recall_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    """Compute recall@k."""
    if not relevant:
        return 1.0
    top_k = set(retrieved[:k])
    return len(top_k.intersection(relevant)) / len(relevant)


def dcg_at_k(retrieved: list[str], gains: dict[str, float], k: int) -> float:
    """Compute DCG@k for arbitrary gains."""
    score = 0.0
    for idx, candidate_id in enumerate(retrieved[:k], start=1):
        gain = gains.get(candidate_id, 0.0)
        if gain <= 0:
            continue
        score += gain / math.log2(idx + 1)
    return score


def ndcg_at_k_binary(retrieved: list[str], relevant: set[str], k: int) -> float:
    """Compute binary nDCG@k using gain=3 for relevant results."""
    if not relevant:
        return 1.0
    gains = {report_id: 3.0 for report_id in relevant}
    dcg = dcg_at_k(retrieved, gains, k)
    ideal = [report_id for report_id in relevant][:k]
    idcg = dcg_at_k(ideal, gains, k)
    if idcg == 0:
        return 1.0
    return dcg / idcg


def ndcg_at_k_graded(retrieved: list[str], graded_gains: dict[str, float], k: int) -> float:
    """Compute graded nDCG@k with explicit candidate gains."""
    dcg = dcg_at_k(retrieved, graded_gains, k)
    ideal_sorted = sorted(graded_gains.items(), key=lambda pair: (-pair[1], pair[0]))
    ideal_ids = [report_id for report_id, _ in ideal_sorted[:k]]
    idcg = dcg_at_k(ideal_ids, graded_gains, k)
    if idcg == 0:
        return 1.0
    return dcg / idcg


def summarize(values: Iterable[float]) -> dict[str, float]:
    """Return mean/std/count summary."""
    arr = list(values)
    if not arr:
        return {"mean": 0.0, "std": 0.0, "count": 0}
    return {"mean": float(mean(arr)), "std": float(pstdev(arr)), "count": len(arr)}


def _group_summary(items: list[tuple[str, float]]) -> dict[str, dict[str, float]]:
    grouped: dict[str, list[float]] = {}
    for key, value in items:
        label = key if key else "unknown"
        grouped.setdefault(label, []).append(value)
    return {k: summarize(v) for k, v in sorted(grouped.items())}


def evaluate_predictions(
    records: list[GoldenRecord],
    predictions: dict[str, Prediction],
    top_k: int,
    corpus_ids: set[str] | None = None,
    graded_labels: dict[str, dict[str, int]] | None = None,
) -> MetricsSummary:
    """Evaluate predictions and return structured metrics."""
    total = len(records)
    refusal_count = sum(1 for r in records if r.reference.refusal)
    notes: list[str] = []

    all_relevant_ids = {
        sc.report_id for record in records for sc in record.reference.similar_cases if sc.report_id
    }
    missing_relevant_ids = sorted(
        rid for rid in all_relevant_ids if corpus_ids is not None and rid not in corpus_ids
    )
    if missing_relevant_ids:
        notes.append(f"Missing relevant IDs in corpus: {missing_relevant_ids}")

    eligible_records: list[GoldenRecord] = []
    for record in records:
        prediction = predictions.get(record.id)
        if prediction is None:
            raise ValueError(f"Missing prediction for id={record.id}")
        if record.id in prediction.retrieved:
            raise AssertionError(f"Self-retrieval detected for id={record.id}")
        relevant = {sc.report_id for sc in record.reference.similar_cases if sc.report_id}
        if record.reference.refusal or len(relevant) == 0:
            continue
        eligible_records.append(record)

    recalls: list[float] = []
    ndcgs: list[float] = []
    by_category_recall: list[tuple[str, float]] = []
    by_category_ndcg: list[tuple[str, float]] = []
    by_phase_recall: list[tuple[str, float]] = []
    by_phase_ndcg: list[tuple[str, float]] = []
    leakage_recalls: list[float] = []
    leakage_ndcgs: list[float] = []

    for record in eligible_records:
        prediction = predictions[record.id]

        relevant = {sc.report_id for sc in record.reference.similar_cases if sc.report_id}
        rec = recall_at_k(prediction.retrieved, relevant, top_k)
        ndcg = ndcg_at_k_binary(prediction.retrieved, relevant, top_k)
        recalls.append(rec)
        ndcgs.append(ndcg)

        metadata = record.input.metadata
        by_category_recall.append((metadata.aircraft_category or "unknown", rec))
        by_category_ndcg.append((metadata.aircraft_category or "unknown", ndcg))
        by_phase_recall.append((metadata.phase or "unknown", rec))
        by_phase_ndcg.append((metadata.phase or "unknown", ndcg))

        if record.input.has_interpretation_leakage:
            leakage_recalls.append(rec)
            leakage_ndcgs.append(ndcg)

    metrics: dict[str, object] = {
        "recall_at_k": summarize(recalls),
        "binary_ndcg_at_k": summarize(ndcgs),
        "by_aircraft_category_recall_at_k": _group_summary(by_category_recall),
        "by_aircraft_category_binary_ndcg_at_k": _group_summary(by_category_ndcg),
        "by_phase_recall_at_k": _group_summary(by_phase_recall),
        "by_phase_binary_ndcg_at_k": _group_summary(by_phase_ndcg),
        "leakage_subset": {
            "recall_at_k": summarize(leakage_recalls),
            "binary_ndcg_at_k": summarize(leakage_ndcgs),
        },
    }

    if graded_labels:
        graded_scores: list[float] = []
        for record in eligible_records:
            if record.id not in graded_labels:
                continue
            prediction = predictions[record.id]
            grade_map = {cand: float(grade) for cand, grade in graded_labels[record.id].items()}
            graded_scores.append(ndcg_at_k_graded(prediction.retrieved, grade_map, top_k))
        metrics["graded_ndcg_at_k"] = summarize(graded_scores)
    else:
        notes.append("graded nDCG@5: skipped (no graded_labels.json)")

    sanity = {
        "golden_records": total,
        "refusal_records": refusal_count,
        "excluded_records": total - len(eligible_records),
        "eligible_records": len(eligible_records),
        "unique_relevant_ids": len(all_relevant_ids),
        "missing_relevant_ids": missing_relevant_ids,
    }

    return MetricsSummary(metrics=metrics, sanity=sanity, notes=notes)


def _load_optional_graded_labels(path: Path) -> dict[str, dict[str, int]] | None:
    if not path.exists():
        return None
    obj = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(obj, dict):
        raise ValueError(f"Expected dict in graded labels file: {path}")
    parsed: dict[str, dict[str, int]] = {}
    for query_id, candidate_map in obj.items():
        if not isinstance(candidate_map, dict):
            raise ValueError(f"Expected dict for graded labels query '{query_id}'")
        parsed[query_id] = {str(k): int(v) for k, v in candidate_map.items()}
    return parsed


def _print_summary(summary: MetricsSummary, top_k: int = 5) -> None:
    recall = summary.metrics["recall_at_k"]["mean"]
    recall_std = summary.metrics["recall_at_k"]["std"]
    ndcg = summary.metrics["binary_ndcg_at_k"]["mean"]
    ndcg_std = summary.metrics["binary_ndcg_at_k"]["std"]
    print("B0 evaluation summary")
    print(f"Recall@{top_k} (mean±std): {recall:.4f} ± {recall_std:.4f}")
    print(f"Binary nDCG@{top_k} (mean±std): {ndcg:.4f} ± {ndcg_std:.4f}")
    print(
        f"Eligible: {summary.sanity['eligible_records']} / "
        f"{summary.sanity['golden_records']} (excluded: {summary.sanity['excluded_records']})"
    )
    for label, key in (
        ("Aircraft category", "by_aircraft_category"),
        ("Phase", "by_phase"),
    ):
        print(f"\n{label}:")
        for group, values in summary.metrics[f"{key}_recall_at_k"].items():
            ndcg_values = summary.metrics[f"{key}_binary_ndcg_at_k"][group]
            print(f"  {group}: recall {values['mean']:.4f}, nDCG {ndcg_values['mean']:.4f} (n={values['count']})")
    leakage = summary.metrics["leakage_subset"]
    print(f"\nLeakage subset: recall {leakage['recall_at_k']['mean']:.4f}, "
          f"nDCG {leakage['binary_ndcg_at_k']['mean']:.4f} "
          f"(n={leakage['recall_at_k']['count']})")
    for note in summary.notes:
        print(note)


def main() -> None:
    """CLI entry point for standalone evaluation."""
    parser = argparse.ArgumentParser(description="Evaluate B0 predictions")
    parser.add_argument("--golden", type=Path, default=B0Config().golden_path)
    parser.add_argument("--predictions", type=Path, default=Path("outputs/b0_predictions.jsonl"))
    parser.add_argument("--metrics-out", type=Path, default=Path("outputs/b0_metrics.json"))
    parser.add_argument("--graded-labels", type=Path, default=B0Config().graded_labels_path)
    parser.add_argument("--top-k", type=int, default=B0Config().top_k)
    args = parser.parse_args()

    records = load_golden_records(args.golden)
    predictions = load_predictions(args.predictions)
    graded_labels = _load_optional_graded_labels(args.graded_labels)

    summary = evaluate_predictions(
        records=records,
        predictions=predictions,
        top_k=args.top_k,
        corpus_ids=None,
        graded_labels=graded_labels,
    )
    args.metrics_out.parent.mkdir(parents=True, exist_ok=True)
    args.metrics_out.write_text(
        json.dumps(summary.model_dump(), indent=2, sort_keys=True),
        encoding="utf-8",
    )
    _print_summary(summary, args.top_k)


if __name__ == "__main__":
    main()
