"""B1 evaluation: B0 retrieval metrics + answer-quality metrics."""

from __future__ import annotations

import json
import re
from pathlib import Path
from statistics import mean, pstdev

from aviation_b0.evaluate import evaluate_predictions, load_golden_records, load_predictions
from aviation_b0.models import ContributingFactor


# ── Heuristics for B1 free-text ──

_REFUSAL_PATTERNS = re.compile(
    r"\b(insufficient evidence|cannot determine|undetermined|no analogous cases|no similar cases|unable to determine)\b",
    re.IGNORECASE,
)

_RECOMMENDATION_PATTERNS = re.compile(
    r"(recommend(?:ation|ed)?\s+that|should\s+be\s+(?:modified|installed|changed|added))",
    re.IGNORECASE,
)


def _detect_refusal(text: str) -> bool:
    return bool(_REFUSAL_PATTERNS.search(text or ""))


def _detect_recommendations(text: str) -> bool:
    return bool(_RECOMMENDATION_PATTERNS.search(text or ""))


def _normalize_factor(name: str) -> str:
    s = name.lower().strip()
    s = s.replace("—", "-").replace("–", "-")
    s = re.sub(r"\s+", " ", s)
    return s


def _attributed_f1(ref_pairs: set[tuple[str, str]], pred_pairs: set[tuple[str, str]]) -> float:
    if not ref_pairs:
        return 1.0
    tp = len(ref_pairs & pred_pairs)
    if tp == 0:
        return 0.0
    precision = tp / len(pred_pairs) if pred_pairs else 0.0
    recall = tp / len(ref_pairs)
    return 2 * precision * recall / (precision + recall)


def _summ(values: list[float]) -> dict:
    if not values:
        return {"mean": 0.0, "std": 0.0, "count": 0}
    return {"mean": float(mean(values)), "std": float(pstdev(values)), "count": len(values)}


def evaluate_b1(config, predictions_path: Path, metrics_out: Path) -> dict:
    records = load_golden_records(config.golden_path)
    preds = load_predictions(predictions_path)

    # ── Filter: only evaluate records for which we have a prediction ──
    records_with_preds = [r for r in records if r.id in preds]
    missing = [r.id for r in records if r.id not in preds]
    if missing:
        print(f" {len(missing)} golden records have no prediction (will be skipped): "
              f"{missing[:5]}" + (" ..." if len(missing) > 5 else ""))
    if not records_with_preds:
        raise ValueError("No records with predictions found — check predictions_path")
    print(f"Evaluating {len(records_with_preds)} / {len(records)} records")

    # ── 1. Retrieval — reuse B0 (on filtered set) ──
    retrieval_summary = evaluate_predictions(
        records=records_with_preds,
        predictions=preds,
        top_k=config.top_k,
        corpus_ids=None,
    )

    # ── 2. Answer metrics (same filtered set) ──
    refusal_correct: list[float] = []
    hallucinated_recs: list[float] = []
    attributed_f1_scores: list[float] = []
    latencies: list[float] = []

    for record in records_with_preds:           # ← ключевое исправление
        pred = preds[record.id]
        free_text = getattr(pred, "free_text_analysis", "") or ""
        extracted = getattr(pred, "extracted_factors", []) or []
        meta = getattr(pred, "_meta", {}) or {}

        latencies.append(float(meta.get("latency_ms", 0.0)))

        # Refusal accuracy — только на refusal records
        if record.reference.refusal:
            refused = _detect_refusal(free_text)
            refusal_correct.append(1.0 if refused else 0.0)

        # Hallucinated recommendations — reference всегда []
        if _detect_recommendations(free_text):
            hallucinated_recs.append(1.0)

        # Attributed F1 — только если extraction что-то вернул
        if extracted:
            ref_pairs: set[tuple[str, str]] = set()
            for sc in record.reference.similar_cases:
                for cf in (sc.contributing_factors or []):
                    if isinstance(cf, ContributingFactor):
                        ref_pairs.add((sc.report_id, _normalize_factor(cf.factor)))
            pred_pairs = {
                (str(ef.get("attributed_to", "QUERY")), _normalize_factor(ef.get("factor", "")))
                for ef in extracted
            }
            attributed_f1_scores.append(_attributed_f1(ref_pairs, pred_pairs))

    answer_metrics = {
        "refusal_accuracy": _summ(refusal_correct),
        "hallucinated_recommendation_rate": _summ(hallucinated_recs),
        "attributed_f1": _summ(attributed_f1_scores),
        "latency_ms": _summ(latencies),
    }

    attribution_breakdown = {"QUERY": 0, "specific_report": 0, "invalid_report": 0}
    retrieved_by_query = {}
    for record in records_with_preds:
        pred = preds[record.id]
        retrieved_by_query[record.id] = set(pred.retrieved or [])

    for record in records_with_preds:
        pred = preds[record.id]
        extracted = getattr(pred, "extracted_factors", []) or []
        valid_ids = retrieved_by_query[record.id]
        for ef in extracted:
            src = str(ef.get("attributed_to", "QUERY"))
            if src == "QUERY":
                attribution_breakdown["QUERY"] += 1
            elif src in valid_ids:
                attribution_breakdown["specific_report"] += 1
            else:
                attribution_breakdown["invalid_report"] += 1  # модель выдумала ID

    answer_metrics["attribution_breakdown"] = attribution_breakdown
    payload = {
        "pipeline": "b1",
        "retrieval": retrieval_summary.model_dump(),
        "answer": answer_metrics,
    }
    metrics_out.parent.mkdir(parents=True, exist_ok=True)
    metrics_out.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return payload