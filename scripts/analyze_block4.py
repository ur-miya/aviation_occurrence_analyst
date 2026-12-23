
import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

EVALUATION_DIR = ROOT / "outputs" / "common_final"
GOLDEN_PATH = ROOT / "data" / "golden_set_final.jsonl"

OUTPUT_DIR = ROOT / "outputs" / "review_improvements"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def load_jsonl(path):
    with path.open("r", encoding="utf-8-sig") as f:
        return [
            json.loads(line)
            for line in f
            if line.strip()
        ]


def save_json(path, data):
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def save_csv(path, rows):
    if not rows:
        return

    with path.open(
        "w", encoding="utf-8-sig", newline=""
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=list(rows[0].keys())
        )
        writer.writeheader()
        writer.writerows(rows)


# ==========================================
# 1. Load existing evaluation results
# ==========================================

golden = {
    row["id"]: row
    for row in load_jsonl(GOLDEN_PATH)
}

predictions = {
    system: load_jsonl(
        EVALUATION_DIR / f"{system.lower()}_per_query.jsonl"
    )
    for system in ["V1", "V2"]
}

for system, rows in predictions.items():
    ids = [row["query_id"] for row in rows]

    assert len(ids) == len(set(ids)), (
        f"{system}: duplicate query IDs"
    )

    assert set(ids) == set(golden), (
        f"{system}: incomplete evaluation coverage"
    )

    for row in rows:
        assert row["human_refusal"] == (
            golden[row["query_id"]]["reference"]["refusal"]
        )

print(f"Golden queries: {len(golden)}")


# ==========================================
# 2. Identify V2 zero-hit queries
# ==========================================

eligible = [
    row for row in predictions["V2"]
    if row["recall_at_5"] is not None
]

zero_hits = [
    row for row in eligible
    if row["retrieval_hits"] == 0
]

zero_hit_rows = []
manual_review_rows = []

for row in zero_hits:
    query_id = row["query_id"]
    query = golden[query_id]

    metadata = query["input"]["metadata"]
    reference = query["reference"]

    zero_hit_rows.append({
        "query_id": query_id,
        "narrative": query["input"]["narrative"],
        "aircraft_category": metadata.get("aircraft_category"),
        "phase": metadata.get("phase"),
        "weather": metadata.get("weather"),
        "aircraft_make_model": metadata.get("aircraft_make_model"),
        "reference_summary": reference["occurrence_summary"],
        "reference_probable_cause": (
            reference["query_ground_truth"]["probable_cause"]
        ),
        "retrieved_ids": ";".join(row["retrieved"]),
        "relevant_ids": ";".join(row["relevant"]),
        "retrieval_hits": row["retrieval_hits"],
        "recall_at_5": row["recall_at_5"],
        "predicted_refusal": row["predicted_refusal"],
        "predicted_sufficiency": row["predicted_sufficiency"],
    })

    for rank, report_id in enumerate(
        row["retrieved"], start=1
    ):
        manual_review_rows.append({
            "query_id": query_id,
            "rank": rank,
            "report_id": report_id,
            "manual_relevance": "",
            "failure_category": "",
            "reviewer_rationale": "",
            "reviewer": "",
        })

save_csv(
    OUTPUT_DIR / "zero_hit_queries.csv",
    zero_hit_rows
)

# Do not overwrite completed manual annotations.
manual_path = OUTPUT_DIR / "manual_retrieval_review.csv"

if not manual_path.exists():
    save_csv(manual_path, manual_review_rows)
else:
    print("Existing manual review preserved.")

print(f"Retrieval-eligible queries: {len(eligible)}")
print(f"Zero-hit queries: {len(zero_hits)}")
print(f"Retrieved pairs to review: {len(manual_review_rows)}")


# ==========================================
# 3. Refusal metrics
# ==========================================

def refusal_metrics(pairs):
    tp = sum(h and p for h, p in pairs)
    tn = sum(not h and not p for h, p in pairs)
    fp = sum(not h and p for h, p in pairs)
    fn = sum(h and not p for h, p in pairs)

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )

    return {
        "n_queries": len(pairs),
        "true_positives": tp,
        "true_negatives": tn,
        "false_positives": fp,
        "false_negatives": fn,
        "accuracy": (tp + tn) / len(pairs),
        "refusal_precision": precision,
        "refusal_recall": recall,
        "refusal_f1": f1,
        "missed_refusal_rate": (
            fn / (tp + fn) if tp + fn else 0.0
        ),
        "false_refusal_rate": (
            fp / (tn + fp) if tn + fp else 0.0
        ),
    }


human_labels = {
    query_id: row["reference"]["refusal"]
    for query_id, row in golden.items()
}

results = {
    "always_answer": refusal_metrics([
        (label, False)
        for label in human_labels.values()
    ])
}

for system, rows in predictions.items():
    pairs = []

    for row in rows:
        human = row["human_refusal"]
        predicted = row["predicted_refusal"]

        assert isinstance(human, bool)
        assert isinstance(predicted, bool)

        pairs.append((human, predicted))

    results[system] = refusal_metrics(pairs)

save_json(
    OUTPUT_DIR / "refusal_baseline.json",
    results
)

save_csv(
    OUTPUT_DIR / "refusal_baseline.csv",
    [
        {"system": system, **metrics}
        for system, metrics in results.items()
    ]
)


# ==========================================
# 4. Export individual refusal errors
# ==========================================

refusal_errors = []

for system in ["always_answer", "V1", "V2"]:

    if system == "always_answer":
        rows = [
            {
                "query_id": query_id,
                "human_refusal": human,
                "predicted_refusal": False,
                "predicted_sufficiency": None,
                "retrieved": [],
            }
            for query_id, human in human_labels.items()
        ]
    else:
        rows = predictions[system]

    for row in rows:
        human = row["human_refusal"]
        predicted = row["predicted_refusal"]

        if human == predicted:
            continue

        query_id = row["query_id"]
        reference = golden[query_id]["reference"]

        refusal_errors.append({
            "system": system,
            "query_id": query_id,
            "error_type": (
                "false_negative" if human
                else "false_positive"
            ),
            "human_refusal": human,
            "predicted_refusal": predicted,
            "human_sufficiency": (
                reference["insufficient_evidence_status"]
            ),
            "predicted_sufficiency": (
                row.get("predicted_sufficiency")
            ),
            "human_refusal_reason": (
                reference.get("refusal_reason")
            ),
            "retrieved_ids": ";".join(
                row.get("retrieved", [])
            ),
        })

save_csv(
    OUTPUT_DIR / "refusal_errors.csv",
    refusal_errors
)

save_csv(
    OUTPUT_DIR / "missed_refusals.csv",
    [
        row for row in refusal_errors
        if row["error_type"] == "false_negative"
    ]
)


# ==========================================
# 5. Save retrieval summary
# ==========================================

retrieval_summary = {
    "system": "V2",
    "eligible_queries": len(eligible),
    "zero_hit_queries": len(zero_hits),
    "nonzero_hit_queries": len(eligible) - len(zero_hits),
    "zero_hit_rate": len(zero_hits) / len(eligible),
    "manual_review_pairs": len(manual_review_rows),
    "zero_hit_query_ids": [
        row["query_id"] for row in zero_hits
    ],
}

save_json(
    OUTPUT_DIR / "retrieval_summary.json",
    retrieval_summary
)

print("\n========== REFUSAL COMPARISON ==========")

for system, metrics in results.items():
    print(
        f"{system:15s} | "
        f"Accuracy: {metrics['accuracy']:.2%} | "
        f"Recall: {metrics['refusal_recall']:.2%} | "
        f"Missed refusals: {metrics['false_negatives']} | "
        f"False refusals: {metrics['false_positives']}"
    )

print("\nResults saved to:")
print(OUTPUT_DIR)
