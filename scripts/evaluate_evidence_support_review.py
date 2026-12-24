"""Evaluate saved evidence-support judge verdicts against reviewed labels.

Run from repository root. The default expects completed human annotations.
Use --reference proposed only for exploratory comparison against draft labels.
No LLM calls are made and no original evaluation artifacts are modified.
"""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

LABELS = ("supported", "partially_supported", "unsupported")
ROOT = Path("outputs/review_improvements")


def ratio(num, den):
    return num / den if den else 0.0


def score(rows):
    n = len(rows)
    matrix = {
        actual: {
            predicted: sum(
                row["reference_label"] == actual
                and row["judge_label"] == predicted
                for row in rows
            )
            for predicted in LABELS
        }
        for actual in LABELS
    }
    per_class = {}
    actual_counts = Counter(row["reference_label"] for row in rows)
    predicted_counts = Counter(row["judge_label"] for row in rows)
    for label in LABELS:
        tp = matrix[label][label]
        precision = ratio(tp, predicted_counts[label])
        recall = ratio(tp, actual_counts[label])
        per_class[label] = {
            "precision": precision,
            "recall": recall,
            "f1": ratio(2 * precision * recall, precision + recall),
            "reference_count": actual_counts[label],
            "judge_count": predicted_counts[label],
        }
    matches = sum(matrix[label][label] for label in LABELS)
    accuracy = matches / n
    chance = sum(actual_counts[label] * predicted_counts[label]
                 for label in LABELS) / n**2
    present = [label for label in LABELS if actual_counts[label]]
    return {
        "pairs": n,
        "agreements": matches,
        "disagreements": n - matches,
        "accuracy": accuracy,
        "macro_f1": sum(v["f1"] for v in per_class.values()) / len(LABELS),
        "macro_f1_reference_present_classes": (
            sum(per_class[label]["f1"] for label in present) / len(present)
        ),
        "cohen_kappa": (accuracy - chance) / (1 - chance) if chance < 1 else None,
        "reference_label_counts": {label: actual_counts[label] for label in LABELS},
        "judge_label_counts": {label: predicted_counts[label] for label in LABELS},
        "confusion_matrix": {
            "rows": "reference labels",
            "columns": "judge verdicts",
            "counts": matrix,
        },
        "per_class": per_class,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review", type=Path, default=ROOT / "evidence_support_review.csv")
    parser.add_argument("--key", type=Path, default=ROOT / "evidence_support_review_key.jsonl")
    parser.add_argument("--output-dir", type=Path, default=ROOT)
    parser.add_argument("--reference", choices=("human", "proposed"), default="human")
    args = parser.parse_args()

    with args.review.open(encoding="utf-8-sig", newline="") as f:
        review = list(csv.DictReader(f))
    with args.key.open(encoding="utf-8-sig") as f:
        key_rows = [json.loads(line) for line in f if line.strip()]
    key = {row["sample_id"]: row for row in key_rows}
    if len(review) != 30 or len(key_rows) != 30 or len(key) != 30:
        raise ValueError("Expected 30 unique sampled items in each input")
    if len({row["sample_id"] for row in review}) != 30:
        raise ValueError("Duplicate sample IDs in review CSV")
    if {row["sample_id"] for row in review} != set(key):
        raise ValueError("Review and key sample IDs do not match")

    strata = Counter((row["system"], row["judge_label"]) for row in key_rows)
    expected = Counter({(system, label): 5 for system in ("V1", "V2") for label in LABELS})
    if strata != expected:
        raise ValueError("Unexpected system/judge-label sample distribution")

    if len({
        (" ".join(row["factor"].casefold().split()),
         " ".join(row["evidence"].casefold().split()))
        for row in key_rows
    }) != 30:
        raise ValueError("Repeated factor-citation pairs")

    rows = []
    for row in review:
        item = key[row["sample_id"]]
        for field in ("factor", "evidence"):
            if row[field] != item[field]:
                raise ValueError(f"{row['sample_id']}: {field} differs from key")
        if args.reference == "human":
            label = row.get("human_label", "").strip()
            rationale = row.get("reviewer_rationale", "").strip()
            reviewer = row.get("reviewer", "").strip()
            if "pending" in reviewer.casefold():
                raise ValueError(f"{row['sample_id']}: verification pending")
        else:
            label = row.get("proposed_label", "").strip()
            rationale = row.get("proposed_rationale", "").strip()
            reviewer = row.get("proposal_source", "").strip()
        if label not in LABELS or not rationale or not reviewer:
            raise ValueError(f"{row['sample_id']}: missing or invalid reviewed label, rationale, or reviewer")
        rows.append({
            **item,
            "reference_label": label,
            "reference_rationale": rationale,
            "reviewer": reviewer,
            "agreement": label == item["judge_label"],
        })

    result = {
        "reference_type": (
            "reviewer-attributed; independent verification not established by script"
            if args.reference == "human"
            else "AI-assisted proposed labels; not human validation"
        ),
        "reviewers": sorted({row["reviewer"] for row in rows}),
        "sample_design": "Five distinct authentic historical factor-citation pairs per system and original judge verdict (V1/V2, three verdicts, seed 42).",
        **score(rows),
        "by_system": {
            system: score([row for row in rows if row["system"] == system])
            for system in ("V1", "V2")
        },
        "limitations": [
            "The sample is stratified by original judge predictions, not by reference labels.",
            "Unweighted sample accuracy is not a population-wide accuracy estimate.",
            "Zero-denominator precision/recall/F1 terms are set to zero; macro_f1 averages all three labels.",
            "A reference class with no items cannot have its recall evaluated meaningfully.",
            "Support is judged against the cited passage, not the full report or the current occurrence.",
            "This assessment does not validate semantic factor matching or evidence-sufficiency classification.",
            "Reviewer identity and independence are not established by this script.",
        ],
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    suffix = "_proposed" if args.reference == "proposed" else ""
    metrics_path = args.output_dir / f"evidence_support_validation_metrics{suffix}.json"
    comparison_path = args.output_dir / f"evidence_support_validation_pairs{suffix}.csv"
    errors_path = args.output_dir / f"evidence_support_validation_disagreements{suffix}.json"
    metrics_path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    errors_path.write_text(json.dumps([row for row in rows if not row["agreement"]], indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    with comparison_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print(json.dumps(result, indent=2, ensure_ascii=False))
    print("Saved to:", args.output_dir)


if __name__ == "__main__":
    main()
