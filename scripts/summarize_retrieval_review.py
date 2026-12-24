"""Summarize relevance review of the frozen V2 zero-hit subset.

Run from repository root after verifying the proposed labels against evidence.
Does not modify the golden set or original metrics.
"""
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

LABELS = ("relevant", "partially_relevant", "irrelevant", "uncertain")
FIELDS = ("query_id", "rank", "report_id", "manual_relevance",
          "failure_category", "reviewer_rationale", "reviewer")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path,
                        default=Path("outputs/review_improvements/manual_retrieval_review.csv"))
    parser.add_argument("--output-dir", type=Path,
                        default=Path("outputs/review_improvements"))
    parser.add_argument("--allow-draft", action="store_true",
                        help="Allow unverified labels; results remain exploratory.")
    args = parser.parse_args()
    with args.input.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not set(FIELDS).issubset(reader.fieldnames or []):
            raise ValueError("Unexpected review CSV columns")
        rows = list(reader)
    groups = defaultdict(list)
    for row in rows:
        key = row["query_id"].strip()
        label = row["manual_relevance"].strip().lower()
        reviewer = row["reviewer"].strip()
        rationale = row["reviewer_rationale"].strip()
        if not key or not row["report_id"].strip() or label not in LABELS or not rationale or not reviewer:
            raise ValueError(f"Incomplete or invalid annotation: {key}, rank {row['rank']}")
        row["manual_relevance"] = label
        groups[key].append(row)
    if len(rows) != 140 or len(groups) != 28:
        raise ValueError("Expected 140 pairs across the frozen 28 zero-hit queries")
    for query_id, group in groups.items():
        if sorted(int(r["rank"]) for r in group) != list(range(1, 6)):
            raise ValueError(f"Expected exactly ranks 1–5 for {query_id}")
        if len({r["report_id"] for r in group}) != 5:
            raise ValueError(f"Duplicate report for {query_id}")
    draft = any("assisted" in r["reviewer"].lower() or "pending" in r["reviewer"].lower()
                for r in rows)
    # A name in a CSV is provenance metadata, not proof of independent human review.
    if draft and not args.allow_draft:
        raise ValueError(
            "Draft not finalized. Verify each row first "
            "or explicitly use --allow-draft."
        )
    pair_counts = Counter(r["manual_relevance"] for r in rows)
    query_rows = []
    for query_id, group in sorted(groups.items()):
        counts = Counter(r["manual_relevance"] for r in group)
        if counts["relevant"]:
            category = "potential_incomplete_reference"
        elif counts["uncertain"]:
            category = "unresolved"
        elif counts["partially_relevant"]:
            category = "partial_matches_only"
        else:
            category = "no_relevant_retrieval_identified"
        query_rows.append({
            "query_id": query_id,
            **{label: counts[label] for label in LABELS},
            "review_outcome": category,
            "candidate_missing_reference_ids": "|".join(
                r["report_id"] for r in sorted(group, key=lambda x: int(x["rank"]))
                if r["manual_relevance"] == "relevant"
            ),
        })
    query_counts = Counter(r["review_outcome"] for r in query_rows)
    suffix = "_draft" if draft else ""
    summary = {
        "review_status": "draft" if draft else "review_completed",
        "reviewers": sorted({r["reviewer"].strip() for r in rows}),
        "reviewed_queries": len(query_rows),
        "reviewed_pairs": len(rows),
        "pair_counts": {label: pair_counts[label] for label in LABELS},
        "query_outcome_counts": dict(query_counts),
        "query_outcome_percentages": {k: round(v / len(query_rows) * 100, 2)
                                        for k, v in query_counts.items()},
        "limitations": [
            "The reviewed subset has zero annotated retrieval hits in the original benchmark.",
            "Relevant unannotated reports are candidate missing labels, not confirmed exhaustive ground truth.",
            "Partial matches are not counted as strong relevance.",
            "A query with no relevant match in the top five may still have relevant reports elsewhere.",
            "The frozen reference set and original retrieval metrics are unchanged."
        ]
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / f"retrieval_review_query_summary{suffix}.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as f:
        writer = csv.DictWriter(f, fieldnames=list(query_rows[0]))
        writer.writeheader()
        writer.writerows(query_rows)
    (args.output_dir / f"retrieval_review_summary{suffix}.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
