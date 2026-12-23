"""Prepare a blinded sample for evidence-support judge validation."""

import csv
import json
import random
from collections import defaultdict
from pathlib import Path

SEED = 42
SAMPLES_PER_SYSTEM_AND_LABEL = 5

LABELS = (
    "partially_supported",
    "unsupported",
    "supported",
)

SOURCES = {
    "V1": Path("outputs/common_final/v1_per_query.jsonl"),
    "V2": Path("outputs/common_final/v2_per_query.jsonl"),
}

OUTPUT_DIR = Path("outputs/review_improvements")


def normalize(text):
    return " ".join(text.casefold().split())


def pair_key(item):
    return (
        normalize(item["factor"]),
        normalize(item["evidence"]),
    )


def main():
    rng = random.Random(SEED)
    groups = defaultdict(list)

    # Load existing judge results.
    for system, path in SOURCES.items():
        with path.open(encoding="utf-8-sig") as f:
            for line in f:
                if not line.strip():
                    continue

                record = json.loads(line)

                for item in record.get("judged_evidence", []):
                    if item.get("judge_failed"):
                        continue

                    if not item.get("historical"):
                        continue

                    if not item.get("authentic"):
                        continue

                    label = item.get("support")

                    if label not in LABELS:
                        continue

                    if not item.get("factor") or not item.get("evidence"):
                        continue

                    groups[(system, label)].append({
                        "system": system,
                        "query_id": record["query_id"],
                        "report_id": item["report_id"],
                        "factor": item["factor"],
                        "evidence": item["evidence"],
                        "judge_label": label,
                        "judge_rationale": item.get("support_rationale", ""),
                    })

    # Sample distinct factor-citation pairs.
    selected = []
    used_pairs = set()

    for label in LABELS:
        for system in SOURCES:
            candidates = groups[(system, label)].copy()
            rng.shuffle(candidates)

            count = 0

            for item in candidates:
                key = pair_key(item)

                if key in used_pairs:
                    continue

                selected.append(item)
                used_pairs.add(key)
                count += 1

                if count == SAMPLES_PER_SYSTEM_AND_LABEL:
                    break

            if count != SAMPLES_PER_SYSTEM_AND_LABEL:
                raise ValueError(
                    f"Insufficient unique pairs for {system}/{label}"
                )

            print(f"{system} | {label}: {count} sampled")

    # Hide the original judge labels by shuffling the sample.
    rng.shuffle(selected)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    review_path = OUTPUT_DIR / "evidence_support_review.csv"
    key_path = OUTPUT_DIR / "evidence_support_review_key.jsonl"

    if review_path.exists() or key_path.exists():
        raise FileExistsError(
            "Review artifacts already exist. "
            "Existing annotations will not be overwritten."
        )

    fields = [
        "sample_id",
        "factor",
        "evidence",
        "human_label",
        "reviewer_rationale",
        "reviewer",
    ]

    with review_path.open(
        "w", encoding="utf-8-sig", newline=""
    ) as review_file, key_path.open(
        "w", encoding="utf-8"
    ) as key_file:

        writer = csv.DictWriter(review_file, fieldnames=fields)
        writer.writeheader()

        for i, item in enumerate(selected, start=1):
            sample_id = f"ES{i:03d}"

            writer.writerow({
                "sample_id": sample_id,
                "factor": item["factor"],
                "evidence": item["evidence"],
                "human_label": "",
                "reviewer_rationale": "",
                "reviewer": "",
            })

            key_file.write(
                json.dumps(
                    {"sample_id": sample_id, **item},
                    ensure_ascii=False,
                ) + "\n"
            )

    print("\n========== EVIDENCE SUPPORT REVIEW ==========")
    print("Sample size:", len(selected))
    print("Random seed:", SEED)
    print("Review file:", review_path)
    print("Answer key:", key_path)


if __name__ == "__main__":
    main()