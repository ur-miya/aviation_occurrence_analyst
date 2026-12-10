import json
import random
from pathlib import Path
from collections import Counter, defaultdict


GOLDEN_PATH = Path("data/golden_set_final.jsonl")
OUTPUT_DIR = Path("data/judge_splits")
SEED = 42

# Previously inspected calibration examples.
CALIBRATION_IDS = {
    "ANC19TA017",
    "ANC22LA048",
    "CEN16FA169",
    "CEN16LA134",
    "CEN16LA297",
}

DEV_TARGETS = {
    "none": 16,
    "partial": 2,
    "full": 2,
}


def get_label(row):
    return row["reference"]["insufficient_evidence_status"]


def save_jsonl(path, rows):
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(
                json.dumps(row, ensure_ascii=False) + "\n"
            )


def main():
    rng = random.Random(SEED)

    with GOLDEN_PATH.open(
        "r", encoding="utf-8-sig"
    ) as f:
        rows = [
            json.loads(line)
            for line in f
            if line.strip()
        ]

    assert len(rows) == 50

    all_ids = {row["id"] for row in rows}

    assert len(all_ids) == len(rows)
    assert CALIBRATION_IDS <= all_ids

    grouped = defaultdict(list)

    for row in rows:
        grouped[get_label(row)].append(row)

    development = []
    validation = []

    for label, target in DEV_TARGETS.items():

        group = sorted(
            grouped[label],
            key=lambda row: row["id"],
        )

        mandatory = [
            row for row in group
            if row["id"] in CALIBRATION_IDS
        ]

        remaining = [
            row for row in group
            if row["id"] not in CALIBRATION_IDS
        ]

        rng.shuffle(remaining)

        needed = target - len(mandatory)

        assert 0 <= needed <= len(remaining)

        development.extend(mandatory)
        development.extend(remaining[:needed])
        validation.extend(remaining[needed:])

    development.sort(key=lambda row: row["id"])
    validation.sort(key=lambda row: row["id"])

    dev_ids = {
        row["id"] for row in development
    }

    val_ids = {
        row["id"] for row in validation
    }

    # Verify split integrity.
    assert len(development) == 20
    assert len(validation) == 30
    assert not dev_ids.intersection(val_ids)
    assert dev_ids.union(val_ids) == all_ids
    assert CALIBRATION_IDS <= dev_ids

    OUTPUT_DIR.mkdir(
        parents=True, exist_ok=True
    )

    save_jsonl(
        OUTPUT_DIR / "development.jsonl",
        development,
    )

    save_jsonl(
        OUTPUT_DIR / "validation.jsonl",
        validation,
    )

    metadata = {
        "seed": SEED,
        "source": str(GOLDEN_PATH),
        "total_count": len(rows),
        "development_count": len(development),
        "validation_count": len(validation),
        "development_distribution": dict(
            Counter(map(get_label, development))
        ),
        "validation_distribution": dict(
            Counter(map(get_label, validation))
        ),
        "calibration_ids": sorted(CALIBRATION_IDS),
        "development_ids": sorted(dev_ids),
        "validation_ids": sorted(val_ids),
        "overlap_count": len(
            dev_ids.intersection(val_ids)
        ),
    }

    with (
        OUTPUT_DIR / "split_metadata.json"
    ).open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print("=" * 60)
    print("JUDGE DATASET SPLIT")
    print("=" * 60)

    print("Total:", len(rows))

    print(
        "Development:",
        len(development),
        dict(Counter(map(get_label, development))),
    )

    print(
        "Validation:",
        len(validation),
        dict(Counter(map(get_label, validation))),
    )

    print("Overlap:", len(dev_ids & val_ids))

    print(
        "All calibration examples in development:",
        CALIBRATION_IDS <= dev_ids,
    )

    print("Output:", OUTPUT_DIR)


if __name__ == "__main__":
    main()