import json
from pathlib import Path

import pandas as pd

GOLDEN = Path("data/golden_set_final.jsonl")
MANIFEST = Path("data/manifest_with_dates.csv")
OUTPUT = Path("data/golden_set_with_dates.jsonl")
SUMMARY = Path("outputs/temporal_golden_summary.json")

OPERATIONAL_SNAPSHOT_DATE = "2024-12-24"


def load_jsonl(path):
    with path.open("r", encoding="utf-8-sig") as f:
        return [json.loads(line) for line in f if line.strip()]


def to_iso_date(value):
    if value is None:
        return None
    ts = pd.to_datetime(value, utc=True, errors="coerce")
    if pd.isna(ts):
        return None
    return ts.date().isoformat()


def main():
    golden = load_jsonl(GOLDEN)
    manifest = pd.read_csv(MANIFEST, low_memory=False)

    pub_by_report = {}
    for row in manifest.itertuples():
        pub = row.publication_date
        pub = None if pd.isna(pub) else str(pub)
        pub_by_report[row.NtsbNo] = {
            "publication_date": pub,
            "event_date": to_iso_date(row.EventDate),
        }

    missing_query_ids = []
    missing_similar_ids = set()
    mode_stats = {}

    def ensure_stats(mode_name):
        if mode_name not in mode_stats:
            mode_stats[mode_name] = {
                "n_queries": 0,
                "n_queries_no_eligible": 0,
                "n_dropped_future_total": 0,
                "n_queries_refusal_after_filter": 0,
            }
        return mode_stats[mode_name]

    out_rows = []

    for row in golden:
        query_id = row["id"]
        meta = row["input"].get("metadata", {})
        event_date = to_iso_date(meta.get("event_date"))
        human_refusal = bool(row["reference"].get("refusal", False))

        if query_id not in pub_by_report:
            missing_query_ids.append(query_id)
            query_pub = None
        else:
            query_pub = pub_by_report[query_id]["publication_date"]

        similar = row["reference"].get("similar_cases", [])
        relevant_ids = [c["report_id"] for c in similar]
        for rid in relevant_ids:
            if rid not in pub_by_report:
                missing_similar_ids.add(rid)

        modes = {}
        for mode_name, search_date in [
            ("operational_snapshot", OPERATIONAL_SNAPSHOT_DATE),
            ("historical_as_of_query_publication", query_pub),
            ("historical_as_of_event", event_date),
        ]:
            stats = ensure_stats(mode_name)
            stats["n_queries"] += 1

            if search_date is None:
                eligible, dropped = [], list(relevant_ids)
            else:
                eligible, dropped = [], []
                for rid in relevant_ids:
                    info = pub_by_report.get(rid)
                    pub = info["publication_date"] if info else None
                    if pub is None:
                        dropped.append(rid)
                        continue
                    if pub <= search_date:
                        eligible.append(rid)
                    else:
                        dropped.append(rid)

            expected_refusal_after = human_refusal or (len(eligible) == 0)

            modes[mode_name] = {
                "search_date": search_date,
                "eligible_relevant_report_ids": eligible,
                "dropped_future_relevant_report_ids": dropped,
                "n_relevant_total": len(relevant_ids),
                "n_relevant_eligible": len(eligible),
                "n_relevant_dropped_future": len(dropped),
                "expected_refusal_after_filter": expected_refusal_after,
            }

            if not eligible:
                stats["n_queries_no_eligible"] += 1
            stats["n_dropped_future_total"] += len(dropped)
            if expected_refusal_after:
                stats["n_queries_refusal_after_filter"] += 1

        row["temporal"] = {
            "event_date": event_date,
            "query_publication_date": query_pub,
            "human_refusal": human_refusal,
            "modes": modes,
        }
        out_rows.append(row)

    with OUTPUT.open("w", encoding="utf-8") as f:
        for row in out_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"golden rows:                  {len(out_rows)}")
    print(f"missing query_ids in manifest: {len(missing_query_ids)}")
    if missing_query_ids:
        print("   ", missing_query_ids[:10])
    print(f"missing similar ids:           {len(missing_similar_ids)}")
    if missing_similar_ids:
        print("   ", sorted(missing_similar_ids)[:10])

    print("\nMode summary:")
    for mode_name, stats in mode_stats.items():
        print(f"  {mode_name}:")
        for k, v in stats.items():
            print(f"    {k}: {v}")

    # spot-check
    for row in out_rows:
        if row["id"] == "CEN16LA297":
            print("\nCEN16LA297 temporal:")
            print(json.dumps(row["temporal"], indent=2, ensure_ascii=False))
            break

    SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY.write_text(json.dumps({
        "missing_query_ids": missing_query_ids,
        "missing_similar_report_ids": sorted(missing_similar_ids),
        "mode_stats": mode_stats,
    }, indent=2, ensure_ascii=False))
    print(f"\nwritten: {OUTPUT}")
    print(f"written: {SUMMARY}")


if __name__ == "__main__":
    main()