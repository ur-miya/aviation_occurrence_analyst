import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import json
import random
from pathlib import Path
import pandas as pd

MANIFEST = Path("data/manifest_with_dates.csv")

GOLDEN = Path("data/golden_set_with_dates.jsonl")
OUT_DIR = Path("outputs/retrieval_asof")

MODES = ["operational_snapshot", "historical_as_of_query_publication", "historical_as_of_event"]
SYSTEMS = ["B0", "V1", "V2"]


def load_jsonl(path):
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]

def load_publication_dates(path):
    df = pd.read_csv(path, low_memory=False)
    out = {}
    for row in df.itertuples():
        p = row.publication_date
        out[row.NtsbNo] = None if pd.isna(p) else str(p)
    return out


def main():
    golden = {row["id"]: row for row in load_jsonl(GOLDEN)}
    pub_by_report = load_publication_dates(MANIFEST)

    # Load per-query results for each system x mode
    per = {}
    for sys_name in SYSTEMS:
        for mode in MODES:
            path = OUT_DIR / f"{sys_name.lower()}_{mode}_per_query.jsonl"
            if not path.exists():
                continue
            per[(sys_name, mode)] = {r["query_id"]: r for r in load_jsonl(path)}

    # 1. Subset comparison: queries that have eligible labels in all modes
    all_eligible = set(golden)
    for qid, row in golden.items():
        for mode in MODES:
            if row["temporal"]["modes"][mode]["n_relevant_eligible"] == 0:
                all_eligible.discard(qid)
    print(f"Queries eligible in all 3 modes: {len(all_eligible)}")
    print(f"Excluded: {50 - len(all_eligible)}")

    print(f"\n Subset comparison (same queries, {len(all_eligible)}) ")
    print(f"{'sys':<4} {'mode':<40} {'Recall@5':>10} {'nDCG@5':>10}")
    for sys_name in SYSTEMS:
        for mode in MODES:
            key = (sys_name, mode)
            if key not in per:
                continue
            rows = [per[key][qid] for qid in all_eligible if qid in per[key]]
            rec = [r["recall_at_5"] for r in rows if r["recall_at_5"] is not None]
            ndcg = [r["ndcg_at_5"] for r in rows if r["ndcg_at_5"] is not None]
            if rec:
                print(f"{sys_name:<4} {mode:<40} {sum(rec)/len(rec)*100:>9.2f}% {sum(ndcg)/len(ndcg)*100:>9.2f}%")

    # 2. Per-query breakdown
    print("\n CEN16LA297 per-system per-mode ")
    qid = "CEN16LA297"
    row = golden[qid]
    print(f"event_date: {row['temporal']['event_date']}")
    print(f"query_publication_date: {row['temporal']['query_publication_date']}")
    for mode in MODES:
        md = row["temporal"]["modes"][mode]
        print(f"\n  [{mode}] search_date={md['search_date']}")
        print(f"    eligible relevant:   {md['eligible_relevant_report_ids']}")
        print(f"    dropped future:      {md['dropped_future_relevant_report_ids']}")
        for sys_name in SYSTEMS:
            key = (sys_name, mode)
            if key in per and qid in per[key]:
                r = per[key][qid]
                print(f"    {sys_name}: retrieved={r['retrieved']}, recall={r['recall_at_5']}, ndcg={r['ndcg_at_5']}")

    # 3. Random baseline per mode
    print("\n Random baseline (expected recall@5 for random 5 from eligible corpus) ")
    print(f"{'mode':<40} {'avg_N_corpus':>13} {'expected_random_recall':>22}")
    for mode in MODES:
        ns = []
        for qid, row in golden.items():
            md = row["temporal"]["modes"][mode]
            sd = md["search_date"]
            if sd is None:
                continue
            n_corpus = sum(
                1 for pub in pub_by_report.values()
                if pub is not None and pub <= sd
            )
            ns.append(n_corpus)
        if ns:
            avg_n = sum(ns) / len(ns)
            print(f"{mode:<40} {avg_n:>13.0f} {5 / avg_n * 100:>21.2f}%")


if __name__ == "__main__":
    main()