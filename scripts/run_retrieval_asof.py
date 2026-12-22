from __future__ import annotations

import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_PROJECT_ROOT / "src"))

import argparse
import csv
import json
import math

import numpy as np
import pandas as pd

from aviation_b0.config import B0Config
from aviation_b0.run import _build_or_load_index
from aviation_b0.retriever import ReportRetriever
from aviation_v1.config import V1Config
from aviation_v1.index import build_index as build_v1_index
from aviation_v1.tools import ReportTools
from aviation_v2.config import V2Config
from aviation_v2.index import build_index as build_v2_index
from aviation_v2.tools import HybridReportTools


MODES = [
    "operational_snapshot",
    "historical_as_of_query_publication",
    "historical_as_of_event",
]


def load_golden(path: Path):
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]


def load_publication_dates(path: Path) -> dict[str, str | None]:
    df = pd.read_csv(path, low_memory=False)
    out = {}
    for row in df.itertuples():
        p = row.publication_date
        out[row.NtsbNo] = None if pd.isna(p) else str(p)
    return out


def retrieval_metrics(retrieved, relevant, k=5):
    relevant = set(relevant)
    if not relevant:
        return {"recall": None, "ndcg": None, "hits": None}

    retrieved = retrieved[:k]
    seen = set()
    relevance = []
    for rid in retrieved:
        hit = rid in relevant and rid not in seen
        relevance.append(int(hit))
        seen.add(rid)

    hits = sum(relevance)
    recall = hits / len(relevant)
    dcg = sum(rel / math.log2(rank + 2) for rank, rel in enumerate(relevance))
    idcg = sum(1 / math.log2(rank + 2) for rank in range(min(k, len(relevant))))
    return {
        "recall": recall,
        "ndcg": dcg / idcg if idcg > 0 else 0.0,
        "hits": hits,
    }


def allowed_for_mode(mode: str, mode_data: dict, pub_by_report: dict) -> set[str] | None:
    """Return set of eligible report IDs or None (no filter)."""
    if mode == "operational_snapshot":
        return None
    search_date = mode_data["search_date"]
    if search_date is None:
        return set()
    return {
        rid for rid, pub in pub_by_report.items()
        if pub is not None and pub <= search_date
    }


def run_b0_b1(retriever, records, mode, pub_by_report):
    results = []
    for row in records:
        qid = row["id"]
        md = row["temporal"]["modes"][mode]
        allowed = allowed_for_mode(mode, md, pub_by_report)
        narrative = row["input"]["narrative"]

        if allowed is not None and not allowed:
            retrieved = []
        else:
            res = retriever.retrieve(
                narrative, qid, 5, allowed_report_ids=allowed,
            )
            retrieved = res.retrieved

        eligible_relevant = md["eligible_relevant_report_ids"]
        metrics = retrieval_metrics(retrieved, eligible_relevant, k=5)

        results.append({
            "query_id": qid,
            "mode": mode,
            "search_date": md["search_date"],
            "retrieved": retrieved,
            "eligible_relevant": eligible_relevant,
            "n_eligible_relevant": len(eligible_relevant),
            "recall_at_5": metrics["recall"],
            "ndcg_at_5": metrics["ndcg"],
        })
    return results


def run_v1(tools, records, mode, pub_by_report):
    results = []
    for row in records:
        qid = row["id"]
        md = row["temporal"]["modes"][mode]
        allowed = allowed_for_mode(mode, md, pub_by_report)
        narrative = row["input"]["narrative"]

        if allowed is not None and not allowed:
            retrieved = []
        else:
            hits = tools.search_reports(
                narrative, qid, 5, allowed_report_ids=allowed,
            )
            retrieved = [h["report_id"] for h in hits]

        eligible_relevant = md["eligible_relevant_report_ids"]
        metrics = retrieval_metrics(retrieved, eligible_relevant, k=5)

        results.append({
            "query_id": qid,
            "mode": mode,
            "search_date": md["search_date"],
            "retrieved": retrieved,
            "eligible_relevant": eligible_relevant,
            "n_eligible_relevant": len(eligible_relevant),
            "recall_at_5": metrics["recall"],
            "ndcg_at_5": metrics["ndcg"],
        })
    return results


def run_v2(tools, records, mode, pub_by_report):
    results = []
    for row in records:
        qid = row["id"]
        md = row["temporal"]["modes"][mode]
        allowed = allowed_for_mode(mode, md, pub_by_report)
        narrative = row["input"]["narrative"]
        metadata = row["input"].get("metadata", {})

        if allowed is not None and not allowed:
            retrieved = []
        else:
            hits = tools.search_reports(
                narrative, metadata, qid, 5, allowed_report_ids=allowed,
            )
            retrieved = [h["report_id"] for h in hits]

        eligible_relevant = md["eligible_relevant_report_ids"]
        metrics = retrieval_metrics(retrieved, eligible_relevant, k=5)

        results.append({
            "query_id": qid,
            "mode": mode,
            "search_date": md["search_date"],
            "retrieved": retrieved,
            "eligible_relevant": eligible_relevant,
            "n_eligible_relevant": len(eligible_relevant),
            "recall_at_5": metrics["recall"],
            "ndcg_at_5": metrics["ndcg"],
        })
    return results


def summarize(system, mode, results, records):
    recall_vals = [r["recall_at_5"] for r in results if r["recall_at_5"] is not None]
    ndcg_vals = [r["ndcg_at_5"] for r in results if r["ndcg_at_5"] is not None]

    n_dropped_total = sum(
        len(row["temporal"]["modes"][mode]["dropped_future_relevant_report_ids"])
        for row in records
    )

    return {
        "system": system,
        "mode": mode,
        "n_queries": len(results),
        "n_queries_with_eligible_labels": len(recall_vals),
        "n_queries_no_eligible_labels": len(results) - len(recall_vals),
        "n_dropped_future_labels_total": n_dropped_total,
        "recall_at_5": (sum(recall_vals) / len(recall_vals)) if recall_vals else None,
        "ndcg_at_5": (sum(ndcg_vals) / len(ndcg_vals)) if ndcg_vals else None,
    }


def save_per_query(path, results):
    with path.open("w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--golden", type=Path, default=Path("data/golden_set_with_dates.jsonl"))
    p.add_argument("--manifest", type=Path, default=Path("data/manifest_with_dates.csv"))
    p.add_argument("--output-dir", type=Path, default=Path("outputs/retrieval_asof"))
    p.add_argument("--systems", nargs="+", default=["B0", "V1", "V2"])
    p.add_argument("--modes", nargs="+", default=MODES)
    args = p.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    records = load_golden(args.golden)
    pub_by_report = load_publication_dates(args.manifest)
    print(f"Loaded {len(records)} queries, {len(pub_by_report)} publications")

    summaries = []

    if "B0" in args.systems or "B1" in args.systems:
        print("\n[Setup] B0/B1 index...")
        b0_config = B0Config()
        index, chunk_report_ids, _, _ = _build_or_load_index(b0_config)
        retriever = ReportRetriever(index=index, chunk_report_ids=chunk_report_ids)

        for mode in args.modes:
            print(f"  B0/B1 {mode}...")
            results = run_b0_b1(retriever, records, mode, pub_by_report)
            save_per_query(args.output_dir / f"b0_{mode}_per_query.jsonl", results)
            save_per_query(args.output_dir / f"b1_{mode}_per_query.jsonl", results)
            summaries.append(summarize("B0", mode, results, records))
            summaries.append(summarize("B1", mode, results, records))

    if "V1" in args.systems:
        print("\n[Setup] V1 index...")
        v1_config = V1Config()
        v1_index, v1_chunks, v1_reports, _ = build_v1_index(v1_config)
        v1_tools = ReportTools(v1_index, v1_chunks, v1_reports)

        for mode in args.modes:
            print(f"  V1 {mode}...")
            results = run_v1(v1_tools, records, mode, pub_by_report)
            save_per_query(args.output_dir / f"v1_{mode}_per_query.jsonl", results)
            summaries.append(summarize("V1", mode, results, records))

    if "V2" in args.systems:
        print("\n[Setup] V2 index...")
        v2_config = V2Config(output_dir=Path("outputs/v2_full"))
        v2_index, v2_chunks, v2_reports, v2_report_metadata, _ = build_v2_index(v2_config)
        v2_tools = HybridReportTools(v2_index, v2_chunks, v2_reports, v2_report_metadata, v2_config)

        for mode in args.modes:
            print(f"  V2 {mode}...")
            results = run_v2(v2_tools, records, mode, pub_by_report)
            save_per_query(args.output_dir / f"v2_{mode}_per_query.jsonl", results)
            summaries.append(summarize("V2", mode, results, records))

    (args.output_dir / "summary.json").write_text(
        json.dumps(summaries, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    with (args.output_dir / "comparison.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summaries[0].keys()))
        w.writeheader()
        w.writerows(summaries)

    print("\n Summary ")
    print(f"{'sys':<4} {'mode':<40} {'Recall@5':>10} {'nDCG@5':>10} {'n_elig':>7} {'n_none':>7} {'dropped':>8}")
    for s in summaries:
        rec = f"{s['recall_at_5']*100:.2f}%" if s['recall_at_5'] is not None else "N/A"
        ndcg = f"{s['ndcg_at_5']*100:.2f}%" if s['ndcg_at_5'] is not None else "N/A"
        print(f"{s['system']:<4} {s['mode']:<40} {rec:>10} {ndcg:>10} {s['n_queries_with_eligible_labels']:>7} {s['n_queries_no_eligible_labels']:>7} {s['n_dropped_future_labels_total']:>8}")


if __name__ == "__main__":
    main()