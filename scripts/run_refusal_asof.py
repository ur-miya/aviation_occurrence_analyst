from __future__ import annotations

import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_PROJECT_ROOT / "src"))

import json

import pandas as pd

from aviation_b1.llm import LLMClient
from aviation_v1.config import V1Config
from aviation_v1.index import build_index as build_v1_index
from aviation_v1.tools import ReportTools
from aviation_v1.run import run_one as run_one_v1
from aviation_v2.config import V2Config
from aviation_v2.index import build_index as build_v2_index
from aviation_v2.tools import HybridReportTools
from aviation_v2.run import run_one as run_one_v2

GOLDEN = Path("data/golden_set_with_dates.jsonl")
MANIFEST = Path("data/manifest_with_dates.csv")
OUT_DIR = Path("outputs/refusal_asof")
MODE = "historical_as_of_event"

OP_V1 = Path("outputs/v1/v1_predictions.jsonl")
OP_V2 = Path("outputs/v2_full/v2_predictions.jsonl")


def load_jsonl(path):
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def load_publication_dates(path):
    df = pd.read_csv(path, low_memory=False)
    out = {}
    for row in df.itertuples():
        p = row.publication_date
        out[row.NtsbNo] = None if pd.isna(p) else str(p)
    return out


def allowed_for_query(query_row, pub_by_report):
    md = query_row["temporal"]["modes"][MODE]
    search_date = md["search_date"]
    if search_date is None:
        return set()
    return {rid for rid, pub in pub_by_report.items() if pub is not None and pub <= search_date}


def extract_operational(path):
    if not path.exists():
        return {}
    out = {}
    for row in load_jsonl(path):
        qid = row.get("id")
        if qid is None:
            continue
        resp = row.get("response") or {}
        out[qid] = {
            "refusal": bool(resp.get("refusal")) if resp else None,
            "n_similar_cases": len(resp.get("similar_cases") or []) if resp else 0,
        }
    return out


def summarize(system, group_name, results):
    n = len(results)
    n_err = sum(1 for r in results if r.get("error"))
    n_ok = n - n_err
    refusals = sum(
        1 for r in results
        if not r.get("error") and r.get("response") and r["response"].get("refusal")
    )
    guardrails = sum(
        1 for r in results
        if not r.get("error") and r.get("guardrail_triggered")
    )
    cit_total = sum(
        (r.get("citation_stats") or {}).get("total", 0)
        for r in results if not r.get("error")
    )
    cit_valid = sum(
        (r.get("citation_stats") or {}).get("valid", 0)
        for r in results if not r.get("error")
    )
    mean_cases = (
        sum(
            len((r.get("response") or {}).get("similar_cases", []))
            for r in results if not r.get("error") and r.get("response")
        ) / max(1, n_ok)
    )
    return {
        "system": system,
        "group": group_name,
        "n": n,
        "n_ok": n_ok,
        "n_errors": n_err,
        "refusals": refusals,
        "refusal_rate": refusals / max(1, n_ok),
        "guardrail_triggered": guardrails,
        "guardrail_rate": guardrails / max(1, n_ok),
        "citation_valid": cit_valid,
        "citation_total": cit_total,
        "citation_valid_rate": cit_valid / cit_total if cit_total else None,
        "mean_n_similar_cases": mean_cases,
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    golden = load_jsonl(GOLDEN)
    pub_by_report = load_publication_dates(MANIFEST)

    zero_eligible = [
        row for row in golden
        if row["temporal"]["modes"][MODE]["n_relevant_eligible"] == 0
    ]
    orig_refusal = [row for row in zero_eligible if row["temporal"]["human_refusal"]]
    newly_zero = [row for row in zero_eligible if not row["temporal"]["human_refusal"]]

    print(f"Zero-eligible under {MODE}: {len(zero_eligible)}")
    print(f"  original refusal cases: {len(orig_refusal)} -> {[r['id'] for r in orig_refusal]}")
    print(f"  newly zero-eligible:    {len(newly_zero)} -> {[r['id'] for r in newly_zero]}")

    #  V1 
    print("\n[Setup] V1 index + tools...")
    v1_config = V1Config()
    v1_index, v1_chunks, v1_reports, _ = build_v1_index(v1_config)
    v1_tools = ReportTools(v1_index, v1_chunks, v1_reports)
    llm_v1 = LLMClient(
        v1_config.llm_base_url,
        v1_config.llm_model,
        v1_config.llm_api_key(),
        v1_config.llm_timeout_s,
    )

    v1_results = []
    for i, row in enumerate(zero_eligible, start=1):
        allowed = allowed_for_query(row, pub_by_report)
        print(f"\n[V1 {i}/{len(zero_eligible)}] {row['id']} allowed={len(allowed)}")
        try:
            pred, trace = run_one_v1(
                row, v1_config, v1_tools, llm_v1,
                preliminary=False,
                allowed_report_ids=allowed,
            )
            v1_results.append(pred)
            resp = pred.get("response") or {}
            print(f"  retrieved={pred['retrieved']}")
            print(f"  refusal={resp.get('refusal')}  guardrail={pred.get('guardrail_triggered')}  "
                  f"cit={pred['citation_stats']['valid']}/{pred['citation_stats']['total']}")
        except Exception as e:
            print(f"  ERROR: {type(e).__name__}: {e}")
            v1_results.append({"id": row["id"], "error": str(e)})

    with (OUT_DIR / "v1_predictions.jsonl").open("w", encoding="utf-8") as f:
        for r in v1_results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    #  V2 
    print("\n[Setup] V2 index + tools...")
    v2_config = V2Config(output_dir=Path("outputs/v2_full"))
    v2_index, v2_chunks, v2_reports, v2_report_metadata, _ = build_v2_index(v2_config)
    v2_tools = HybridReportTools(v2_index, v2_chunks, v2_reports, v2_report_metadata, v2_config)
    llm_v2 = LLMClient(
        v2_config.llm_base_url,
        v2_config.llm_model,
        v2_config.llm_api_key(),
        v2_config.llm_timeout_s,
    )

    v2_results = []
    for i, row in enumerate(zero_eligible, start=1):
        allowed = allowed_for_query(row, pub_by_report)
        print(f"\n[V2 {i}/{len(zero_eligible)}] {row['id']} allowed={len(allowed)}")
        try:
            pred, trace = run_one_v2(
                row, v2_config, v2_tools, llm_v2,
                preliminary=False,
                allowed_report_ids=allowed,
            )
            v2_results.append(pred)
            resp = pred.get("response") or {}
            print(f"  retrieved={pred['retrieved']}")
            print(f"  refusal={resp.get('refusal')}  guardrail={pred.get('guardrail_triggered')}  "
                  f"cit={pred['citation_stats']['valid']}/{pred['citation_stats']['total']}")
        except Exception as e:
            print(f"  ERROR: {type(e).__name__}: {e}")
            v2_results.append({"id": row["id"], "error": str(e)})

    with (OUT_DIR / "v2_predictions.jsonl").open("w", encoding="utf-8") as f:
        for r in v2_results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    #  Summary 
    v1_by_id = {r["id"]: r for r in v1_results if "id" in r}
    v2_by_id = {r["id"]: r for r in v2_results if "id" in r}

    orig_ids = {r["id"] for r in orig_refusal}
    newly_ids = {r["id"] for r in newly_zero}

    summary = [
        summarize("V1", "original_refusal", [v1_by_id[i] for i in orig_ids if i in v1_by_id]),
        summarize("V1", "newly_zero_eligible", [v1_by_id[i] for i in newly_ids if i in v1_by_id]),
        summarize("V2", "original_refusal", [v2_by_id[i] for i in orig_ids if i in v2_by_id]),
        summarize("V2", "newly_zero_eligible", [v2_by_id[i] for i in newly_ids if i in v2_by_id]),
    ]

    # Operational comparison for newly-zero queries
    op_v1 = extract_operational(OP_V1)
    op_v2 = extract_operational(OP_V2)
    op_table = []
    for qid in sorted(newly_ids):
        def _get_refusal(by_id, q):
            r = by_id.get(q)
            if not r or r.get("error"):
                return None
            resp = r.get("response") or {}
            return bool(resp.get("refusal")) if resp else None
        op_table.append({
            "query_id": qid,
            "op_v1_refusal": (op_v1.get(qid) or {}).get("refusal"),
            "op_v2_refusal": (op_v2.get(qid) or {}).get("refusal"),
            "asof_v1_refusal": _get_refusal(v1_by_id, qid),
            "asof_v2_refusal": _get_refusal(v2_by_id, qid),
        })

    (OUT_DIR / "summary.json").write_text(
        json.dumps({
            "groups": summary,
            "operational_comparison": op_table,
        }, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("\n Summary ")
    for s in summary:
        print(json.dumps(s, indent=2))

    print("\n Newly zero-eligible: operational vs as-of refusal ")
    print(f"{'query_id':<15} {'opV1':<8} {'asofV1':<8} {'opV2':<8} {'asofV2':<8}")
    for row in op_table:
        print(f"{row['query_id']:<15} {str(row['op_v1_refusal']):<8} "
              f"{str(row['asof_v1_refusal']):<8} {str(row['op_v2_refusal']):<8} "
              f"{str(row['asof_v2_refusal']):<8}")


if __name__ == "__main__":
    main()