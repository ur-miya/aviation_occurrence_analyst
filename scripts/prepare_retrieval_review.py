
import csv
import json
import hashlib
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aviation_eval.report_context import ReportContextLoader


OUTPUT_DIR = ROOT / "outputs" / "review_improvements"

CORPUS_PATH = (
    ROOT / "data" /
    "final_reports_2016-23_cons_2024-12-24.csv"
)

EXPECTED_SHA256 = (
    "acdbe209d719f3ca16371c35a27e825f76"
    "fb5fecae26ced3978d85b66d86793f"
)

ZERO_HITS_PATH = OUTPUT_DIR / "zero_hit_queries.csv"

PACKETS_DIR = OUTPUT_DIR / "review_packets"
PACKETS_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 1. Verify the original corpus
# ==========================================

with CORPUS_PATH.open("rb") as f:
    actual_hash = hashlib.file_digest(
        f, "sha256"
    ).hexdigest()

if actual_hash != EXPECTED_SHA256:
    raise RuntimeError(
        f"Corpus hash mismatch: {actual_hash}"
    )

print("Corpus SHA256 verified.")


# ==========================================
# 2. Load zero-hit queries
# ==========================================

with ZERO_HITS_PATH.open(
    "r", encoding="utf-8-sig", newline=""
) as f:
    queries = list(csv.DictReader(f))

assert len(queries) == 28
assert len({q["query_id"] for q in queries}) == 28

report_ids = {
    report_id
    for query in queries
    for report_id in query["retrieved_ids"].split(";")
    if report_id
}

print(f"Zero-hit queries: {len(queries)}")
print(f"Unique retrieved reports: {len(report_ids)}")


# ==========================================
# 3. Load original investigation evidence
# ==========================================

loader = ReportContextLoader(
    corpus_path=CORPUS_PATH,
    report_ids=report_ids,
)

print(f"Loaded reports: {len(loader.reports)}")


# ==========================================
# 4. Generate review packets
# ==========================================

all_pairs = []
missing_analysis = []

for query in queries:

    query_id = query["query_id"]
    retrieved_ids = query["retrieved_ids"].split(";")

    assert len(retrieved_ids) == 5
    assert len(set(retrieved_ids)) == 5
    assert query_id not in retrieved_ids

    lines = [
        f"# Retrieval review: {query_id}",
        "",
        "## Query narrative",
        "",
        query["narrative"],
        "",
        "## Query metadata",
        "",
        f"- Aircraft category: {query['aircraft_category']}",
        f"- Aircraft model: {query['aircraft_make_model']}",
        f"- Phase: {query['phase']}",
        f"- Weather: {query['weather']}",
        "",
    ]

    for rank, report_id in enumerate(
        retrieved_ids, start=1
    ):

        context = loader.reports[report_id]

        if not context["analysis"]:
            missing_analysis.append(report_id)

        pair = {
            "query_id": query_id,
            "query_narrative": query["narrative"],
            "query_aircraft_category": query["aircraft_category"],
            "query_phase": query["phase"],
            "query_weather": query["weather"],
            "rank": rank,
            "report_id": report_id,
            "analysis": context["analysis"],
            "probable_cause": context["probable_cause"],
            "findings": context["findings"],
        }

        all_pairs.append(pair)

        lines.extend([
            "---",
            "",
            f"## Rank {rank}: {report_id}",
            "",
            "### Analysis",
            "",
            context["analysis"] or "[Missing]",
            "",
            "### Probable Cause",
            "",
            context["probable_cause"] or "[Missing]",
            "",
            "### Findings",
            "",
            context["findings"] or "[Missing]",
            "",
            "### Manual assessment",
            "",
            "- Relevance:",
            "- Failure category:",
            "- Rationale:",
            "",
        ])

    packet_path = PACKETS_DIR / f"{query_id}.md"

    packet_path.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )


# ==========================================
# 5. Save machine-readable review evidence
# ==========================================

assert len(all_pairs) == 140

jsonl_path = OUTPUT_DIR / "retrieval_review_evidence.jsonl"

with jsonl_path.open("w", encoding="utf-8") as f:
    for pair in all_pairs:
        f.write(
            json.dumps(pair, ensure_ascii=False) + "\n"
        )

summary = {
    "queries": len(queries),
    "unique_reports": len(report_ids),
    "report_query_pairs": len(all_pairs),
    "review_packets": len(queries),
    "missing_analysis_ids": sorted(set(missing_analysis)),
    "corpus_sha256": actual_hash,
    "golden_labels_included_in_packets": False,
}

with (
    OUTPUT_DIR / "review_packet_summary.json"
).open("w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2)


print("\n========== REVIEW PACKETS ==========")
print(f"Queries: {len(queries)}")
print(f"Report-query pairs: {len(all_pairs)}")
print(f"Review packets: {len(queries)}")
print(f"Missing Analysis: {len(set(missing_analysis))}")
print(f"Saved to: {PACKETS_DIR}")
