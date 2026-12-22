# Temporal Validity and Search Date

## Data

- `publication_date` = NTSB CAROL `OriginalPublishedDate` from the source CSV, joined to `manifest.csv` by `NtsbNo` (`scripts/enrich_manifest_with_dates.py`).
- `docket_publication_date` = `DocketOriginalPublishedDate` (kept for provenance; not used as `search_date`).
- Output: `data/manifest_with_dates.csv`.

## Modes

Three search modes are evaluated over the same 50-query golden set(`data/golden_set_with_dates.jsonl`):

| Mode | `search_date` | Meaning |
|---|---|---|
| `operational_snapshot` | 2024-12-24 | current pipeline |
| `historical_as_of_query_publication` | `query_report.publication_date` | analyst starts review when the query's own report is published |
| `historical_as_of_event` | `query_report.event_date` | strict as-of: analyst works immediately after the event |

For each mode, `eligible_relevant_report_ids` are the annotated `similar_cases`whose `publication_date <= search_date`; the rest are recorded in `dropped_future_relevant_report_ids`.

## Implementation

- `BM25Index.score_with_filter(query_text, allowed_mask)` — recomputes IDF and `avg_doc_length` on the allowed subset, so corpus statistics reflect only reports available as of `search_date`. Non-allowed documents receive score 0.
- `ReportRetriever.retrieve(..., allowed_report_ids=None)` — exact as-of BM25 retrieval when a set is provided.
- `HybridReportTools.search_reports(..., allowed_report_ids=None)` — exact as-of BM25 (via `score_with_filter`) and exact as-of dense: query embedding scored by dot product against eligible vectors extracted once via `faiss.IndexFlatIP.reconstruct_n`. No index rebuild is required. The reranker and soft metadata boost operate on the fused candidate pool, which is already restricted by `allowed_report_ids`.
- `scripts/run_retrieval_asof.py` — retrieval-only evaluation across systems and modes; outputs `outputs/retrieval_asof/summary.json` and `comparison.csv`.
- `scripts/analyze_asof_leakage.py` — subset comparison, per-query case study for `CEN16LA297`, and random baseline.

## Sanity check

`operational_snapshot` reproduces the published README numbers exactly:

| System | Recall@5 | nDCG@5 |
|---|---:|---:|
| B0 | 14.17% | 13.42% |
| B1 | 14.17% | 13.42% |
| V1 | 13.91% | 13.70% |
| V2 | 15.91% | 13.48% |

This confirms the as-of evaluation uses the same corpus, BM25 parameters, embedding model, reranker, and query set. The operational sanity check confirms V2 FAISS reproduces the original README numbers exactly.

## Retrieval results by mode

| System | Mode | Recall@5 | nDCG@5 | n_queries_with_labels | n_queries_no_eligible | dropped_future_labels |
|---|---|---:|---:|---:|---:|---:|
| B0 | operational | 14.17% | 13.42% | 46 | 4 | 0 |
| B0 | query_publication | 26.28% | 21.67% | 39 | 11 | 72 |
| B0 | event | 20.83% | 15.42% | 30 | 20 | 117 |
| V1 | operational | 13.91% | 13.70% | 46 | 4 | 0 |
| V1 | query_publication | 24.79% | 18.57% | 39 | 11 | 72 |
| V1 | event | 15.00% | 12.92% | 30 | 20 | 117 |
| V2 | operational | 15.91% | 13.48% | 46 | 4 | 0 |
| V2 | query_publication | 23.08% | 15.82% | 39 | 11 | 72 |
| V2 | event | 20.00% | 10.91% | 30 | 20 | 117 |

## Interpretation

Absolute Recall@5 is higher in as-of modes than in operational mode. This is not an improvement claim. Two effects stack in the same direction:

1. The eligible corpus is smaller (fewer distractor reports).
2. The eligible label set is smaller (`future` annotations removed from the
 denominator).

### Random-retrieval baseline

Expected Recall@5 for a random top-5 from the eligible corpus is `5 / N_corpus` per query. Using the average `N_corpus` per mode:

| Mode | avg N_corpus | expected random Recall@5 | B0 Recall@5 | lift |
|---|---:|---:|---:|---:|
| operational | 7333 | 0.068% | 14.17% | ~208x |
| query_publication | 3817 | 0.131% | 26.28% | ~201x |
| event | 2564 | 0.195% | 20.83% | ~107x |

Lift over random remains high in all modes; it drops by roughly 2x from operational to event mode. This confirms that as-of retrieval is not "much harder" — it is a smaller task with a smaller label set — but the retrieval system still performs far above chance.

### Subset comparison (30 queries with eligible labels in all three modes)

| System | operational | query_publication | event |
|---|---:|---:|---:|
| B0 | 13.89% | 18.61% | 20.83% |
| V1 | 12.22% | 16.67% | 15.00% |
| V2 | 11.78% | 17.22% | 20.00% |

Restricting to a common query set controls for query selection but not for corpus size or label-set size. Absolute recall still rises.

### `CEN16LA297` case study

| Mode | B0 retrieved | `ERA18LA259` in top-5? |
|---|---|---|
| operational | `WPR22LA334`, `CEN17LA317`, `ERA18LA259`, `CEN17LA014`, `CEN19LA265` | yes (rank 3) |
| query_publication | `CEN17LA317`, `ERA18LA259`, `CEN17LA014`, `ERA17LA019`, `CEN18LA329` | yes (rank 2) |
| event | `GAA16CA298`, `ERA16LA091`, `WPR16CA077`, `ERA16CA203`, `GAA16CA166` | no; all retrieved are 2016-era |

Under strict as-of the future report is not retrievable.

## Refusal under as-of-event retrieval

To probe whether the refusal mechanism handles the "as-of eligible corpus exists, but no annotated relevant evidence" case, V1 and V2 were re-run on the 20 zero-eligible queries under `historical_as_of_event` (index restricted to reports published by each query's event date).

The 20 zero-eligible queries split into:

- **4 original refusal cases** (`human_refusal = True`) — same as the operational refusal set.
- **16 newly zero-eligible** (`human_refusal = False`) — answered in the operational pipeline, but with zero eligible annotations under as-of.

### Retrieval score vs refusal decision

For the 20 zero-eligible queries under `historical_as_of_event`, the refusal decision is not correlated with retrieval score:

| Query | Decision | top-1 score | top-5 mean | n_cases |
|---|---|---:|---:|---:|
| CEN16LA297 | refused | 260.7 | 249.5 | 0 |
| ERA16LA137 | refused | 46.0 | 46.0 | 0 |
| WPR17FA215 | refused | 117.6 | 116.5 | 0 |
| CEN16LA134 | refused | 72.2 | 64.7 | 0 |
| CEN18LA313 | answered | 312.5 | 283.9 | 1 |
| GAA17CA292 | answered | 246.6 | 239.7 | 2 |
| CEN16FA169 | answered | 95.8 | 90.8 | 0 |

Refused queries span the full range of retrieval scores (45.97–260.7), and answered queries occupy the same range (95.8–312.5). The highest-scoring query in the set (`CEN16LA297`, top-1 = 260.7) is refused. This rules out a simple "low retrieval score - refusal" explanation: the refusal decision is driven by narrative content and LLM judgment, not by retrieval score.

### Results

| System | Group | n | Refusals | Refusal rate | Guardrail | Citation valid |
|---|---|---:|---:|---:|---:|---:|
| V1 | original_refusal | 4 | 1 | 25% | 0 | 15 / 15 (100%) |
| V1 | newly_zero_eligible | 16 | 4 | 25% | 0 | 84 / 84 (100%) |
| V2 | original_refusal | 4 | 1 | 25% | 0 | 17 / 17 (100%) |
| V2 | newly_zero_eligible | 16 | 4 | 25% | 1 | 73 / 74 (98.6%) |

Newly-zero queries answered by V1/V2 produce citations that are verbatim-valid (authentic source passages) but not relevant by annotation. The V2 guardrail triggered once — from one invalid citation, not from irrelevance.

### Operational comparison

All 16 newly-zero queries were answered in the operational pipeline (`opV1 = opV2 = False`). Under as-of-event, 4 flip to refusal (the same 4 for V1 and V2). This is a 25% flip rate from operational answer to as-of refusal, matching the operational refusal recall of 25% (1/4) on original refusal cases — the refusal mechanism triggers at roughly the same low rate in both regimes.

### Limitations

- The current pipeline defers the question of whether the absence of annotated relevant evidence should trigger refusal is a design choice to LLM judgment and citation verification.
- No re-annotation of contributing factors was performed under as-of-event; factor-level precision/recall under as-of is not reported.
- Refusal evaluation is at the retrieval-eligible level, not re-annotated ground-truth level: "no annotated relevant report" is a proxy for "insufficient evidence".