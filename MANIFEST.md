# Corpus Manifest v1.0

Frozen snapshot of the searchable corpus used to build and evaluate `golden_set_v1.0`.

## Source

- **Dataset:** Zenodo NTSB final reports CSV, 2016–2023
- **File:** `final_reports_2016-23_cons_2024-12-24.csv`
- **Original DOI:** [FILL with DOI - Jullanar]
- **Snapshot date:** [FILL with the date of CSV export]

## Filters applied

Only reports matching **all** of the following are in the searchable corpus:

| Filter | Field | Value |
|---|---|---|
| Mode | `Mode` | `Aviation` |
| Report status | `ReportStatus` | `Completed` |
| Report type | `MostRecentReportType` | `Final` |
| Minimum text length | `rep_text` | ≥ 2000 characters |
| Single-aircraft only | `AirCraftCategory` | no comma |

## Totals

- **Records in corpus:** 7333
- **Year range:** `2016-01-01` to `2023-12-31`
- **CSV SHA256:** `d6d5c26a95ac48e06a693ee0828c4d7cb5a6a73269de0b6adaa84a8a5118384a`

## Distribution (from manifest.csv)

- **Category:** AIR 6304, HELI 695, GLI 119, GYRO 68, WSFT 54, BALL 54, PPAR 19, UNMANNED 12, ULTR 6, UNK 1, BLIM 1
- **Weather:** VMC 6971, IMC 288, Unknown 74

## Relationship to golden set

- **Manifest (searchable corpus):** 7333 records - all reports matching filters.
- **Golden set (queries):** 50 records - subset of manifest (held-out evaluation queries).
- **During annotation:** to generate similar_case candidates, the query's own record was masked out (effective pool = 7333 − 50 = 7283).
- **During eval:** for each query, the query's `id` is masked out of the retrieval index before search (self-leakage prevention). Effective pool per query = 7332.

## Files

| File | Purpose |
|---|---|
| `data/manifest.csv` | One row per report in searchable corpus (7333 rows) |
| `data/golden_set_final.jsonl` | 50 held-out evaluation records |
| `MANIFEST.md` (this file) | Frozen snapshot description |

## Reproducibility contract

1. **All evaluation numbers in EVAL_REPORT.md were measured against this exact manifest.**  
2. **Retrieval index is built ONLY from records in `manifest.csv`.**  Adding new reports requires bumping manifest version (v1.0 to v1.1).
3. **Query exclusion:** For each query in `golden_set_final.jsonl`, that query's own `id` is masked out of the retrieval index before search (self-leakage prevention).
4. **Golden set is frozen:** `golden_set_final.jsonl` is tagged `golden-set-v1.0` in git. Any change requires new version.

## Known limitations

- **VMC-heavy:** ~96% of corpus is VMC; IMC cases are rare (golden set includes deliberate IMC/Convective cases to address this - see ANNOTATION_NOTES.md).
- **Refusal-friendly:** Golden set includes 4 refusal cases (8%) to test abstention behavior.
- **Report truncation:** CSV `Findings` column uses full NTSB taxonomy, `rep_text` uses abbreviated forms. See ANNOTATION_NOTES.md §Factor normalization.

## How to use

```python
import pandas as pd
manifest = pd.read_csv('data/manifest.csv')

# Load corpus text for these IDs from original CSV
full = pd.read_csv('final_reports_2016-23_cons_2024-12-24.csv', sep=';', low_memory=False)
corpus = full[full['NtsbNo'].isin(manifest['NtsbNo'])]
assert len(corpus) == len(manifest), "Corpus does not match manifest!"

# Now build BM25/FAISS index from `corpus['rep_text']`
```