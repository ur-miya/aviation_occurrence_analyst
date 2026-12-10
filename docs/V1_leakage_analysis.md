# V1 — Interpretation Leakage Sensitivity Analysis

## 1. Motivation

The golden dataset contains 50 human-annotated aviation occurrences. Although the Probable Cause and Findings sections are excluded from the query input, some narratives contain investigative interpretations that overlap with the final accident conclusions.

During dataset preparation, 17 of the 50 records (34%) were flagged as containing interpretation leakage. Preliminary narrative variants were prepared for these records to remove explicit investigative interpretations while retaining factual observations.

This experiment investigates the sensitivity of V1 to such information.

## 2. Research Question

How does removing investigative interpretations from query narratives affect historical report retrieval, contributing factor extraction, uncertainty assessment, and output reliability?

## 3. Experimental Setup

- Model: qwen3.8-27b
- Historical corpus: 7,333 NTSB reports
- Structural chunks: 89,805
- Retrieval method: section-aware BM25
- Retrieval depth: top 5 historical reports
- Evaluation subset: 17 paired occurrences
- Identical final V1 implementation and evaluation references in both conditions
- Query report excluded from retrieval

Two experimental conditions were evaluated:

- **Full:** Original narrative containing factual observations and investigative interpretations.
- **Preliminary:** Narrative with explicit investigative interpretations removed.

## 4. Reproduction

From the repository root, with the required environment and LLM endpoint configured:

```powershell
$env:PYTHONPATH="src"

python scripts/run_v1.py --leakage-only --output-dir outputs/v1_full_subset

python scripts/run_v1.py --narrative-mode preliminary --output-dir outputs/v1_preliminary
```

Use fresh output directories when reproducing the experiment.

## 5. Results

| Metric | Full | Preliminary | Difference (pp) |
|---|---:|---:|---:|
| Recall@5 | 22.45% | 16.57% | -5.88 |
| nDCG@5 (binary) | 23.20% | 18.63% | -4.57 |
| Exact attributed F1 | 9.04% | 8.01% | -1.03 |
| Per-case F1 | 7.92% | 6.15% | -1.77 |
| Retrieved-case F1 | 37.85% | 41.93% | +4.09 |
| Attribution accuracy | 48.09% | 40.00% | -8.09 |
| Coverage | 47.06% | 41.18% | -5.88 |
| Schema validity | 100% | 100% | 0.00 |
| Citation validity | 100% | 100% | 0.00 |
| Refusal accuracy | 100% | 100% | 0.00 |
| Uncertainty accuracy | 47.06% | 41.18% | -5.88 |
| Evidence sufficiency accuracy | 76.47% | 82.35% | +5.88 |

Differences are calculated from unrounded metric values.

| Efficiency metric | Full | Preliminary |
|---|---:|---:|
| Mean latency | 9.92 s | 9.18 s |
| Total tokens | 111,711 | 109,468 |
| Successful responses | 17/17 | 17/17 |
| Valid generated citations | 132/132 | 106/106 |
| Guardrail-triggered responses | 0 | 0 |

Both conditions achieve complete schema validity and textual citation validity under the implemented deterministic checks.

## 6. Retrieval and Generation Sensitivity

Removing investigative interpretations results in:

- A relative Recall@5 decrease of approximately 26.2%.
- A relative nDCG@5 decrease of approximately 19.7%.
- A relative exact attributed F1 decrease of approximately 11.4%.

These findings suggest that BM25 retrieval benefits from explicit investigative terminology in the original narratives. Retrieval becomes more challenging when the system must rely on factual descriptions rather than established accident mechanisms.

The decrease in exact attributed F1 is consistent with reduced retrieval effectiveness.

Conditional retrieved-case F1 increases from 37.85% to 41.93%. However, the number of eligible queries differs between conditions (nine versus seven). This prevents a direct conclusion that removing investigative interpretations improves generation quality.

## 7. Uncertainty and Evidence Sufficiency

Uncertainty classification accuracy decreases from 47.06% to 41.18%, while evidence sufficiency classification accuracy increases from 76.47% to 82.35%.

These mixed results indicate that removing investigative interpretations does not affect every decision-related metric in the same direction.

Both conditions achieve 100% refusal accuracy. However, none of the 17 reference queries requires refusal, so this experiment cannot establish the ability to detect cases requiring abstention.

## 8. Interpretation

The results demonstrate that the structural RAG system is sensitive to the information available in query narratives.

Investigative interpretations appear to provide useful retrieval signals, and their removal reduces retrieval effectiveness and end-to-end exact factor extraction performance.

Nevertheless, the structural reliability of generated responses is maintained. All responses satisfy the required schema, and all generated citations pass deterministic verification.

The results motivate further investigation of retrieval methods that can identify relevant historical occurrences from factual observations without relying on established causal terminology.

## 9. Limitations

- The experiment covers only 17 occurrences.
- Preliminary narratives may retain postaccident factual observations and are not equivalent to real-time incident reports.
- Historical report relevance annotations may be incomplete.
- Exact factor matching may underestimate semantically correct paraphrases.
- No expected refusal cases occur in this subset; refusal sensitivity cannot be assessed.
- Citation verification establishes textual provenance, not necessarily semantic correctness.
- Some human uncertainty and evidence sufficiency labels depend on final investigation information unavailable in preliminary narratives.
- Conditional generation metrics are calculated over different eligible subsets.
- The experiment uses one execution per condition and does not establish statistical significance.
- The golden set was also used during V1 development, so these results should not be interpreted as independent held-out performance.

## 10. Conclusion

V1 demonstrates sensitivity to interpretation leakage, particularly in historical report retrieval.

Removing investigative interpretations reduces macro Recall@5 by 5.88 percentage points and exact attributed F1 by 1.03 percentage points while preserving complete schema and citation validity.

The original 50-record evaluation is retained for comparison across system versions. This additional paired experiment transparently measures the influence of investigative interpretations without modifying the frozen golden dataset.

## 11. Experimental Artifacts

Full narrative condition: `outputs/v1_full_subset/`

Preliminary narrative condition: `outputs/v1_preliminary/`

Both directories contain aggregate metrics, per-query results, predictions, parsing statistics, and execution traces.