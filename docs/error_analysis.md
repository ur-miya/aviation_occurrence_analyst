# Final Error Analysis

## 1. Evaluation Setup

The error analysis uses the final predictions and common evaluation results for four systems:

- B0: retrieval-only BM25 baseline with fixed-size chunks.
- B1: BM25 retrieval followed by free-text LLM generation.
- V1: structural retrieval, schema-constrained generation and citation validation.
- V2: hybrid retrieval, reranking, schema-constrained generation and citation validation.

All systems are evaluated on the same frozen golden set of 50 queries. Retrieval and factor extraction metrics use 46 eligible non-refusal queries.

The analysis is implemented in `scripts/analyze_errors.py` and uses the final evaluation artifacts in `outputs/common_final`.

## 2. Retrieval Error Analysis

| Metric | B0 | B1 | V1 | V2 |
|---|---:|---:|---:|---:|
| Eligible queries | 46 | 46 | 46 | 46 |
| Zero-recall queries | 29 | 29 | 31 | 28 |
| Nonzero-recall queries | 17 | 17 | 15 | 18 |
| Perfect-recall queries | 0 | 0 | 0 | 1 |
| Reference report occurrences | 171 | 171 | 171 | 171 |
| Retrieved reference occurrences | 25 | 25 | 24 | 25 |
| Missed reference occurrences | 146 | 146 | 147 | 146 |
| Macro Recall@5 | 0.1417 | 0.1417 | 0.1391 | 0.1591 |
| Micro Recall@5 | 0.1462 | 0.1462 | 0.1404 | 0.1462 |
| Macro nDCG@5 | 0.1342 | 0.1342 | 0.1370 | 0.1348 |

Retrieval remains the primary limitation of the evaluated systems. More than half of the eligible queries have no annotated relevant report in the top five results.

V2 achieves the highest macro Recall@5 and the smallest number of zero-recall queries. However, it retrieves the same total number of annotated relevant report occurrences as B0 and B1. Its improvement in macro recall therefore reflects the distribution of successful retrieval across queries rather than an increase in total relevant occurrences retrieved.

V1 achieves the highest nDCG@5, indicating a modest improvement in the ranking of annotated relevant reports.

### Paired Retrieval Comparison

| Comparison | Improved queries | Unchanged queries | Regressed queries |
|---|---:|---:|---:|
| B0 vs. B1 | 0 | 46 | 0 |
| B0 vs. V1 | 6 | 32 | 8 |
| B0 vs. V2 | 9 | 28 | 9 |
| V1 vs. V2 | 7 | 34 | 5 |

B0 and B1 have identical retrieval rankings for all 46 eligible queries, as expected from their shared retrieval component.

The hybrid retrieval architecture of V2 improves recall for seven queries relative to V1 but reduces it for five. Therefore, the retrieval improvements are not uniform across the dataset.

## 3. Factor Extraction Error Decomposition

Reference factors are represented as unique normalized report-factor pairs within each query.

Missed reference factors are divided into two categories:

1. Retrieval-stage misses: the corresponding reference report was not retrieved.
2. Generation-stage exact misses: the corresponding report was retrieved, but the reference factor was not exactly matched in the generated response.

| Metric | B1 | V1 | V2 |
|---|---:|---:|---:|
| Reference factors | 746 | 746 | 746 |
| Unique predicted factors | 191 | 362 | 333 |
| Accessible reference factors | 114 | 99 | 95 |
| Inaccessible reference factors | 632 | 647 | 651 |
| Exact matches | 1 | 37 | 33 |
| Retrieval-stage misses | 632 | 647 | 651 |
| Generation-stage exact misses | 113 | 62 | 62 |
| Unmatched predictions | 190 | 325 | 300 |
| Factor retrieval ceiling | 15.28% | 13.27% | 12.73% |
| Conditional exact recall | 0.88% | 37.37% | 34.74% |
| Retrieval share of exact misses | 84.83% | 91.26% | 91.30% |

The factor retrieval ceiling is the proportion of reference factors whose corresponding reports are present in the retrieved set. Conditional exact recall measures the proportion of these accessible reference factors that are exactly matched by the generated output.

The results indicate that retrieval accounts for approximately 91% of exact factor misses in V1 and V2.

Despite retrieving fewer factor-rich reference reports, both structured systems achieve substantially more exact factor matches than B1. Conditional exact recall increases from 0.88% in B1 to 37.37% in V1 and 34.74% in V2.

These results suggest that structured generation and access to explicitly organized evidence improve factor extraction. However, the effect cannot be attributed exclusively to schema constraints because retrieval and evidence presentation also differ between systems.

The retrieval ceiling is an optimistic report-level bound. Retrieving a report does not guarantee that every relevant passage from that report is supplied to the generation model.

## 4. Exact and Semantic Factor Matching

| Metric | B1 | V1 | V2 |
|---|---:|---:|---:|
| Macro exact factor F1 | 0.0019 | 0.0601 | 0.0644 |
| Macro semantic factor F1 | 0.0402 | 0.0927 | 0.1139 |

Semantic matching produces higher F1 scores than exact matching for all generation systems.

This suggests that exact matching may underestimate extraction performance when predicted factors paraphrase reference annotations.

V2 achieves the highest macro exact and semantic F1, whereas V1 achieves the largest total number of exact matches. These observations are compatible because macro F1 averages query-level performance, while the total match count aggregates individual factors.

Semantic judgments are supplementary and exploratory because the semantic matching task has not been independently validated against human equivalence annotations.

## 5. Refusal Error Analysis

| Metric | V1 | V2 |
|---|---:|---:|
| Evaluated queries | 50 | 50 |
| False negatives | 3 | 3 |
| False positives | 0 | 2 |
| Total refusal errors | 3 | 5 |
| Refusal accuracy | 94% | 90% |
| Refusal recall | 25% | 25% |

Both systems fail to refuse three of the four queries requiring refusal.

Although overall accuracy is high, the dataset is strongly imbalanced. An always-answer baseline achieves 92% accuracy.

Consequently, accuracy alone is insufficient for assessing refusal behavior. Refusal recall reveals that both systems remain unreliable in identifying all cases requiring abstention.

A possible contributing issue is the distinction between sufficient evidence for historical comparison and sufficient evidence for determining the cause of the current occurrence. Historical comparison may remain possible even when the final cause of the current occurrence is undetermined.

This distinction should be investigated in future work without modifying the frozen evaluation labels.

## 6. Evidence Sufficiency Errors

| Reference to predicted label | V1 | V2 |
|---|---:|---:|
| None to partial | 6 | 5 |
| Full to none | 3 | 3 |
| Partial to none | 4 | 2 |
| None to full | 0 | 1 |
| Partial to full | 0 | 1 |
| Total errors | 13 | 12 |
| Accuracy | 74% | 76% |

V2 produces slightly fewer sufficiency classification errors than V1.

The most concerning error category is full insufficiency classified as none, which occurs three times in both systems. These errors indicate disagreement with the reference labels about whether the available evidence supports a meaningful response.

The input narrative may omit investigation findings that are available to human annotators. Consequently, some errors may reflect information asymmetry rather than solely incorrect model reasoning.

## 7. Citation and Evidence Errors

| Metric | B1 | V1 | V2 |
|---|---:|---:|---:|
| Historical evidence items | 180 | 383 | 359 |
| Nonverbatim or unverified passages | 180 | 0 | 0 |
| Evidence authenticity | 0% | 100% | 100% |
| Citation validity | N/A | 100% | 100% |
| Queries with detected citation or guardrail errors | N/A | 0 | 0 |

Both structured systems achieve complete citation validity and verbatim evidence authenticity under the implemented deterministic checks.

The free-text baseline does not enforce verbatim citations. Its evidence passages may therefore be paraphrases, generated explanations or unsupported statements. Failure of verbatim verification does not by itself establish hallucination.

Verbatim authenticity confirms that a passage exists in the cited source but does not establish that the passage logically supports the associated claim.

### Exploratory Evidence-Support Judgments

| Judgment | B1 | V1 | V2 |
|---|---:|---:|---:|
| Supported | 164 | 288 | 267 |
| Partially supported | 12 | 16 | 14 |
| Unsupported | 4 | 79 | 78 |
| Contradicted | 0 | 0 | 0 |
| Evidence support rate | 91.11% | 75.20% | 74.37% |
| Evidence groundedness rate | 0% | 75.20% | 74.37% |

Evidence groundedness requires both verbatim authenticity and a supported evidence judgment.

The high support rate of B1 must be interpreted cautiously because its factor descriptions and evidence passages are derived from generated free text rather than necessarily authentic source quotations.

The evidence-support judge has not demonstrated sufficient reliability to treat its unsupported labels as confirmed system errors. These judgments are therefore reported as exploratory diagnostics rather than definitive quality measurements.

## 8. Main Findings

1. Retrieval is the dominant source of missed reference factors.
2. Structured generation substantially improves conditional factor extraction compared with the free-text baseline.
3. V2 achieves the highest macro retrieval recall and factor F1, but does not outperform V1 on every metric.
4. Both structured systems achieve 100% schema validity and citation validity.
5. Refusal recall remains low despite high overall refusal accuracy.
6. Semantic matching suggests that exact matching underestimates some valid paraphrases, but independent validation remains necessary.

## 9. Limitations

- Relevance annotations may be incomplete; unannotated reports are not necessarily irrelevant.
- Exact factor mismatches may include valid paraphrases.
- Retrieved report availability does not guarantee that all necessary evidence is supplied to the generation model.
- Macro and micro metrics measure different aspects of performance.
- Citation authenticity does not establish logical entailment.
- Semantic matching and evidence-support judgments are exploratory.
- The small number of refusal examples limits conclusions about abstention reliability.
- No statistical significance claims are made.

## 10. Reproduction

Run the following command from the repository root:

```powershell
python scripts/analyze_errors.py --evaluation-dir outputs/common_final --golden data/golden_set_final.jsonl --output-dir outputs/error_analysis_final
```

The analysis requires no additional model calls.

Detailed results, per-query error records and figures are available in `outputs/error_analysis_final`.

## 11. Conclusion

The final evaluation demonstrates that structured, evidence-constrained generation improves factor extraction and citation verifiability relative to free-text generation. Hybrid retrieval provides additional improvements in macro recall and semantic factor F1.

However, retrieval coverage and refusal reliability remain important limitations. Future work should prioritize retrieval quality, evidence selection and better alignment between the intended comparison task and the sufficiency and refusal criteria.

The system should be used as an evidence-supported historical comparison assistant, not as an autonomous aviation accident investigation or safety decision-making system.