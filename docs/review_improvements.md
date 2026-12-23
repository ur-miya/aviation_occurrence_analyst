# Supplementary review improvements: Blocks 2 and 4

This report documents the additional experiments requested in the preliminary course review. It supplements the original common evaluation of the Aviation Occurrence Analyst. The frozen golden set, original retrieval rankings, original end-to-end predictions, and original evaluation metrics have not been replaced by the supplementary results.

## 1. Block 2 — Evidence-support judge validation and calibration

### 1.1 Evaluation task

The evidence-support judge evaluates a specific generated historical contributing factor against its cited passage. Its task is different from:

- **Citation authenticity:** whether a passage occurs verbatim in the cited report.
- **Evidence/context sufficiency:** whether available information is sufficient for the occurrence-analysis decision.
- **Semantic factor matching:** whether a generated factor is equivalent to an annotated reference factor.

A passage can be authentic but not establish every detail of the generated factor. Conversely, a short categorical Findings row can establish a factor without providing a full causal narrative.

### 1.2 Reviewed sample

The sample was drawn from the existing V1 and V2 `judged_evidence` records in `outputs/common_final/`. We selected five authentic historical factor–citation pairs per system and original judge verdict (supported, partially supported, unsupported), using seed 42. Duplicate normalized factor–citation pairs were excluded. The 30 selected items were shuffled and the original verdicts stored in a separate answer key.

The reviewer evaluated each claim against its cited passage using three categories:

| Label | Criterion |
|---|---|
| Supported | The passage establishes all material parts of the factor. |
| Partially supported | A substantive part is established, but additional material detail or certainty is not. |
| Unsupported | The passage does not substantiate the factor. |

Initial annotations and rationales were prepared by Joullanar. Original judge verdicts were excluded from the annotation sheet.
### 1.3 Original judge results

| Reference label / original judge verdict | Supported | Partially supported | Unsupported |
|---|---:|---:|---:|
| Supported | 10 | 10 | 9 |
| Partially supported | 0 | 0 | 1 |
| Unsupported | 0 | 0 | 0 |

The review found 29 supported pairs and one partially supported pair. Consequently, 19 of 29 supported pairs were downgraded by the judge. Agreement was 10/30 (33.33%), macro-F1 was 0.1709, and Cohen's kappa was 0.0000. These figures concern the stratified sample, not the full population of predictions.

Examples from the review:

- **ES002 (V1, WPR19LA006 → GAA17CA315):** the factor “Crosswind — effect on operation” is explicitly present in the cited Findings among other findings. The original judge marked it unsupported; the reviewer marked it supported.
- **ES019 (V2, WPR17LA138 → ERA17LA227):** the cited passage explicitly establishes partial engine power loss during initial climb, while its reason is unknown. The factor states the event, not an unexplained underlying reason. The reviewer marked it supported; the original judge marked it unsupported.
- **ES027 (V2, CEN19FA124 → ERA23LA320):** the Findings establish “Lack of action - Pilot” but do not identify failure to feather the propeller as that action. The reviewer marked the more specific factor partially supported; the original judge marked it unsupported.

These disagreements motivated a separate evidence-support prompt revision.

### 1.4 Calibration protocol

The original common evaluation used Llama 3.1 8B through local Ollama's OpenAI-compatible endpoint, temperature 0 and a maximum of 512 completion tokens. The supplementary experiment used the same model and decoding configuration. Its revised rubric explicitly recognizes compressed NTSB Findings rows, reorderings of actor and condition, exact categorical matches among additional findings, and the difference between uncertainty about an event's cause and uncertainty about whether the event occurred. It retains separate labels for supported, partially supported, unsupported and contradicted, and requires a schema-valid JSON verdict.

The existing 30 reviewed pairs informed the revision and were therefore treated as **development data**. We additionally constructed 12 synthetic diagnostic cases, three for each of the four verdict classes, to check that the revision did not simply label all examples supported. Both prompts were run on the synthetic cases with the same request protocol. These constructed diagnostics are not an independent held-out set of real investigations.

The experiment ran 54 new judge calls: 30 for the revised prompt on development pairs and 24 for the original and revised prompts on the 12 diagnostics. The original development verdicts were reused from the saved evaluation. The standalone calibration script leaves the previously frozen production prompts and outputs unchanged. Responses are validated against the original evidence-support schema; a unique valid JSON object may be extracted from surrounding prose or Markdown, and raw responses and parsing status are retained.

### 1.5 Results

| Dataset and metric | Original | Calibrated |
|---|---:|---:|
| Reviewed development pairs: correct / total | 10/30 | 23/30 |
| Reviewed development pairs: accuracy | 33.33% | 76.67% |
| Reviewed development pairs: macro-F1 (three classes) | 0.1709 | 0.3617 |
| Reviewed development pairs: Cohen's kappa | 0.0000 | 0.1732 |
| Synthetic diagnostics: correct / total | 4/12 | 5/12 |
| Synthetic diagnostics: accuracy | 33.33% | 41.67% |
| Synthetic diagnostics: macro-F1 (four classes) | 0.2404 | 0.3447 |
| Synthetic diagnostics: Cohen's kappa | 0.1111 | 0.2222 |
| Invalid responses in the new calls | 0 | 0 |

The revised development confusion matrix is:

| Reference label / calibrated judge verdict | Supported | Partially supported | Unsupported |
|---|---:|---:|---:|
| Supported | 22 | 7 | 0 |
| Partially supported | 0 | 1 | 0 |
| Unsupported | 0 | 0 | 0 |

Development accuracy increased by 43.33 percentage points. The calibrated judge correctly recognizes more categorical Findings and the partially supported propeller example, but still incorrectly downgrades seven supported examples. The synthetic performance increased by 8.33 percentage points; both versions recognized all three unrelated/unsupported cases but labeled all three explicit contradictions as unsupported. The revised prompt correctly recognizes one of the three partially supported synthetic cases, compared with zero for the original prompt.

### 1.6 Interpretation and limitations

The calibration improves agreement on the reviewed development pairs and modestly improves the constructed diagnostic set. Nevertheless, the remaining errors, low chance-corrected agreement and single-reviewer assisted annotation protocol do not establish a reliable general-purpose semantic support evaluator.

- The reviewed sample is balanced by original judge predictions, not by verified true labels, so its unweighted accuracy is not a population-wide accuracy estimate. No unsupported or contradicted reference examples occurred in the 30 reviewed pairs.
- Three-class development macro-F1 includes the absent unsupported class with a zero contribution. Four-class diagnostic macro-F1 is computed separately.
- The original saved development judgments and the new experiment may differ in request-wrapper details; the diagnostic comparison controls the request protocol.
- The revised prompt was informed by the reviewed sample; improvement measured on it is not independent held-out performance.
- The small synthetic examples are designed controls, not additional real historical gold annotations.
- Evidence support and context sufficiency remain separate tasks; this experiment does not change or revalidate the existing sufficiency judge.
- The original evidence-support judgments remain exploratory. They should not be used to count confirmed system hallucinations or to certify the absence of unsupported claims.

### 1.7 Artifacts and reproduction

Scripts:

- `scripts/prepare_evidence_support_review.py`
- `scripts/evaluate_evidence_support_review.py`
- `scripts/calibrate_evidence_support.py`

Reviewed sample and validation outputs in `outputs/review_improvements/`:

- `evidence_support_review.csv`
- `evidence_support_review_key.jsonl`
- `evidence_support_validation_metrics.json`
- `evidence_support_validation_pairs.csv`
- `evidence_support_validation_disagreements.json`

Calibration outputs in `outputs/review_improvements/evidence_support_calibration/`:

- `calibration_config.json`
- `calibrated_support_rubric.txt`
- `synthetic_diagnostic_cases.json`
- `calibration_traces.jsonl`
- `calibration_metrics.json`
- `calibration_comparison.csv`

From the repository root, using the existing completed annotation file:

```powershell
$env:PYTHONPATH="src"
python scripts/evaluate_evidence_support_review.py
ollama list
python scripts/calibrate_evidence_support.py
```

Ollama must be running with the original judge model available for new calibration calls. Completed calibration calls are saved and reused when the inputs and configuration match. To regenerate the original sample, use the preparation script in a fresh workspace or preserve the completed annotation files first.

## 2. Block 4 — Retrieval failure review and refusal baseline

### 2.1 Zero-hit retrieval subset

The original operational-snapshot benchmark has 50 queries, of which 46 are eligible for retrieval evaluation. V2 has zero annotated hits on 28 of these 46 queries. A zero hit against an incomplete reference set does not automatically mean that every retrieved report is irrelevant.

For each of those 28 queries, we reviewed all five retrieved reports (140 query–report pairs, 136 unique reports). The evidence packets contain the query narrative and metadata, together with the historical report's extracted Analysis, Probable Cause and Findings. The corpus was verified before extraction. No new retrieval or generation was required.

The initial labels and rationales were prepared and rechecked with AI assistance, then verified and approved by Joullanar. Labels distinguish relevant operational analogues, partially relevant reports, irrelevant reports and uncertain cases. A relevant analogue must share a meaningful accident mechanism or operational failure, not merely belong to the same broad aviation category. An analogue does not establish the cause of the current event.

### 2.2 Pair-level and query-level results

| Pair label | Count |
|---|---:|
| Relevant | 68 |
| Partially relevant | 48 |
| Irrelevant | 24 |
| Uncertain | 0 |
| **Total** | **140** |

| Query-level outcome | Queries | Share of zero-hit subset |
|---|---:|---:|
| Potential incomplete reference: at least one relevant retrieved report | 24 | 85.71% |
| Partially relevant matches only | 2 | 7.14% |
| No relevant or partially relevant retrieved report identified | 2 | 7.14% |
| **Total** | **28** | **100.00%** |

The query-level aggregation counts each query once. A relevant retrieved report is a candidate missing reference label, not a confirmed exhaustive annotation.

Examples:

- CEN23LA397 → GAA19CA359: both concern gyroplane climb-performance difficulty followed by a hard landing; the contributing circumstances differ.
- CEN19LA125 → GAA19CA500: both concern crosswind landing, loss of directional control and landing-gear damage.
- CEN19FA124 → ANC17LA017: the historical report documents asymmetric-power and feathering difficulties in a twin-engine aircraft, making it a useful operational analogue, although the pilot actions and initiating circumstances differ.

The two partial-only queries were ERA17FA317 and WPR17FA105. The two queries with no relevant match identified in the top five were DCA23LA290 and WPR19LA171.

The review indicates that incomplete relevance annotations are a plausible explanation for many zero-hit queries. This is not a replacement for the frozen reference set, and no revised recall score is claimed. V2's original macro Recall@5 remains 15.91%. The diagnostic review uses the original operational-snapshot results rather than the additional historical as-of modes.

### 2.3 Refusal comparison

We evaluated the existing V1 and V2 decisions against all 50 annotated queries and added a deterministic baseline that always answers (never refuses). The positive class is an expected refusal. Four queries require refusal and 46 do not.

| Metric | Always answer | V1 | V2 |
|---|---:|---:|---:|
| True positive (correct refusal) | 0 | 1 | 1 |
| True negative (correct non-refusal) | 46 | 46 | 44 |
| False negative (missed refusal) | 4 | 3 | 3 |
| False positive (false refusal) | 0 | 0 | 2 |
| Accuracy | 92.00% | 94.00% | 90.00% |
| Refusal recall | 0.00% | 25.00% | 25.00% |
| Refusal precision | Undefined | 100.00% | 33.33% |

The always-answer baseline has high accuracy solely because most queries do not require refusal. V1 and V2 refuse one of four expected refusal cases, a limited improvement in refusal sensitivity. V2 additionally refuses two queries that should be answered. Both systems miss three expected refusals. The case-level missed-refusal artifact identifies the affected queries; its counts should be read alongside the original human references.

This analysis demonstrates that overall refusal accuracy alone is not sufficient. The rate of missed refusals and false refusals must be reported separately. Some reference refusal/sufficiency decisions rely on final investigation information that is not available in the query narrative, which complicates retrospective interpretation.

### 2.4 Limitations

- The reviewed reports are a diagnostic subset conditioned on zero annotated retrieval hits, not a random sample of all queries or a comprehensive reannotation of the corpus.
- Operational similarity is not necessarily identical causal mechanism or sufficient evidence for current-incident conclusions.
- A query with no meaningful match among the five retrieved reports may have relevant reports elsewhere in the archive.
- Refusal recall is estimated from only four positive cases.
- The frozen golden set, original retrieval metrics, and end-to-end predictions are unchanged.

### 2.5 Artifacts and reproduction

Scripts:

- `scripts/analyze_block4.py`
- `scripts/prepare_retrieval_review.py`
- `scripts/summarize_retrieval_review.py`

The review artifacts are stored under `outputs/review_improvements/`, including the zero-hit query list, verified `manual_retrieval_review.csv`, `retrieval_review_query_summary.csv`, `retrieval_review_summary.json`, refusal baseline files, and missed-refusal/error records. The review packets can be regenerated from the original verified local corpus.

The final aggregation can be reproduced without model calls:

```powershell
python scripts/summarize_retrieval_review.py
```

Use the analysis and packet-preparation scripts in a fresh workspace if regenerating templates; preserve the completed annotations first.

## 3. Conclusion

The supplementary review distinguishes two separate evaluation concerns: incomplete annotated retrieval references and unreliable evidence-support judgments. The refusal baseline shows that high accuracy can conceal poor refusal sensitivity. The evidence-support calibration improves local agreement but still requires stronger independent validation before its labels can be treated as confirmed evidence errors. These findings extend the original evaluation without changing the historical benchmark or retrospectively replacing its reported metrics.
