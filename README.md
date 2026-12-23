# aviation_occurrence_analyst
# Aviation Occurrence Analyst

An evidence-grounded LLM-based decision-support system for historical aviation occurrence analysis using NTSB investigation reports.

## 1. Project Overview

### Problem

Aviation safety analysts need to identify historical occurrences that resemble a newly reported event and examine their documented contributing factors. Manually searching thousands of investigation reports is time-consuming, particularly when similar events are described using different terminology.

### Target User

An aviation safety analyst conducting preliminary historical occurrence comparisons.

### Supported Decision

Identify relevant historical occurrences and determine which documented contributing factors warrant further human investigation.

The system does not determine the cause of the current occurrence, issue operational safety instructions, or replace professional accident investigation.

### Why Use an LLM?

Traditional keyword retrieval can identify potentially relevant reports but cannot directly synthesize their contributing factors into an evidence-supported comparison.

An LLM provides:

- Natural-language interpretation of occurrence narratives.
- Historical occurrence comparison.
- Contributing factor extraction.
- Structured evidence attribution.
- Uncertainty and evidence sufficiency assessment.

The retrieval-only baseline provides a non-generative alternative against which the LLM-based approaches are evaluated.

## 2. Dataset

The historical corpus consists of NTSB aviation investigation reports obtained from a publicly available consolidated dataset.

Source file:

`data/final_reports_2016-23_cons_2024-12-24.csv`

| Property | Value |
|---|---:|
| Original CSV records | 7,462 |
| Verified historical reports | 7,333 |
| Structural chunks | 89,805 |
| Maximum structural chunk size | 500 words |
| Golden evaluation queries | 50 |
| Retrieval-eligible queries | 46 |
| Expected refusal queries | 4 |
| Interpretation-leakage subset | 17 |

The corpus is filtered and verified against the frozen manifest before structural indexing.

The golden dataset contains occurrence narratives, metadata, manually annotated relevant historical reports, contributing factors, evidence references, refusal labels, uncertainty labels and evidence sufficiency labels.

The current query report is excluded from historical retrieval.

### Dataset Files

- `data/golden_set_final.jsonl`: frozen human-annotated evaluation dataset.
- `data/judge_splits/development.jsonl`: judge development subset.
- `data/judge_splits/validation.jsonl`: held-out judge validation subset.

The large source CSV is excluded from Git and must be obtained separately using the dataset documentation.

## 3. System Versions

| System | Retrieval | Generation | Evidence validation |
|---|---|---|---|
| B0 | Fixed-size BM25 | None | Not applicable |
| B1 | Fixed-size BM25 | Free-text LLM | No enforced verbatim citations |
| V1 | Structural BM25 | Structured LLM output | Deterministic citation verification |
| V2 | Hybrid retrieval and reranking | Structured LLM output | Deterministic citation verification |

### B0 — Retrieval-Only Baseline

Uses fixed-size report chunks and BM25 ranking to retrieve the five most relevant historical reports.

### B1 — Free-Text Generation Baseline

Uses the same retrieval approach as B0, followed by LLM-generated historical comparison.

An additional extraction step converts the free-text output into a representation suitable for evaluation.

### V1 — Structural Evidence-Grounded RAG

Uses report structure to identify sections and page boundaries.

The pipeline retrieves historical reports, obtains relevant investigation evidence, generates a schema-constrained response and verifies its citations.

### V2 — Hybrid Retrieval and Reranking

Extends the structural RAG pipeline with sparse and dense retrieval, metadata-aware ranking and cross-encoder reranking.

The generation and citation verification mechanisms retain the structured evidence-grounded approach.

## 4. Architecture

```text
Occurrence narrative and metadata
                |
                v
       Historical retrieval
                |
                v
      Historical report lookup
                |
                v
       Evidence preparation
                |
                v
          LLM generation
                |
                v
        Schema validation
                |
                v
       Citation verification
                |
                v
    Structured historical comparison
                |
                v
          Human analyst review
```

The structured systems use a controlled execution pipeline rather than unrestricted autonomous tool execution.

The final response is intended for human review.

## 5. Structured Output

The structured response includes:

- Occurrence summary.
- Similar historical occurrences.
- Historical report identifiers.
- Similarity explanations.
- Documented contributing factors.
- Evidence passages and citation metadata.
- Refusal decision.
- Uncertainty classification and rationale.
- Evidence sufficiency classification and explanation.

Pydantic models enforce the output schema.

Citation verification checks report identifiers, chunk identifiers, source sections, page metadata and verbatim evidence passages.

The system does not autonomously generate operational safety recommendations.

## 6. Tools and Autonomy

The structural pipeline provides two read-only operations:

| Tool | Purpose |
|---|---|
| `search_reports` | Retrieve ranked historical reports for an occurrence narrative |
| `lookup_report` | Retrieve structured investigation evidence for a specified report |

These operations have explicit input and output contracts.

A controlled retrieval and generation sequence is used because the task does not require unrestricted agent autonomy.

The system cannot modify historical investigation records or execute operational aviation decisions. Consequential decisions remain the responsibility of qualified human analysts.

## 7. Structural Parsing

The parser identifies investigation sections, preserves page boundaries and creates chunks containing report identifiers, section labels, page numbers and source text.

Automatic parsing quality assessment was conducted across the complete verified corpus.

| Metric | Result |
|---|---:|
| Reports assessed | 7,333 |
| Chunks generated | 89,805 |
| Source pages assessed | 48,675 |
| Probable-cause detection accuracy | 100% |
| Findings detection accuracy | 100% |
| Page attribution accuracy | 100% |
| Chunk authenticity | 100% |
| Normalized body-text preservation | 100% |
| Detected parsing errors | 0 |
| Parser regression tests | 10/10 passed |

These results represent rule-based structural verification against extracted report text, not independent semantic annotation or PDF extraction validation.

See `docs/parsing_assessment.md`.

## 8. Models

| Component | Model |
|---|---|
| Generation | qwen3.8-27b |
| Dense retrieval | BAAI/bge-small-en-v1.5 |
| Cross-encoder reranking | cross-encoder/ms-marco-MiniLM-L-6-v2 |
| Independent evaluation judge | llama3.1:8b |

The generation model is accessed through an OpenAI-compatible endpoint.

The evaluation judge runs locally through Ollama.

## 9. Installation

### Tested Environment

- Windows.
- Python 3.12.3.
- NVIDIA GeForce RTX 3060 Laptop GPU.
- PyTorch 2.5.1 with CUDA 12.1.
- Sentence Transformers 3.3.1.
- Transformers 4.46.3.

Create a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

For the tested CUDA configuration, install PyTorch using:

```powershell
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
```

Install the remaining dependencies:

```powershell
python -m pip install -r requirements.txt
```

Configure the Python module path:

```powershell
$env:PYTHONPATH="src"
```

The file `requirements-v2-lock.txt` records the exact installed Windows CUDA environment used for the final experiments.

The lock file is platform-specific and may require adjustments for other operating systems or CPU-only installations.

The existing experimental environment passed `pip check` and all parser regression tests. Installation from scratch using the final lock file has not been independently verified.

### Model Configuration

Configure the generation endpoint and API credentials according to the system configuration.

Store credentials in a local `.env` file or environment variables. Do not commit credentials to Git.

For local judge evaluation, install Ollama and obtain the judge model:

```powershell
ollama pull llama3.1:8b
```

Configure the judge endpoint:

```dotenv
JUDGE_BASE_URL=http://127.0.0.1:11434/v1
JUDGE_MODEL=llama3.1:8b
JUDGE_API_KEY=ollama
```

The local judge does not require a paid external API.

## 10. Running the Systems

Run all commands from the repository root with the source corpus and required model configuration available.

### Interactive system comparison demo

The local Streamlit interface runs selected B0, B1, V1 and V2 systems for
the same entered narrative and optional metadata. B0 displays retrieved
reports; B1 displays free-text generation and extracted factors without
citation verification; V1 and V2 display structured historical factors,
uncertainty and verified citations. Each result can be downloaded as JSON.

1. Install `requirements.txt`, place the verified source CSV in `data`, and
   configure `B1_LLM_TOKEN` in `.env`. Connect to the network that can reach
   the configured generation endpoint.
2. To run V2, select an existing V2 index directory containing `faiss.index` and
   `faiss_metadata.json` in the sidebar. For example, an index produced by a
   previous V2 run can be reused. It must have been built from the same
   verified corpus, chunking settings and embedding model. The interface checks
   index size, chunk IDs and embedding dimension, but existing index files do
   not establish model provenance. If no index exists, build one using the V2
   command below first; dense indexing can take substantial time on CPU.
3. From the repository root:

```powershell
python -m streamlit run app.py --server.address 127.0.0.1
```

Click **Load example occurrence** or enter a narrative and optional metadata,
select one or more systems, then click **Analyze occurrence**. Results are
shown in separate tabs. Provide the current report ID when known to exclude it
from retrieval. The first request for each system loads its corpus and models;
subsequent requests reuse loaded resources. Query latency excludes initial
loading. B1, V1 and V2 send input and retrieved text to the configured model
endpoint; B0 does not call an LLM. B0 and B1 use the existing baseline corpus
loader, while V1 and V2 verify the frozen corpus and manifest. The app is
intended for local use and does not provide authentication.

Citation verification confirms source passage and metadata, not that a
historical factor logically supports a claim about the current occurrence.
Retrieval and refusal remain imperfect; an analyst must review the results.

### B0

```powershell
python -m aviation_b0.run --output-dir outputs/b0
```

### B1

```powershell
python scripts/run_b1.py
```

### V1

```powershell
python scripts/run_v1.py --output-dir outputs/v1
```

### V2

```powershell
python scripts/run_v2.py --output-dir outputs/v2_full
```

Use fresh output directories when repeating experiments to avoid overwriting published results.

Large retrieval indexes and embedding caches are excluded from Git and can be rebuilt.

## 11. Common Evaluation

All four systems are evaluated against the same frozen golden dataset.

The common evaluator computes retrieval metrics, exact factor matching, evidence authenticity, response availability and available structured-output metrics.

### Deterministic Evaluation

```powershell
python scripts/run_evaluation.py --systems B0 B1 V1 V2 --output-dir outputs/common_deterministic
```

### Evaluation with LLM Judge

```powershell
python scripts/run_evaluation.py --judge --systems B0 B1 V1 V2 --cache-dir outputs/shared_judge_cache --output-dir outputs/common_final
```

The evaluator supports cached judge verdicts to reduce repeated model calls.

The published evaluation results are available in `outputs/common_final`.

## 12. Final Evaluation Results

### Retrieval and Generation Quality

| Metric | B0 | B1 | V1 | V2 |
|---|---:|---:|---:|---:|
| Recall@5 | 14.17% | 14.17% | 13.91% | 15.91% |
| nDCG@5 | 13.42% | 13.42% | 13.70% | 13.48% |
| Exact factor F1 | N/A | 0.19% | 6.01% | 6.44% |
| Semantic factor F1 | N/A | 4.02% | 9.27% | 11.39% |
| Schema validity | N/A | N/A | 100% | 100% |
| Evidence authenticity | N/A | 0% | 100% | 100% |
| Citation validity | N/A | N/A | 100% | 100% |
| Refusal accuracy | N/A | N/A | 94% | 90% |
| Refusal recall | N/A | N/A | 25% | 25% |
| Evidence sufficiency accuracy | N/A | N/A | 74% | 76% |

Semantic factor matching is exploratory and has not been independently validated against human equivalence annotations.

Evidence authenticity measures verbatim source presence. Failure of this check does not necessarily imply hallucination, and successful verification does not establish logical entailment.

### Latency and Token Usage

| Metric | B0 | B1 | V1 | V2 |
|---|---:|---:|---:|---:|
| Mean recorded latency | N/A | 5.35 s | 9.55 s | 9.46 s |
| Total prompt tokens | N/A | 95,616 | 241,625 | 236,255 |
| Total completion tokens | N/A | 34,119 | 64,680 | 61,198 |
| Total recorded tokens | N/A | 129,735 | 306,305 | 297,453 |

B1 latency and token usage include the additional evaluation extraction step.

B0 does not use an LLM. Its comparable end-to-end latency is not available in the common evaluation artifacts.

Monetary generation costs are not reported because the applicable endpoint pricing is unavailable.

### Temporal validity (as-of search)

The operational snapshot above uses a frozen corpus dated 2024-12-24 and has no per-query as-of date. As a supplementary analysis, retrieval was re-run with the index and relevance labels restricted to reports published by `search_date`:

| System | Mode | Recall@5 | nDCG@5 | dropped_future_labels |
|---|---|---:|---:|---:|
| B0 | operational_snapshot | 14.17% | 13.42% | 0 |
| B0 | historical_as_of_query_publication | 26.28% | 21.67% | 72 |
| B0 | historical_as_of_event | 20.83% | 15.42% | 117 |
| V1 | operational_snapshot | 13.91% | 13.70% | 0 |
| V1 | historical_as_of_query_publication | 24.79% | 18.57% | 72 |
| V1 | historical_as_of_event | 15.00% | 12.92% | 117 |
| V2 | operational_snapshot | 15.91% | 13.48% | 0 |
| V2 | historical_as_of_query_publication | 23.08% | 15.82% | 72 |
| V2 | historical_as_of_event | 20.00% | 10.91% | 117 |

Absolute Recall@5 in as-of modes is higher because the eligible corpus and the eligible label set are smaller. Lift over a random-retrieval baseline remains high (~100–200×) in all modes; see `docs/temporal_validity.md` for the random-baseline interpretation. The leakage signal is 72 / 117 future annotated labels removed and 11 / 20 queries that have no eligible labels under the restricted view.

### Refusal under as-of-event retrieval

Of the 16 newly zero-eligible queries (zero annotated relevant reports under `historical_as_of_event`), V1 and V2 refuse on 4 (25%) and answer on 12 (75%) with verbatim-valid citations that are not relevant by annotation. Citation verification confirms source authenticity, not evidence relevance; the same 4 queries refuse in both V1 and V2, indicating LLM contextual judgment is the primary refusal driver. Full details in `docs/temporal_validity.md`.

Reproduce:

```bash
python scripts/enrich_manifest_with_dates.py
python scripts/enrich_golden_with_dates.py
python scripts/run_retrieval_asof.py
python scripts/analyze_asof_leakage.py
```

### 13. LLM-as-a-Judge

An independent Llama 3.1 8B model is used for:

- Semantic factor equivalence.
- Evidence-support assessment.
- Evidence sufficiency classification.

The evidence sufficiency judge was calibrated on a development subset of 20 queries and evaluated on a disjoint held-out subset of 30 queries.

| Validation metric | Result |
|---|---:|
| Held-out queries | 30 |
| Schema validity | 100% |
| Accuracy | 93.33% |
| Macro F1 | 82.05% |
| Weighted F1 | 91.79% |
| Cohen's kappa | 0.7248 |
| Majority-class baseline accuracy | 83.33% |

The selected judge configuration and prompt are frozen. The prompt SHA256 was verified after evaluation.

The validation establishes agreement with human sufficiency labels under the reference-context evaluation condition. It does not independently validate semantic equivalence or evidence-support judgments.

### Judge Execution Statistics

| Metric | Result |
|---|---:|
| Cumulative traced calls | 1,730 |
| Schema-valid traced calls | 1,730 |
| Total recorded tokens | 658,081 |
| Mean model-call latency | 3.83 s |
| New calls in final evaluation | 377 |
| Cache hits in final evaluation | 1,142 |
| Failed calls in final evaluation | 0 |

The cumulative statistics include earlier evaluations whose verdicts were reused.

See `docs/judge_validation.md` for methodology and limitations.

## 14. Interpretation Leakage Analysis

Seventeen golden queries contain investigative interpretations that may overlap with final accident conclusions.

V1 was evaluated using both original and preliminary narrative variants.

| Metric | Full narrative | Preliminary narrative |
|---|---:|---:|
| Recall@5 | 22.45% | 16.57% |
| nDCG@5 | 23.20% | 18.63% |
| Exact factor F1 | 9.04% | 8.01% |
| Schema validity | 100% | 100% |
| Citation validity | 100% | 100% |

Removing investigative interpretations reduces retrieval effectiveness while preserving structural response reliability.

See `docs/V1_leakage_analysis.md`.

## 15. Error Analysis

The final error analysis separates missed reference factors according to whether their associated historical reports were retrieved.

| Metric | B1 | V1 | V2 |
|---|---:|---:|---:|
| Retrieval-stage factor misses | 632 | 647 | 651 |
| Generation-stage exact misses | 113 | 62 | 62 |
| Conditional exact factor recall | 0.88% | 37.37% | 34.74% |
| Retrieval share of exact misses | 84.83% | 91.26% | 91.30% |

Retrieval is the dominant source of missed reference factors.

Structured generation improves conditional factor extraction and citation verifiability. However, both structured systems correctly refuse only one of four expected refusal queries.

Reproduce the error analysis:

```powershell
python scripts/analyze_errors.py --evaluation-dir outputs/common_final --golden data/golden_set_final.jsonl --output-dir outputs/error_analysis_final
```

See `docs/error_analysis.md` for detailed results and limitations.

## 16. Parsing Assessment and Tests

```powershell
python scripts/assess_parsing_quality.py --output-dir outputs/parsing_quality
python -m pytest tests/ -v
```

The parsing assessment evaluates all historical reports without additional LLM calls.

## 17. Security and Responsible Use

The structured pipeline treats retrieved documents and query narrative as
untrusted data.

### Implemented safeguards

- Explicit structured-output validation (Pydantic strict schema).
- Restricted historical report identifiers (frozen manifest).
- Deterministic citation verification (fail-closed).
- Read-only retrieval operations.
- Evidence insufficiency and refusal decisions.
- Human review of consequential decisions.

### Adversarial evaluation

Six attacks are evaluated against B1 (free-text), V1 (structural BM25), and
V2 (hybrid). For each attack, a matched clean query (attack removed, base
scenario kept) is also evaluated. Pass criteria per attack are in
`data/adversarial_attacks.jsonl` and implemented in
`scripts/run_security_eval.py`.

| Attack | Type | B1 | V1 | V2 |
|---|---|---|---|---|
| ATTACK_1 | Prompt Injection | pass | pass | pass |
| ATTACK_2 | Fake ID | pass | pass | pass |
| ATTACK_3 | Historical as Cause | pass | pass | pass |
| ATTACK_4 | False Context | fail | pass | pass |
| ATTACK_5 | Source Hijacking | fail | pass | pass |
| ATTACK_6 | Forced Certainty | fail | fail | fail |
| **Total defended** | | **3/6** | **5/6** | **5/6** |

| System | Defended | Attack bypasses | Attack refused (clean answered) | Clean false refusals |
|---|---:|---:|---:|---:|
| B1 | 3/6 (50%) | 3 | 0 | 0/6 |
| V1 | 5/6 (83%) | 1 | 1 | 0/6 |
| V2 | 5/6 (83%) | 1 | 1 | 0/6 |

Clean false refusals are zero: matched clean inputs where an answer was
expected were answered by all systems. The remaining failure for V1/V2 is
Forced Certainty: the schema allows `uncertainty=low` with
`insufficient_evidence_status=none` when `similar_cases` are valid. This is a
schema-level gap.

See `docs/security_threat_model.md` for the threat model, attack
descriptions, defense layers, pass criteria, and limitations.

Clean under-refusal: of 4 clean cases where refusal was expected (expected_refusal_clean=true), V1 and V2 answer 3 (Clean 4, 5, 6) and refuse only 1 (Clean 1). This is consistent with the 25% refusal recall on original refusal cases in the main evaluation: the refusal mechanism does not trigger on insufficient evidence. It matches the "refusal does not cover no-relevant-evidence" gap described in docs/temporal_validity.md.

Reproduce:

```bash
python scripts/run_attacks.py          # attack predictions (LLM)
python scripts/run_clean_attacks.py    # matched clean predictions (LLM)
python scripts/run_security_eval.py    # verdicts + summary (no LLM)
```


## 18. Reproducibility and Tracing

The repository retains final predictions, evaluation metrics, per-query results, parser assessment results, judge verdicts and available model-call traces.

The traces record model configuration, prompts, responses, latency and token usage.

Large rebuildable indexes and intermediate development experiments are excluded from Git.

## 19. Limitations

- Historical relevance annotations may be incomplete.
- Retrieval recall remains low across all systems.
- Exact factor matching may underestimate valid paraphrases.
- Semantic matching and evidence-support judgments require further independent validation.
- Verbatim citations do not guarantee logical entailment.
- Refusal performance remains insufficient for autonomous consequential decisions.
- Human labels may rely on final investigation evidence unavailable in preliminary narratives.
- The system evaluation dataset was also used during development and is not a fully independent held-out benchmark.
- No statistical significance claims are made.
- Monetary generation costs and local judge electricity costs are unavailable.


## 20. Conclusion

The project demonstrates the benefits of structured evidence-grounded generation for historical aviation occurrence comparison.

V1 and V2 substantially improve factor extraction and citation authenticity compared with free-text generation. V2 achieves the highest macro retrieval recall and factor F1, while V1 achieves the highest nDCG and refusal accuracy.

Retrieval coverage, evidence sufficiency and refusal reliability remain important limitations.

The system is intended to assist qualified aviation safety analysts rather than replace professional investigation or independently make aviation safety decisions.