# Structural Parsing Quality Assessment

## Objective

The objective is to verify that the structural parser correctly processes aviation investigation reports while preserving substantive report text and assigning document, section and page metadata to extracted chunks.

## Methodology

The final parser was evaluated automatically across the entire verified corpus of 7,333 NTSB investigation reports.

The assessment is implemented in `scripts/assess_parsing_quality.py` and evaluates the following properties:

- Report and section coverage.
- Probable-cause and findings detection against rule-based source markers.
- Page metadata availability and source-page attribution.
- Verbatim chunk authenticity after whitespace normalization.
- Ordered body-text preservation at the page level.
- Compliance with the maximum chunk size of 500 words.
- Report identifier correctness and within-report chunk identifier uniqueness.
- Empty chunks and potentially retained structural headings.

The assessment requires no LLM calls or manually generated annotations.

## Results

| Metric | Result |
|---|---:|
| Reports assessed | 7,333 |
| Structural chunks | 89,805 |
| Source pages assessed | 48,675 |
| Report coverage | 100% |
| Probable-cause detection accuracy | 100% |
| Findings detection accuracy | 100% |
| Page metadata coverage | 100% |
| Page attribution accuracy | 100% |
| Chunk authenticity | 100% |
| Body-text preservation | 100% |
| Chunk-size compliance | 100% |
| Report ID accuracy | 100% |
| Within-report chunk ID uniqueness | 100% |
| Empty chunks | 0 |
| Reports with detected errors | 0 |

The normalized source body and parsed body both contain 10,727,914 words. All 48,675 evaluated pages preserve their ordered normalized body text.

Additionally, all ten parser regression tests pass, covering structural boundaries, page metadata, probable-cause wording variants, multiline introductions and chunk-size constraints.

## Reproduction

From the repository root, configure the Python environment and run:

```powershell
$env:PYTHONPATH="src"
python scripts/assess_parsing_quality.py --output-dir outputs/parsing_quality
python -m pytest tests/ -v
```

The assessment requires a new output directory to prevent accidental overwriting of existing results.

## Evaluation Artifacts

- `outputs/parsing_quality/metrics.json`: aggregate quality metrics and reproducibility hashes.
- `outputs/parsing_quality/per_report.csv`: individual assessment results for every report.
- `outputs/parsing_quality/errors.json`: detailed detected errors.

## Limitations

The assessment uses extracted report text rather than original PDF page images. Consequently, it evaluates structural parsing quality but does not independently assess upstream PDF extraction or OCR quality.

Section detection is evaluated against rule-based source markers rather than independently annotated semantic boundaries. The reference rules share structural assumptions with the production parser.

Body-text preservation excludes recognized structural headings and standard probable-cause introductory phrases. Page attribution uses normalized substring matching, which may be ambiguous when identical passages appear on multiple pages.

Therefore, the reported 100% scores indicate successful completion of the implemented structural checks, not proof of perfect semantic parsing.

## Conclusion

The final structural parser successfully processes the complete verified corpus without detected errors under the implemented assessment criteria. The results support its use as the shared document-processing component of the V1 and V2 retrieval-augmented generation systems.