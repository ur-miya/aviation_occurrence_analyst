# Independent LLM Judge Validation

## 1. Objective

The objective is to evaluate the reliability of an independent LLM judge for aviation evidence-sufficiency classification against manually annotated reference labels.

## 2. Model and configuration

- Model: Llama 3.1 8B
- Deployment: Local Ollama
- Temperature: 0
- Maximum output tokens: 512
- Output format: Pydantic-validated JSON
- Selected prompt: Calibration V1
- Evidence configuration: Reference context

The judge belongs to a different model family from the Qwen-based generation systems, reducing potential same-model evaluation bias.

## 3. Dataset

The 50 manually annotated occurrences were divided into disjoint development and validation subsets.

| Class | Development | Validation | Total |
|---|---:|---:|---:|
| None | 16 | 25 | 41 |
| Partial | 2 | 3 | 5 |
| Full | 2 | 2 | 4 |
| Total | 20 | 30 | 50 |

Prompt calibration and configuration selection were performed on the development subset. The held-out subset was used for final evaluation.

## 4. Development experiments

| Configuration | Accuracy | Macro F1 | Cohen's kappa |
|---|---:|---:|---:|
| Majority baseline | 0.8000 | 0.2963 | 0.0000 |
| Calibration V1, narrative only | 0.8000 | 0.2963 | 0.0000 |
| Calibration V1, reference context | 0.9000 | 0.6471 | 0.6296 |
| Calibration V1, expanded reference context | 0.8500 | 0.5270 | 0.3617 |
| Calibration V2, reference context | 0.8000 | 0.3137 | 0.2593 |
| Calibration V2, expanded reference context | 0.8000 | 0.4236 | 0.4118 |

Calibration V1 with standard reference context was selected because it achieved the highest development macro F1.

The expanded context included the original report's Analysis section, probable cause and findings. Increasing evidence availability and rubric complexity did not consistently improve classification performance.

## 5. Held-out validation

| Metric | Result |
|---|---:|
| Accuracy | 0.9333 |
| Macro F1 | 0.8205 |
| Weighted F1 | 0.9179 |
| Cohen's kappa | 0.7248 |
| Schema validity | 1.0000 |
| Valid predictions | 30/30 |
| Failed predictions | 0/30 |

The majority-class baseline achieved 0.8333 accuracy and 0.3030 macro F1.

### Per-class performance

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| None | 0.9259 | 1.0000 | 0.9615 | 25 |
| Partial | 1.0000 | 0.3333 | 0.5000 | 3 |
| Full | 1.0000 | 1.0000 | 1.0000 | 2 |

## 6. Error analysis

Two held-out examples were incorrectly classified.

- ERA23LA053: The judge recognized the established fuel exhaustion mechanism and the lack of postaccident testing but underestimated the importance of the investigation limitation.
- WPR22FA229: The judge recognized the established aerodynamic stall mechanism but did not account for the uncertainty associated with the landing gear system. Whether this resulted from incomplete supplied evidence or incorrect interpretation requires further trace inspection.

Both errors involved classifying partially insufficient evidence as sufficient.

## 7. Computational efficiency

| Metric | Result |
|---|---:|
| LLM calls | 30 |
| Input tokens | 39,788 |
| Output tokens | 2,236 |
| Total tokens | 42,024 |
| Mean wall-clock latency | 6,814.86 ms |
| Aggregate call latency | 204.45 seconds |
| External API charges | None |
| Hardware and electricity cost | Not measured |

## 8. Limitations

The held-out dataset contains only three partially insufficient and two fully insufficient cases. Consequently, minority-class estimates have substantial uncertainty.

The judge receives retrospective investigation evidence that is not available to the original generation systems. Its validation measures retrospective evidence-sufficiency classification rather than real-time causal assessment.

The judge demonstrates substantial agreement with human annotations, but its tendency to underestimate partial insufficiency remains a limitation.

Validation of evidence sufficiency does not independently validate semantic factor matching or evidence-support judgments.

The effective runtime context-window size was not verified. Exact prompt reconstruction and configuration hashes should be retained as reproducibility evidence.

## 9. Conclusion

The selected independent LLM judge achieved 93.33% held-out accuracy, 0.8205 macro F1 and 0.7248 Cohen's kappa, outperforming the majority-class baseline.

The judge provides a useful supplementary evaluation mechanism, but its judgments should not replace human annotations or deterministic evidence verification.