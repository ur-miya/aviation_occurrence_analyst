# Annotation Notes: Golden Set v1.0

Documentation of schema, policies, and edge cases used to build `data/golden_set_final.jsonl`.

Two annotators: **Anna** (25 records), **Joullanar** (25 records). All annotations cross-checked between annotators.

---

## 1. Schema

### Top-level structure

```json
{
  "id": "GAA18CA047",
  "golden_set_version": "v2.0",
  "annotated_by": "Anna",
  "input": { ... },
  "reference": { ... },
  "notes": "string - top-level, not nested"
}
```

### `input`

| Field | Type | Description |
|---|---|---|
| `narrative` | str | Verbatim `Analysis` section from `rep_text` (excludes PC and Findings sections) |
| `metadata` | object | `aircraft_category`, `phase`, `weather`, `aircraft_make_model`, `event_date`, `has_safety_rec_flag` |
| `has_interpretation_leakage` | bool | Whether Analysis contains case-specific conclusion that preempts PC |
| `preliminary_narrative` | str \| null | De-leaked version - only if `has_interpretation_leakage=true`, else `null` |

### `reference`

| Field | Type | Description |
|---|---|---|
| `occurrence_summary` | str | 1–2 sentences; facts only, no interpretation |
| `similar_cases` | list | 2–5 similar cases (0 only for refusal). Each: `report_id`, `similarity_reason`, `contributing_factors` |
| `query_ground_truth` | object | `probable_cause` (verbatim from `rep_text`) + `contributing_factors` (structured) |
| `safety_recommendations` | list | Always `[]` (see part 4) |
| `refusal` | bool | Whether system should refuse (insufficient data) |
| `refusal_reason` | str \| null | Required if `refusal=true`, else `null` |
| `uncertainty` | `"low"` \| `"medium"` \| `"high"` | Confidence in the answer |
| `uncertainty_rationale` | str | 1–2 sentence justification (required) |
| `insufficient_evidence_status` | `"none"` \| `"partial"` \| `"full"` | Granular version of refusal |
| `insufficient_evidence_reason` | str \| null | Required when status ≠ `none` |

### `contributing_factors[]` element

```json
{
  "factor": "Aircraft pitch control - incorrect use/operation",
  "source": "findings" | "probable_cause",
  "evidence_citation": {
    "passage": "Aircraft Pitch control - Incorrect use/operation",
    "page": 1
  }
}
```

- `factor` - normalized, human-readable (`<entity> - <issue>`)
- `passage` - **verbatim** from `rep_text` (not from CSV `Findings` column)
- `page` - integer from nearest preceding `Page N of M` marker in `rep_text`

---

## 2. Leakage policy

`has_interpretation_leakage: true` for 17/50 records (34%). Analysis contains a **case-specific conclusion** that preempts the probable cause.

### `true` - when Analysis contains:

- Investigator's case-specific causal conclusion: "likely resulted in…", "would have caused…"
- Investigator's failure characterization: "was unable to…", "failed to…"
- Pilot's retrospective self-assessment of decision quality: "too high on approach", "too late to go around", "got too slow"
- Pilot's hindsight recommendation: "should have slowed down"

### `false` - when Analysis contains only:

- Physical facts and observations
- Pilot's **in-moment** action descriptions: "overcompensated", "applied normal pressure"
- Witness observations: "looked high and fast"
- NTSB boilerplate: "would have precluded normal operation" (universal in every report - **never** flagged as leakage)

### Consequence

For all 17 `true` records, `preliminary_narrative` provides a de-leaked version (removes the conclusion sentence, retains physical facts). Eval reports should include:

- `metrics_on_full_analysis` - all 50 records
- `metrics_on_preliminary` - the 17-record subset

This quantifies the impact of leakage on measured performance.

---

## 3. PC-added factor rule

`probable_cause` (PC) may contain mechanisms not reflected in `Findings`. `contributing_factors[].source = "probable_cause"` is used for such cases. PC-factor addition rule:

### When a PC-factor is added

- **A new mechanism** missing from the `Findings' (for example, "wake turbulence", "leaking fuel drain", "loss of situational awareness", "lack of night flying experience")
- **Specification** generic finding, when the PC names a specific component or circumstance that is not covered by the finding term (for example, PC "No. 6 exhaust valve rocker boss fatigue" when finding "Receipt section - Failure")

### When the PC factor is not added

- **Outcomes** (consequences): "engine power - loss", "runway excursion", "nose-over", "loss of control", "aerodynamic stall", "dynamic rollover" - describe the origin, not the contributing mechanism
- **Duplicates**: the PC phrase literally matches the finding term ("improper rudder input" = "Use of equipment/system")
- **PC summaries**: the PC combines several findings into one sentence ("failure to maintain clearance" = "Monitoring + Altitude + Wire")
- **Environmental context**: the PC mentions circumstances (phase, surface type, source of the event) that are not contributing mechanisms in NTSB findings terms

### Annotation variance

The two annotators worked independently and, in borderline cases, applied the rule with varying degrees of strictness (refinements and individual outcomes could be added as PC factors depending on the context). This documented property of the annotation is not a mistake.

**Final metrics:**

- PC-added factors (similar cases): **153 / 746 = 20.5%**
- PC-added factors (query ground truth): **5 / 163 = 3.1%**

### Impact on eval

Annotation variance according to the PC rule may affect F1 (the system that names the outcome as a factor gets a true positive for one part of the set and a false positive for another). To quantitatively assess this effect, the report provides **two aggregations of metrics**:

- F1 across the entire dataset (50 records)
- F1 on a subset of records with the most consistent PC-labeling

Comparing the two numbers shows the eval’s sensitivity to annotation variance and is used as a robustness check. If the difference is insignificant, the metric is stable; if it is large, this is noted in the limitations section.

---

## 4. Safety recommendations - always empty

NTSB safety recommendations are **not in `rep_text`** - they live in a separate database (ntsb.gov/safety/safety-recs). Field `safety_recommendations` is `[]` for all 50 records.

**Eval focus:** `hallucinated_recommendation_rate`:

- If reference = `[]` and system returns a non-empty list **without valid `rep_text` citation** - hallucination
- Measures whether the system can correctly state "no recommendations in source"

---

## 5. Factor normalization

### Structure

Factors are normalized to `<entity> — <issue>` for readability, where `—`is an em-dash (U+2014). This is a documentation convention, not a strictparsing requirement - eval matching normalizes all dash variants to asingle separator before comparison.

### Rules by source

From `Findings`:

- `Aircraft Pitch control - Incorrect use/operation` - `Aircraft pitch control — incorrect use/operation`
- `Personnel issues Aircraft control - Pilot` - `Pilot — aircraft control`
- `Environmental issues Crosswind - Effect on operation` - `Crosswind — effect on operation`
- `(general)` catch-alls - `(general) — <issue>` (kept as-is for QA)

From `ProbableCause`:

- Short phrase, not a full sentence: "after wake turbulence" - `Encounter with wake turbulence`
- `source: "probable_cause"` (not `"findings"`)

### Exceptions (no em-dash required)

- **Action phrases:** "Non-instrument-rated pilot continued night VFR into IFR"
- **Chain phrases:** "Rotor imbalance leading to cracked gearbox attachment studs"
- **Entity names:** "Leaking fuel drain valve"

These don't fit `<entity> — <issue>` structure; em-dash not applicable.

### Eval matching

All dash variants (`—`, `–`, `-`) are normalized to a single separatorbefore string comparison in F1 computation, so `"Pilot — aircraft control"`and `"Pilot - aircraft control"` are treated as the same factor. Thisensures eval measures semantic agreement, not typographic formatting.

## 6. Similar ID selection

### Process (per query)

1. Run BM25 on `strict_pool` (7283 records: manifest minus 50 golden set IDs) with **query excluded** (self-leakage prevention)
2. Two queries:
   - `semantic`: Analysis + PC + Findings
   - `PC-only`: PC text only
3. Intersect top-10 from both queries - strongest candidates
4. Manual filter: **same mechanism** (not just lexical overlap)
5. Select 2–5 cases, all with same mechanism

### Example (GAA18CA047 - nose-over on takeoff)

**Accepted:** GAA19CA546, GAA17CA330, CEN19LA263, GAA16CA268 - all pitch-control - nose-over.

**Rejected:**
- GAA19CA443, CEN23LA277 - directional control (BM25 matched lexically, mechanism different)
- ERA19TA005 - helicopter collective pitch (not aircraft pitch)

### Anti-leakage rules

Never include as similar:
- Same `EventID` / `Mkey`
- Same `SerialNumber` (same airframe) with close event date
- Same `DocketUrl`

---

## 7. Uncertainty calibration

### `low` - 41/50

PC stated definitively, evidence chain complete, no hedging in source.

### `medium` - 4/50

PC uses hedging ("likely"), or minor evidentiary gaps (test not performed, quantity undetermined).

**Examples:** ERA23LA053 (PC "likely inaccurate gauge", no postaccident test), CEN24LA050 (pilot said right tank, Analysis "likely left tank").

### `high` - 5/50

PC explicitly undetermined ("for reasons that could not be determined"), or evidence fundamentally insufficient. All 4 refusal cases are `high`.

### `insufficient_evidence_status` (granular)

- `none` - 41/50 - sufficient evidence
- `partial` - 5/50 - answer exists but with documented gaps (medium-uncertainty cases)
- `full` - 4/50 - refusal (undetermined PC)

---

## 8. Category balance - deliberate diversity

Despite 96% VMC in the source corpus, the golden set deliberately includes:

| Category | Count | Note |
|---|---|---|
| AIR | 40 | Majority (reflective of corpus) |
| HELI | 4 | Helicopter accidents |
| GYRO | 2 | Gyroplanes |
| WSFT | 2 | Weight-shift trikes |
| PPAR | 1 | Powered parachute (rare category) |
| UNMANNED | 1 | UAS |

**Additional axes:**

- **IMC / Convective turbulence:** DCA23LA462 (cruise CIT, IMC weather condition)
- **Refusal cases:** 4 records (8%) - tests abstention behavior
- **Fatal accidents:** WPR19LA006, CEN19FA155, WPR19LA171 - tests impact of injury severity

This addresses evaluator concern about rare-case coverage.

---

## 9. Relationship to MANIFEST

- **`data/manifest.csv`** - 7,333 records (full searchable corpus, all reports matching filters)
- **`data/golden_set_final.jsonl`** - 50 records (held-out queries, subset of manifest)
- **During annotation:** query's own record masked out - effective search pool = 7,283
- **During eval:** query `id` masked out of index before each search - effective pool per query = 7,332

See `MANIFEST.md` for full corpus versioning contract and SHA256.

---

## 10. Known limitations (for EVAL_REPORT)

1. **Leakage in 34% of records** - quantified by dual metrics (`full_analysis` vs `preliminary`)
2. **Annotation variance in PC-policy** - quantified by dual subsets (`strict` vs `mixed`)
3. **VMC-heavy corpus** - deliberate rare-case inclusion (IMC, CIT, refusal) partially addresses this
4. **English-only** - all narratives and annotations in English
5. **NTSB-only** - no cross-agency generalization (ASRS, EASA not included)
6. **Refusal definition** - 4 cases (8%) reflect NTSB's "undetermined" PC, not system's natural failure modes
```
---