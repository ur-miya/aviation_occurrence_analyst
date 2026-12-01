"""Prompt templates for B1."""

B1_ANALYSIS_PROMPT = """You are an aviation safety analyst assistant. Given a new occurrence narrative and several similar historical NTSB investigations, provide a structured analysis.

# QUERY OCCURRENCE
{query_narrative}

# METADATA
Aircraft category: {aircraft_category}
Phase of flight: {phase}
Weather: {weather}
Make / Model: {aircraft_make_model}

# SIMILAR HISTORICAL REPORTS
{retrieved_context}

# OUTPUT FORMAT
Produce the following sections:

## 1. Summary
A 1–2 sentence factual summary of the query occurrence. Do not interpret causes.

## 2. Likely Contributing Factors
A numbered list. Each item MUST have exactly this format on one line:

    FACTOR_NAME | SOURCE=<report_id> | QUOTE: <one-sentence evidence from your analysis>

Rules:
- SOURCE must be an exact report_id from the SIMILAR HISTORICAL REPORTS section above (e.g., "CEN17LA274").
- If a factor relates specifically to the query narrative itself and is NOT derived from any historical report, use SOURCE=QUERY.
- Do NOT invent report_ids. Only use IDs that appear in this prompt.

## 3. Safety Recommendations
If the historical reports cite applicable safety recommendations, list them as:
    REC | SOURCE=<report_id> | <recommendation text>
If none apply, write exactly: "No applicable recommendations from historical reports."

## 4. Insufficient Evidence Statement (CONDITIONAL)
If the historical reports do not clearly support a specific contributing factor for the query occurrence — or if the query's probable cause is undetermined — you MUST write exactly:

    INSUFFICIENT_EVIDENCE: <reason, one sentence>

Do not invent factors that are not supported by the historical cases. Prefer abstention over speculation.

# CONSTRAINTS
- Do not claim to establish the cause of the new occurrence.
- Treat historical findings as comparable references, not definitive causes.
- If probable cause of a historical report is "for reasons that could not be determined", say so and do not extract speculative factors from it.

# ANALYSIS
"""

B1_EXTRACTION_PROMPT = """The ANALYSIS below is a structured safety report. Section "2. Likely Contributing Factors" contains numbered lines in exactly this pipe-delimited format:

    N. FACTOR_NAME | SOURCE=<report_id> | QUOTE: <one sentence>

Your task: convert each numbered line into a JSON object.

Output format — a JSON array of objects, each with keys:
- "factor": the FACTOR_NAME (without the number and without trailing spaces)
- "attributed_to": the value after SOURCE= (e.g. "CEN18FA037" or "QUERY")
- "evidence_quote": the value after QUOTE:

EXAMPLE INPUT:
## 2. Likely Contributing Factors
1. Loss of directional control | SOURCE=CEN18LA070 | QUOTE: The airplane veered right during acceleration.
2. Pilot distraction | SOURCE=QUERY | QUOTE: A skiff in the departure path drew the pilot's attention.

EXAMPLE OUTPUT:
[{"factor": "Loss of directional control", "attributed_to": "CEN18LA070", "evidence_quote": "The airplane veered right during acceleration."}, {"factor": "Pilot distraction", "attributed_to": "QUERY", "evidence_quote": "A skiff in the departure path drew the pilot's attention."}]

RULES:
- Return ONLY the JSON array. No prose, no markdown fences, no "Here is the JSON".
- If section "2. Likely Contributing Factors" is missing or empty, return [].
- Do NOT filter or judge the factors — extract every numbered line.
- Do NOT skip lines even if you think the factor is weak.

# ANALYSIS
{free_text_analysis}

# JSON
"""