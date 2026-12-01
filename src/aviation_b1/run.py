"""End-to-end B1 pipeline: BM25 retrieval + LLM free-text generation."""

from __future__ import annotations

import json
import re
from pathlib import Path

from aviation_b0.corpus import load_corpus
from aviation_b0.evaluate import load_golden_records
from aviation_b0.models import Prediction
from aviation_b0.retriever import ReportRetriever
from aviation_b0.run import _build_or_load_index, _compose_query_text

from aviation_b1.config import B1Config
from aviation_b1.context import extract_findings, extract_probable_cause, format_context
from aviation_b1.llm import LLMClient
from aviation_b1.prompts import B1_ANALYSIS_PROMPT, B1_EXTRACTION_PROMPT


def _parse_extraction(text: str) -> list[dict]:
    """Best-effort JSON parse from LLM output (strips fences if present)."""
    raw = text.strip()
    raw = re.sub(r"^```(?:json)?\s*", "", raw)
    raw = re.sub(r"\s*```$", "", raw)
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as e:
        print(f"[extraction] JSON parse failed: {e}. Raw first 200 chars: {raw[:200]!r}")
        return []
    if not isinstance(data, list):
        print(f"[extraction] Expected list, got {type(data).__name__}. Raw: {raw[:200]!r}")
        return []
    cleaned = []
    for item in data:
        if not isinstance(item, dict):
            print(f"[extraction] Skipping non-dict item: {item!r}")
            continue
        if "factor" not in item:
            print(f"[extraction] Skipping item without 'factor': {item!r}")
            continue
        cleaned.append({
            "factor": str(item.get("factor", "")).strip(),
            "attributed_to": str(item.get("attributed_to", "QUERY")).strip(),
            "evidence_quote": str(item.get("evidence_quote", "")).strip(),
        })
    return cleaned


def run_b1_pipeline(config: B1Config, limit: int | None = None) -> dict:
    config.ensure_output_dirs()
    records = load_golden_records(config.golden_path)
    if limit is not None:
        records = records[:limit]

    # Retrieval identical to B0
    index, chunk_report_ids, _, _ = _build_or_load_index(config)
    retriever = ReportRetriever(index=index, chunk_report_ids=chunk_report_ids)

    # Corpus lookup for context building
    corpus_df = load_corpus(config.corpus_path)
    corpus_lookup = {str(row["NtsbNo"]): row for _, row in corpus_df.iterrows()}

    # LLM client
    llm = LLMClient(
        base_url=config.llm_base_url,
        model=config.llm_model,
        api_key=config.llm_api_key(),
        timeout=config.llm_timeout_s,
    )

    predictions: list[Prediction] = []
    for i, record in enumerate(records, start=1):
        # 1. Retrieval (identical to B0)
        query_text = _compose_query_text(record, ("narrative",))
        retrieval = retriever.retrieve(query_text, record.id, config.top_k)

        # 2. Build context
        context_entries = []
        for sid in retrieval.retrieved:
            row = corpus_lookup.get(sid)
            if row is None:
                continue
            rep_text = str(row["rep_text"])
            context_entries.append({
                "report_id": sid,
                "probable_cause": extract_probable_cause(rep_text),
                "findings": extract_findings(rep_text),
            })

        # 3. LLM analysis
        prompt = B1_ANALYSIS_PROMPT.format(
            query_narrative=record.input.narrative,
            aircraft_category=record.input.metadata.aircraft_category or "unknown",
            phase=record.input.metadata.phase or "unknown",
            weather=record.input.metadata.weather or "unknown",
            aircraft_make_model=record.input.metadata.aircraft_make_model or "unknown",
            retrieved_context=format_context(context_entries),
        )
        analysis_resp = llm.chat(
            prompt,
            temperature=config.llm_temperature,
            max_tokens=config.llm_max_tokens,
            enable_thinking=config.llm_enable_thinking,
        )

        # 4. Optional post-hoc extraction
        extracted_factors = []
        extraction_meta = None
        if config.do_extraction and analysis_resp.text:
            ext_prompt = B1_EXTRACTION_PROMPT.replace("{free_text_analysis}", analysis_resp.text)
            ext_resp = llm.chat(
                ext_prompt,
                temperature=0.0,
                max_tokens=config.extraction_max_tokens,
            )
            extracted_factors = _parse_extraction(ext_resp.text)
            extraction_meta = {
                "latency_ms": ext_resp.latency_ms,
                "prompt_tokens": ext_resp.prompt_tokens,
                "completion_tokens": ext_resp.completion_tokens,
                "extraction_raw": ext_resp.text[:2000],  # ← ДОБАВИТЬ для дебага
                "extraction_parsed_count": len(extracted_factors),
            }

        total_latency_ms = analysis_resp.latency_ms + (extraction_meta["latency_ms"] if extraction_meta else 0)
        total_prompt_tokens = analysis_resp.prompt_tokens + (extraction_meta["prompt_tokens"] if extraction_meta else 0)
        total_completion_tokens = analysis_resp.completion_tokens + (extraction_meta["completion_tokens"] if extraction_meta else 0)

        pred = Prediction(
            id=record.id,
            retrieved=retrieval.retrieved,
            scores=[round(s, 10) for s in retrieval.scores],
            free_text_analysis=analysis_resp.text,
            extracted_factors=extracted_factors,
            _meta={
                "model": config.llm_model,
                "latency_ms": total_latency_ms,
                "prompt_tokens": total_prompt_tokens,
                "completion_tokens": total_completion_tokens,
                "extraction_enabled": config.do_extraction,
                "analysis_latency_ms": analysis_resp.latency_ms,
                "extraction_latency_ms": extraction_meta["latency_ms"] if extraction_meta else None,
            },
        )
        predictions.append(pred)
        print(f"[{i}/{len(records)}] {record.id}: {total_latency_ms:.0f} ms, "
              f"{len(extracted_factors)} extracted factors")

    # Save predictions
    pred_path = config.output_dir / config.b1_predictions_filename
    with pred_path.open("w", encoding="utf-8") as f:
        for pred in predictions:
            f.write(json.dumps(pred.model_dump(), separators=(",", ":"), sort_keys=True) + "\n")

    return {
        "predictions_path": str(pred_path),
        "records": len(predictions),
    }