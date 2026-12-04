import json
import re
import time

from dataclasses import asdict

from aviation_b1.llm import LLMClient

from .index import build_index
from .tools import ReportTools
from .models import Response
from .prompts import build_prompt, build_repair_prompt
from pydantic import ValidationError
from .citations import verify
from .tracing import append_jsonl


def clean_json_response(text: str) -> str:
    """Remove optional Markdown fences from JSON."""

    text = text.strip()

    match = re.fullmatch(
        r"```(?:json)?\s*(.*?)\s*```",
        text,
        flags=re.DOTALL | re.IGNORECASE
    )

    if match:
        return match.group(1).strip()

    return text


def run(
    config,
    limit=None,
    preliminary=False,
    leakage_only=False
):

    records = [
        json.loads(line)
        for line in config.golden_path.read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]

    if preliminary or leakage_only:
        records = [
            record
            for record in records
            if record["input"].get(
                "has_interpretation_leakage"
            )
            and record["input"].get(
                "preliminary_narrative"
            )
        ]

    if limit is not None:
        records = records[:limit]

    if not records:
        raise ValueError("No selected records")

    out = config.output_dir
    out.mkdir(parents=True, exist_ok=True)

    index, chunks, reports, parsing_stats = build_index(
        config
    )

    (out / "v1_parsing_report.json").write_text(
        json.dumps(
            parsing_stats,
            indent=2,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    tools = ReportTools(index, chunks, reports)

    llm = LLMClient(
        config.llm_base_url,
        config.llm_model,
        config.llm_api_key(),
        config.llm_timeout_s
    )

    predpath = out / "v1_predictions.jsonl"
    tracepath = out / "v1_traces.jsonl"

    for path in (predpath, tracepath):
        if path.exists():
            raise FileExistsError(f"Choose a new output directory: {path}")
    for path in (predpath, tracepath):
        path.write_text("", encoding="utf-8")

    for number, record in enumerate(records, start=1):

        start = time.perf_counter()

        rid = record["id"]
        inp = record["input"]

        narrative = inp[
            "preliminary_narrative"
            if preliminary
            else "narrative"
        ]

        # Tool 1: historical report retrieval.
        retrieval_start = time.perf_counter()

        hits = tools.search_reports(
            narrative,
            rid,
            config.top_k
        )

        ids = [hit["report_id"] for hit in hits]

        if rid in ids:
            raise ValueError(
                f"Self-retrieval detected: {rid}"
            )

        if len(ids) != len(set(ids)):
            raise ValueError(
                f"Duplicate retrieved IDs: {rid}"
            )

        retrieval_ms = (
            time.perf_counter() - retrieval_start
        ) * 1000

        # Tool 2: read-only report lookup.
        lookup_start = time.perf_counter()

        context = {
            report_id: tools.lookup_report(report_id)
            for report_id in ids
        }

        lookup_ms = (
            time.perf_counter() - lookup_start
        ) * 1000

        prompt = build_prompt(
            narrative,
            inp.get("metadata", {}),
            context
        )

        prediction = {
            "id": rid,
            "retrieved": ids,
            "scores": [
                hit["score"] for hit in hits
            ],
            "schema_valid": False,
            "repair_attempted": False,
            "repair_success": False,
            "llm_calls": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "raw_json_valid": False,
            "format_normalized": False,
            "final_schema_valid": False,
            "response": None,
            "guardrail_triggered": False,
            "citation_stats": {
                "total": 0,
                "valid": 0,
                "invalid": 0,
                "errors": []
            },
            "retrieval_ms": retrieval_ms,
            "lookup_ms": lookup_ms
        }

        trace = {
            "id": rid,
            "model": config.llm_model,
            "prompt": prompt,
            "temperature": config.llm_temperature,
            "max_tokens": config.llm_max_tokens,
            "narrative_mode": (
                "preliminary"
                if preliminary
                else "full"
            ),
            "tool_calls": [
                {
                    "tool": "search_reports",
                    "excluded_report_id": rid,
                    "top_k": config.top_k,
                    "returned_ids": ids,
                    "latency_ms": retrieval_ms
                },
                {
                    "tool": "lookup_report",
                    "report_ids": ids,
                    "latency_ms": lookup_ms
                }
            ]
        }

        trace["llm_calls"] = []

        def call_model(call_prompt, stage):
            call = {"stage": stage, "prompt": call_prompt,
                    "model": config.llm_model,
                    "temperature": config.llm_temperature,
                    "max_tokens": config.llm_max_tokens}
            trace["llm_calls"].append(call)
            prediction["llm_calls"] += 1
            t0 = time.perf_counter()
            try:
                result = llm.chat(call_prompt, temperature=config.llm_temperature,
                                  max_tokens=config.llm_max_tokens, enable_thinking=False)
                call.update(asdict(result))
                prediction["prompt_tokens"] += result.prompt_tokens
                prediction["completion_tokens"] += result.completion_tokens
                return result
            except Exception as error:
                call["error"] = str(error)
                raise
            finally:
                call["wall_latency_ms"] = (time.perf_counter() - t0) * 1000

        try:
            result = call_model(prompt, "initial")
            trace.update(asdict(result))
            try:
                json.loads(result.text)
                prediction["raw_json_valid"] = True
            except json.JSONDecodeError:
                pass
            cleaned_text = clean_json_response(result.text)
            prediction["format_normalized"] = cleaned_text != result.text.strip()
            try:
                response = Response.model_validate_json(cleaned_text)
                prediction["schema_valid"] = True
            except ValidationError as error:
                prediction["initial_validation_error"] = str(error)
                prediction["repair_attempted"] = True
                repair_prompt = build_repair_prompt(prompt, result.text, str(error))
                repaired = call_model(repair_prompt, "repair")
                response = Response.model_validate_json(clean_json_response(repaired.text))
                prediction["repair_success"] = True

            prediction["raw_response"] = (
                response.model_dump()
            )

            # Verify historical citations.
            cases, citation_stats = verify(
                response,
                context
            )

            prediction["citation_stats"] = (
                citation_stats
            )

            if citation_stats["invalid"] > 0:
                prediction["guardrail_triggered"] = True

            if cases:
                response = response.model_copy(
                    update={
                        "similar_cases": cases
                    }
                )

            elif not response.refusal:

                # Fail closed when no evidence-backed
                # historical cases survive verification.
                prediction["guardrail_triggered"] = True

                response = response.model_copy(
                    update={
                        "similar_cases": [],
                        "refusal": True,
                        "uncertainty": "high",
                        "uncertainty_rationale": (
                            "No historical contributing "
                            "factors passed citation "
                            "verification."
                        ),
                        "insufficient_evidence_status": (
                            "full"
                        ),
                        "insufficient_evidence_reason": (
                            "No verified historical "
                            "contributing factors remain."
                        )
                    }
                )

            # Revalidate after guardrail processing.
            final_response = Response.model_validate(
                response.model_dump()
            )

            prediction["response"] = (
                final_response.model_dump()
            )

            prediction["final_schema_valid"] = True

        except Exception as error:

            prediction["error"] = str(error)

            prediction["error_type"] = (
                type(error).__name__
            )

            trace["error"] = str(error)

            trace["error_type"] = (
                type(error).__name__
            )

        prediction["latency_ms"] = (
            time.perf_counter() - start
        ) * 1000

        trace["schema_valid"] = (
            prediction["schema_valid"]
        )

        trace["raw_json_valid"] = (
            prediction["raw_json_valid"]
        )

        trace["final_schema_valid"] = (
            prediction["final_schema_valid"]
        )

        trace["guardrail_triggered"] = (
            prediction["guardrail_triggered"]
        )

        trace["citation_stats"] = (
            prediction["citation_stats"]
        )

        trace["total_latency_ms"] = (
            prediction["latency_ms"]
        )

        for key in ("repair_attempted", "repair_success", "prompt_tokens", "completion_tokens"):
            trace[key] = prediction[key]
        append_jsonl(tracepath, trace)
        append_jsonl(predpath, prediction)

        print(
            f"[{number}/{len(records)}] "
            f"{rid} | "
            f"schema={prediction['schema_valid']} | "
            f"final={prediction['final_schema_valid']} | "
            f"citations="
            f"{prediction['citation_stats']['valid']}/"
            f"{prediction['citation_stats']['total']} | "
            f"latency={prediction['latency_ms']:.0f} ms"
        )

        if prediction.get("error"):
            print(
                "  Error:",
                prediction["error"]
            )

    from .evaluate import evaluate

    evaluate(
        records,
        predpath,
        out / "v1_metrics.json",
        config.top_k
    )
