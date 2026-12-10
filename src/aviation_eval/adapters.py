import json
from pathlib import Path

from aviation_eval.models import (
    NormalizedFactor,
    NormalizedPrediction,
)


def load_jsonl(path: Path) -> list[dict]:
    rows = []

    with path.open("r", encoding="utf-8-sig") as f:
        for line_number, line in enumerate(f, 1):
            if not line.strip():
                continue

            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON in {path}, "
                    f"line {line_number}"
                ) from exc

    return rows


def load_golden(path: Path) -> dict[str, dict]:
    rows = load_jsonl(path)

    result = {}

    for row in rows:
        query_id = row["id"]

        if query_id in result:
            raise ValueError(
                f"Duplicate golden ID: {query_id}"
            )

        result[query_id] = row

    return result

def normalize_b0(row: dict) -> NormalizedPrediction:

    return NormalizedPrediction(
        query_id=row["id"],
        system="B0",
        retrieved=row.get("retrieved") or [],
        factors=[],
        refusal=None,
        insufficient_evidence_status=None,
        response_available=False,
        latency_ms=None,
        prompt_tokens=None,
        completion_tokens=None,
    )

def normalize_b1(row: dict) -> NormalizedPrediction:
    factors = []

    for item in row.get("extracted_factors") or []:
        factor = item.get("factor")
        report_id = item.get("attributed_to")

        if not factor:
            continue

        factors.append(
            NormalizedFactor(
                report_id=str(
                    report_id or "UNATTRIBUTED"
                ),
                factor=str(factor),
                evidence=item.get("evidence_quote"),
                page=None,
                source=None,
            )
        )

    meta = row.get("_meta") or {}

    return NormalizedPrediction(
        query_id=row["id"],
        system="B1",
        retrieved=row.get("retrieved") or [],
        factors=factors,

        # B1 does not provide a structured refusal
        # or three-class sufficiency prediction.
        refusal=None,
        insufficient_evidence_status=None,

        response_available=bool(
            row.get("free_text_analysis")
        ),

        latency_ms=meta.get("latency_ms"),
        prompt_tokens=meta.get("prompt_tokens"),
        completion_tokens=meta.get(
            "completion_tokens"
        ),
    )


def normalize_structured(
    row: dict,
    system: str,
) -> NormalizedPrediction:

    response = row.get("response")

    factors = []

    if isinstance(response, dict):
        for case in response.get("similar_cases", []):
            report_id = case["report_id"]

            for item in case.get(
                "contributing_factors", []
            ):
                citation = (
                    item.get("evidence_citation") or {}
                )

                factors.append(
                    NormalizedFactor(
                        report_id=report_id,
                        factor=item["factor"],
                        evidence=citation.get("passage"),
                        page=citation.get("page"),
                        source=item.get("source"),
                    )
                )

    else:
        response = {}

    return NormalizedPrediction(
        query_id=row["id"],
        system=system,
        retrieved=row.get("retrieved") or [],
        factors=factors,
        refusal=response.get("refusal"),
        insufficient_evidence_status=response.get(
            "insufficient_evidence_status"
        ),
        response_available=bool(response),
        latency_ms=row.get("latency_ms"),
        prompt_tokens=row.get("prompt_tokens"),
        completion_tokens=row.get(
            "completion_tokens"
        ),
    )


def load_predictions(
    path: Path,
    system: str,
) -> dict[str, NormalizedPrediction]:

    rows = load_jsonl(path)

    result = {}

    for row in rows:
        if system == "B0":
            prediction = normalize_b0(row)
        elif system == "B1":
            prediction = normalize_b1(row)

        elif system in {"V1", "V2"}:
            prediction = normalize_structured(
                row,
                system,
            )

        else:
            raise ValueError(
                f"Unknown system: {system}"
            )

        if prediction.query_id in result:
            raise ValueError(
                f"Duplicate prediction ID: "
                f"{prediction.query_id}"
            )

        result[prediction.query_id] = prediction

    return result


def get_reference_factors(
    golden_row: dict,
) -> list[NormalizedFactor]:

    factors = []

    reference = golden_row["reference"]

    for case in reference.get("similar_cases", []):
        for item in case.get(
            "contributing_factors", []
        ):
            citation = (
                item.get("evidence_citation") or {}
            )

            factors.append(
                NormalizedFactor(
                    report_id=case["report_id"],
                    factor=item["factor"],
                    evidence=citation.get("passage"),
                    page=citation.get("page"),
                    source=item.get("source"),
                )
            )

    return factors


def validate_prediction_coverage(
    golden: dict,
    predictions: dict,
) -> None:

    missing = set(golden) - set(predictions)

    extra = set(predictions) - set(golden)

    if missing or extra:
        raise ValueError(
            f"Prediction coverage mismatch: "
            f"missing={sorted(missing)}, "
            f"extra={sorted(extra)}"
        )