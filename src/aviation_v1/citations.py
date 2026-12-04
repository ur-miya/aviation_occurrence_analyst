import re


def norm(text: str) -> str:
    """Normalize whitespace without changing evidence content."""
    return re.sub(r"\s+", " ", text).strip()


def verify(response, context):
    """
    Verify historical citations against retrieved chunks.

    Returns:
        verified_cases
        citation_statistics
    """

    chunks = {}

    for report_id, report_chunks in context.items():
        for chunk in report_chunks:
            chunk_id = chunk["chunk_id"]

            if chunk_id in chunks:
                raise ValueError(
                    f"Duplicate chunk ID: {chunk_id}"
                )

            if chunk["report_id"] != report_id:
                raise ValueError(
                    f"Inconsistent context report ID: {chunk_id}"
                )

            chunks[chunk_id] = chunk

    errors = []
    total = 0
    valid = 0
    cases = []

    for case in response.similar_cases:
        factors = []

        for factor in case.contributing_factors:
            total += 1

            evidence = factor.evidence_citation
            chunk = chunks.get(evidence.chunk_id)

            reason = None

            if case.report_id not in context:
                reason = "report_not_retrieved"

            elif chunk is None:
                reason = "unknown_chunk_id"

            elif chunk["report_id"] != case.report_id:
                reason = "report_id_mismatch"

            elif chunk["section"] != factor.source:
                reason = "section_mismatch"

            elif chunk["page"] != evidence.page:
                reason = "page_mismatch"

            elif not norm(evidence.passage):
                reason = "empty_evidence"

            elif norm(evidence.passage) not in norm(
                chunk["text"]
            ):
                reason = "passage_not_found"

            if reason is None:
                valid += 1
                factors.append(factor)

            else:
                errors.append({
                    "report_id": case.report_id,
                    "factor": factor.factor,
                    "chunk_id": evidence.chunk_id,
                    "reason": reason
                })

        if factors:
            verified_case = case.model_copy(
                update={
                    "contributing_factors": factors
                }
            )

            cases.append(verified_case)

    return cases, {
        "total": total,
        "valid": valid,
        "invalid": total - valid,
        "errors": errors
    }
