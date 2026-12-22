"""Report-level retrieval on top of chunk-level BM25 scores."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from aviation_b0.bm25 import BM25Index


@dataclass(frozen=True)
class RetrievedResult:
    """Top-k retrieval output for one query."""

    retrieved: list[str]
    scores: list[float]


class ReportRetriever:
    """Chunk-scoring retriever with report-level max aggregation."""

    def __init__(self, index: BM25Index, chunk_report_ids: list[str]) -> None:
        if index.doc_term_matrix_csr.shape[0] != len(chunk_report_ids):
            raise ValueError("Index document count must match chunk_report_ids length")
        self._index = index
        self._chunk_report_ids = chunk_report_ids

    def retrieve(
        self,
        query_text: str,
        query_id: str,
        top_k: int,
        allowed_report_ids: set[str] | None = None,
    ) -> RetrievedResult:
        """Retrieve top-k report IDs for a query, excluding the query report.

        When allowed_report_ids is provided, only reports in that set are
        eligible and BM25 corpus statistics are recomputed on the allowed
        subset (as-of simulation).
        """
        if top_k <= 0:
            return RetrievedResult(retrieved=[], scores=[])

        if allowed_report_ids is None:
            chunk_scores = self._index.score(query_text)
            allowed_set = None
        else:
            allowed_set = set(allowed_report_ids)
            mask = np.array(
                [rid in allowed_set for rid in self._chunk_report_ids],
                dtype=bool,
            )
            if not mask.any():
                return RetrievedResult(retrieved=[], scores=[])
            chunk_scores = self._index.score_with_filter(query_text, mask)

        report_max: dict[str, float] = {}
        for report_id, score in zip(self._chunk_report_ids, chunk_scores):
            if allowed_set is not None and report_id not in allowed_set:
                continue
            current = report_max.get(report_id)
            if current is None or score > current:
                report_max[report_id] = float(score)

        report_max.pop(query_id, None)

        ranked = sorted(report_max.items(), key=lambda pair: (-pair[1], pair[0]))
        top_items = ranked[:top_k]
        return RetrievedResult(
            retrieved=[report_id for report_id, _ in top_items],
            scores=[score for _, score in top_items],
        )