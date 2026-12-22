from dataclasses import asdict
import numpy as np
class ReportTools:
    """Read-only search and lookup; invalid arguments raise ValueError, missing ID raises KeyError."""

    def __init__(self, index, chunks, reports):
        self.index, self.chunks, self.reports = index, chunks, reports

    def search_reports(
        self,
        query: str,
        exclude_report_id: str,
        top_k: int = 5,
        allowed_report_ids: set[str] | None = None,
    ) -> list[dict]:
        if not query.strip() or not 1 <= top_k <= 100:
            raise ValueError('Invalid query or top_k')

        if allowed_report_ids is None:
            scores = self.index.score(query)
            allowed_set = None
        else:
            allowed_set = (
                allowed_report_ids
                if isinstance(allowed_report_ids, set)
                else set(allowed_report_ids)
            )
            mask = np.array(
                [c.report_id in allowed_set for c in self.chunks],
                dtype=bool,
            )
            if not mask.any():
                return []
            scores = self.index.score_with_filter(query, mask)

        best = {}
        for c, s in zip(self.chunks, scores):
            if c.report_id == exclude_report_id or s <= 0:
                continue
            if allowed_set is not None and c.report_id not in allowed_set:
                continue
            if c.report_id not in best or s > best[c.report_id]['score']:
                best[c.report_id] = {
                    'report_id': c.report_id,
                    'score': float(s),
                    'chunk_id': c.chunk_id,
                }

        return sorted(best.values(), key=lambda x: (-x['score'], x['report_id']))[:top_k]

    def lookup_report(self, report_id: str) -> list[dict]:
        if report_id not in self.reports:
            raise KeyError(report_id)
        return [
            asdict(c)
            for c in self.reports[report_id]
            if c.section in ('probable_cause', 'findings', 'analysis')
        ]
