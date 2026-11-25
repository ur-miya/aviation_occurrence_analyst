"""Export top-k BM25 candidates per golden query for manual grading."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from aviation_b0.config import B0Config
from aviation_b0.evaluate import load_golden_records
from aviation_b0.run import _build_or_load_index, _compose_query_text
from aviation_b0.retriever import ReportRetriever


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description="Export retrieval candidates for manual grading")
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--golden", type=Path, default=B0Config().golden_path)
    parser.add_argument("--corpus", type=Path, default=B0Config().corpus_path)
    parser.add_argument("--chunk-size", type=int, default=B0Config().chunk_size)
    parser.add_argument("--output-dir", type=Path, default=B0Config().output_dir)
    parser.add_argument("--query-fields", type=str, default="narrative")
    args = parser.parse_args()

    query_fields = tuple(field.strip() for field in args.query_fields.split(",") if field.strip())
    config = B0Config(
        corpus_path=args.corpus,
        golden_path=args.golden,
        output_dir=args.output_dir,
        index_dir=args.output_dir / "index",
        chunk_size=args.chunk_size,
        top_k=args.k,
        query_fields=query_fields or ("narrative",),
    )
    config.ensure_output_dirs()

    index, chunk_report_ids, _, _ = _build_or_load_index(config)
    retriever = ReportRetriever(index=index, chunk_report_ids=chunk_report_ids)
    records = load_golden_records(config.golden_path)

    payload: dict[str, list[dict[str, float | str]]] = {}
    for record in records:
        query_text = _compose_query_text(record, tuple(config.query_fields))
        result = retriever.retrieve(query_text=query_text, query_id=record.id, top_k=args.k)
        payload[record.id] = [
            {"report_id": report_id, "score": round(score, 10)}
            for report_id, score in zip(result.retrieved, result.scores)
        ]

    out_path = config.output_dir / "candidates_for_grading.json"
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()

