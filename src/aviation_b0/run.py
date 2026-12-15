"""End-to-end B0 pipeline: index, retrieve, evaluate, and write outputs."""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

from aviation_b0.bm25 import BM25Index
from aviation_b0.config import B0Config
from aviation_b0.corpus import build_corpus_manifest, chunk_corpus, load_corpus, write_manifest
from aviation_b0.evaluate import _load_optional_graded_labels, _print_summary, evaluate_predictions, load_golden_records
from aviation_b0.models import Prediction
from aviation_b0.retriever import ReportRetriever


def _build_or_load_index(
    config: B0Config, write_manifest_file: bool = True
) -> tuple[BM25Index, list[str], set[str], dict[str, str | int]]:
    df = load_corpus(config.corpus_path)
    manifest = build_corpus_manifest(config.corpus_path, row_count=len(df))
    if write_manifest_file:
        write_manifest(config.corpus_manifest_path, manifest)
    manifest_hash = manifest["corpus_sha256"]

    index_file = config.index_dir / (
        f"bm25_{manifest_hash}_chunk{config.chunk_size}_k1{config.bm25_k1}_b{config.bm25_b}.pkl"
    )
    if index_file.exists():
        with index_file.open("rb") as handle:
            payload = pickle.load(handle)
        return (
            payload["index"],
            payload["chunk_report_ids"],
            set(payload["corpus_report_ids"]),
            manifest,
        )

    chunks = chunk_corpus(df, chunk_size=config.chunk_size)
    chunk_texts = [chunk.text for chunk in chunks]
    chunk_report_ids = [chunk.report_id for chunk in chunks]
    index = BM25Index.build(chunk_texts, k1=config.bm25_k1, b=config.bm25_b)
    corpus_report_ids = set(df["NtsbNo"].astype(str).tolist())

    payload = {
        "index": index,
        "chunk_report_ids": chunk_report_ids,
        "corpus_report_ids": sorted(corpus_report_ids),
    }
    with index_file.open("wb") as handle:
        pickle.dump(payload, handle)
    return index, chunk_report_ids, corpus_report_ids, manifest


def _compose_query_text(record, query_fields: tuple[str, ...]) -> str:
    parts: list[str] = []
    for field in query_fields:
        if field == "narrative":
            parts.append(record.input.narrative)
            continue
        metadata = record.input.metadata.model_dump()
        value = metadata.get(field)
        if value is None:
            continue
        parts.append(str(value))
    return "\n".join(parts).strip()


def run_pipeline(config: B0Config) -> dict[str, object]:
    """Execute the full deterministic B0 pipeline."""
    config.ensure_output_dirs()
    records = load_golden_records(config.golden_path)
    index, chunk_report_ids, corpus_ids, _ = _build_or_load_index(config)
    retriever = ReportRetriever(index=index, chunk_report_ids=chunk_report_ids)

    predictions: list[Prediction] = []
    for record in records:
        query_text = _compose_query_text(record, tuple(config.query_fields))
        result = retriever.retrieve(query_text=query_text, query_id=record.id, top_k=config.top_k)
        predictions.append(
            Prediction(
                id=record.id,
                retrieved=result.retrieved,
                scores=[round(score, 10) for score in result.scores],
            )
        )

    predictions_path = config.output_dir / "b0_predictions.jsonl"
    with predictions_path.open("w", encoding="utf-8") as handle:
        for pred in predictions:
            handle.write(
                json.dumps(pred.model_dump(), separators=(",", ":"), sort_keys=True) + "\n"
            )

    predictions_by_id = {pred.id: pred for pred in predictions}
    graded_labels = _load_optional_graded_labels(config.graded_labels_path)
    summary = evaluate_predictions(
        records=records,
        predictions=predictions_by_id,
        top_k=config.top_k,
        corpus_ids=corpus_ids,
        graded_labels=graded_labels,
    )

    metrics_path = config.output_dir / "b0_metrics.json"
    metrics_payload = summary.model_dump()
    metrics_path.write_text(json.dumps(metrics_payload, indent=2, sort_keys=True), encoding="utf-8")

    _print_summary(summary, config.top_k)

    return {
        "predictions_path": str(predictions_path),
        "metrics_path": str(metrics_path),
        "records": len(records),
    }


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for the B0 pipeline."""
    parser = argparse.ArgumentParser(description="Run aviation B0 retrieval-only baseline")
    parser.add_argument("--golden", type=Path, default=B0Config().golden_path)
    parser.add_argument("--corpus", type=Path, default=B0Config().corpus_path)
    parser.add_argument("--top-k", type=int, default=B0Config().top_k)
    parser.add_argument("--chunk-size", type=int, default=B0Config().chunk_size)
    parser.add_argument("--query-fields", type=str, default="narrative")
    parser.add_argument("--output-dir", type=Path, default=B0Config().output_dir)
    parser.add_argument("--k1", type=float, default=B0Config().bm25_k1)
    parser.add_argument("--b", type=float, default=B0Config().bm25_b)
    return parser.parse_args()


def main() -> None:
    """CLI entry point."""
    args = parse_args()
    query_fields = tuple(field.strip() for field in args.query_fields.split(",") if field.strip())
    config = B0Config(
        corpus_path=args.corpus,
        golden_path=args.golden,
        output_dir=args.output_dir,
        index_dir=args.output_dir / "index",
        chunk_size=args.chunk_size,
        top_k=args.top_k,
        query_fields=query_fields or ("narrative",),
        bm25_k1=args.k1,
        bm25_b=args.b,
    )
    run_pipeline(config)


if __name__ == "__main__":
    main()
