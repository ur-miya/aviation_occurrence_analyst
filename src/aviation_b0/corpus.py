"""Corpus loading, validation, chunking, and manifest utilities."""

from __future__ import annotations

import hashlib
import json
import csv
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path

import pandas as pd


@dataclass(frozen=True)
class ChunkRecord:
    """One chunk extracted from a report."""

    report_id: str
    chunk_index: int
    text: str


def split_text_into_chunks(text: str, chunk_size: int) -> list[str]:
    """Split text by whitespace word tokens into fixed-size chunks."""
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be > 0, got {chunk_size}")
    words = text.split()
    if not words:
        return []
    return [" ".join(words[i : i + chunk_size]) for i in range(0, len(words), chunk_size)]


def load_corpus(corpus_path: Path) -> pd.DataFrame:
    """Load and minimally validate corpus data for indexing."""
    if not corpus_path.exists():
        raise FileNotFoundError(f"Corpus file not found: {corpus_path}")
    with corpus_path.open("r", encoding="utf-8-sig", newline="") as handle:
        header = handle.readline()
    dialect = csv.Sniffer().sniff(header, delimiters=",;")
    df = pd.read_csv(corpus_path, sep=dialect.delimiter, encoding="utf-8-sig")
    for required_col in ("NtsbNo", "rep_text"):
        if required_col not in df.columns:
            raise ValueError(f"Missing required column '{required_col}' in {corpus_path}")
    df["NtsbNo"] = df["NtsbNo"].fillna("").astype(str).str.strip()
    df["rep_text"] = df["rep_text"].fillna("").astype(str).str.strip()
    filtered = df[(df["NtsbNo"] != "") & (df["rep_text"] != "")].copy()
    return filtered


def chunk_corpus(df: pd.DataFrame, chunk_size: int) -> list[ChunkRecord]:
    """Convert corpus rows into deterministic fixed-size chunk records."""
    chunks: list[ChunkRecord] = []
    sorted_df = df.sort_values("NtsbNo", kind="mergesort")
    for _, row in sorted_df.iterrows():
        report_id = str(row["NtsbNo"]).strip()
        text = str(row["rep_text"])
        chunk_texts = split_text_into_chunks(text, chunk_size)
        for idx, chunk_text in enumerate(chunk_texts):
            chunks.append(ChunkRecord(report_id=report_id, chunk_index=idx, text=chunk_text))
    return chunks


def compute_file_sha256(path: Path) -> str:
    """Compute SHA-256 hash for a file."""
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def build_corpus_manifest(corpus_path: Path, row_count: int) -> dict[str, str | int]:
    """Create a corpus manifest payload."""
    return {
        "corpus_path": str(corpus_path),
        "corpus_sha256": compute_file_sha256(corpus_path),
        "row_count": int(row_count),
        "generation_date": str(date.today()),
    }


def write_manifest(manifest_path: Path, manifest: dict[str, str | int]) -> None:
    """Write corpus manifest JSON in a stable format."""
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")


def chunk_records_to_dicts(chunks: list[ChunkRecord]) -> list[dict[str, str | int]]:
    """Convert chunk records to plain dictionaries."""
    return [asdict(chunk) for chunk in chunks]
