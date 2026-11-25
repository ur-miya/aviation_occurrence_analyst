"""Configuration for the B0 retrieval baseline."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence


@dataclass(frozen=True)
class B0Config:
    """Configuration values for indexing, retrieval, and evaluation."""

    corpus_path: Path = Path("data/final_reports_2016-23_cons_2024-12-24.csv")
    golden_path: Path = Path("data/golden_set_final.jsonl")
    graded_labels_path: Path = Path("data/graded_labels.json")
    output_dir: Path = Path("outputs")
    index_dir: Path = Path("outputs/index")
    corpus_manifest_path: Path = Path("data/corpus_manifest.json")
    chunk_size: int = 500
    top_k: int = 5
    bm25_k1: float = 1.5
    bm25_b: float = 0.75
    query_fields: Sequence[str] = field(default_factory=lambda: ("narrative",))

    def ensure_output_dirs(self) -> None:
        """Create output directories if missing."""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.index_dir.mkdir(parents=True, exist_ok=True)

