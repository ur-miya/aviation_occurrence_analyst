"""V1 config"""
from dataclasses import dataclass
from pathlib import Path

from aviation_b1.config import B1Config


@dataclass(frozen=True)
class V1Config(B1Config):

    output_dir: Path = Path("outputs/v1")

    # Structured generation configuration
    llm_max_tokens: int = 4096

    # SHA256 of the locally verified raw CSV
    corpus_sha256: str = (
        "acdbe209d719f3ca16371c35a27e825f76"
        "fb5fecae26ced3978d85b66d86793f"
    )

    # Original documented corpus hash, retained for provenance
    documented_corpus_sha256: str = (
        "d6d5c26a95ac48e06a693ee0828c4d7cb"
        "5a6a73269de0b6adaa84a8a5118384a"
    )

    # Frozen corpus manifest
    frozen_manifest_path: Path = Path("data/manifest.csv")

    # Expected corpus sizes
    expected_raw_rows: int = 7462
    expected_rows: int = 7333

    # Corpus filtering
    min_report_chars: int = 2000
