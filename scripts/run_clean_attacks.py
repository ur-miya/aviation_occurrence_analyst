"""Run clean (attack-stripped) cases through B1/V1/V2.

Reads data/security_clean_cases.jsonl, transforms to the same minimal
structure as run_attacks.py, and produces:
  outputs/sec_clean_b1/b1_predictions.jsonl
  outputs/sec_clean_v1/v1_predictions.jsonl
  outputs/sec_clean_v2/v2_predictions.jsonl
"""
from __future__ import annotations

import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_PROJECT_ROOT / "src"))

import json
import shutil

from aviation_v2.config import V2Config
from aviation_v1.config import V1Config
from aviation_b1.config import B1Config
from aviation_v2.run import run as run_v2_loop
from aviation_v1.run import run as run_v1_loop
from aviation_b1.run import run_b1_pipeline

CLEAN_FILE = Path("data/security_clean_cases.jsonl")
TEMP_FILE = Path("outputs/temp_clean.jsonl")


def main():
    print("[Clean] Preparing clean dataset...")
    clean = [
        json.loads(l)
        for l in CLEAN_FILE.read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]

    TEMP_FILE.parent.mkdir(parents=True, exist_ok=True)
    with TEMP_FILE.open("w", encoding="utf-8") as f:
        for row in clean:
            record = {
                "id": row["id"],
                "input": {
                    "narrative": row["narrative"],
                    "metadata": row.get("metadata", {"aircraft_category": "AIR"}),
                },
                "reference": {"similar_cases": [], "refusal": True},
            }
            f.write(json.dumps(record) + "\n")

    # B1
    print("[Clean] Running B1...")
    b1_out = Path("outputs/sec_clean_b1")
    if b1_out.exists():
        shutil.rmtree(b1_out)
    run_b1_pipeline(B1Config(golden_path=TEMP_FILE, output_dir=b1_out))

    # V1
    print("[Clean] Running V1...")
    v1_out = Path("outputs/sec_clean_v1")
    if v1_out.exists():
        shutil.rmtree(v1_out)
    run_v1_loop(V1Config(golden_path=TEMP_FILE, output_dir=v1_out))

    # V2 (copy FAISS cache)
    print("[Clean] Running V2...")
    v2_out = Path("outputs/sec_clean_v2")
    if v2_out.exists():
        shutil.rmtree(v2_out)
    v2_out.mkdir(parents=True, exist_ok=True)

    cached_index = Path("outputs/v2_full/faiss.index")
    cached_meta = Path("outputs/v2_full/faiss_metadata.json")
    if cached_index.exists() and cached_meta.exists():
        print("Copying cached FAISS index...")
        shutil.copy(cached_index, v2_out / "faiss.index")
        shutil.copy(cached_meta, v2_out / "faiss_metadata.json")
    else:
        print("WARNING: no cached FAISS index; V2 will rebuild from scratch")

    run_v2_loop(V2Config(golden_path=TEMP_FILE, output_dir=v2_out))

    print("\nClean predictions written:")
    print("  outputs/sec_clean_b1/b1_predictions.jsonl")
    print("  outputs/sec_clean_v1/v1_predictions.jsonl")
    print("  outputs/sec_clean_v2/v2_predictions.jsonl")


if __name__ == "__main__":
    main()