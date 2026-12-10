import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


@dataclass
class JudgeConfig:
    golden_path: Path = Path(
        "data/golden_set_final.jsonl"
    )

    output_dir: Path = Path(
        "outputs/judge"
    )

    prediction_paths: dict[str, Path] = field(
        default_factory=lambda: {
            "B0": Path(
                "outputs/b0/b0_predictions.jsonl"
            ),
            "B1": Path(
                "outputs/b1/b1_predictions.jsonl"
            ),
            "V1": Path(
                "outputs/v1/v1_predictions.jsonl"
            ),
            "V2": Path(
                "outputs/v2_full/v2_predictions.jsonl"
            ),
        }
    )
    # Independent local judge using Ollama
    base_url: str = field(
        default_factory=lambda: os.getenv(
            "JUDGE_BASE_URL",
            "http://localhost:11434/v1",
        )
    )

    model: str = field(
        default_factory=lambda: os.getenv(
            "JUDGE_MODEL",
            "llama3.1:8b",
        )
    )

    api_key: str = field(
        default_factory=lambda: os.getenv(
            "JUDGE_API_KEY",
            "ollama",
        )
    )

    temperature: float = 0.0
    max_tokens: int = 512
    timeout: float = 300.0

    random_seed: int = 42