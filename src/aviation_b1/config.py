"""Configuration for B1: BM25 retrieval + LLM free-text generation."""

from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv

from aviation_b0.config import B0Config

load_dotenv()


@dataclass(frozen=True)
class B1Config(B0Config):
    """B1Config = B0Config + LLM settings."""

    llm_base_url: str = "http://10.32.2.11:35000/v1"
    llm_model: str = "qwen3.8-27b"
    llm_api_key_env: str = "B1_LLM_TOKEN"
    llm_temperature: float = 0.0
    llm_max_tokens: int = 2048 
    llm_timeout_s: float = 90.0

    do_extraction: bool = True
    extraction_max_tokens: int = 2048
    llm_enable_thinking: bool = False

    b1_predictions_filename: str = "b1_predictions.jsonl"
    b1_metrics_filename: str = "b1_metrics.json"

    def llm_api_key(self) -> str:
        """Read token from env (never store in code)."""
        token = os.environ.get(self.llm_api_key_env, "").strip()
        if not token:
            raise ValueError(
                f"Environment variable {self.llm_api_key_env} is empty. "
                f"Check your .env file or shell export."
            )
        return token