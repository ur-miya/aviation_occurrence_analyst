"""Test extraction prompt on a sample free-text."""

import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT / "src"))

import json
import os
from aviation_b1.config import B1Config
from aviation_b1.llm import LLMClient
from aviation_b1.prompts import B1_EXTRACTION_PROMPT


# Load first prediction's free-text
with open("outputs/sanity_v2/b1_predictions.jsonl", encoding="utf-8") as f:
    pred = json.loads(f.readline())

free_text = pred["free_text_analysis"]
print(f"Free-text (first 400 chars):\n{free_text[:400]}\n")

cfg = B1Config()
llm = LLMClient(
    base_url=cfg.llm_base_url,
    model=cfg.llm_model,
    api_key=cfg.llm_api_key(),
    timeout=cfg.llm_timeout_s,
)

prompt = B1_EXTRACTION_PROMPT.replace("{free_text_analysis}", free_text)
print(f"=== EXTRACTION PROMPT ({len(prompt)} chars) ===")
print(prompt[:500])
print(f"\n=== LLM RESPONSE ===")
resp = llm.chat(prompt, temperature=0.0, max_tokens=2048)
print(f"Raw response:\n{resp.text}")
print(f"\nTokens: prompt={resp.prompt_tokens}, completion={resp.completion_tokens}")
print(f"Latency: {resp.latency_ms:.0f} ms")