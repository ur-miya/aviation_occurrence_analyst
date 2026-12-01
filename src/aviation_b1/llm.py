"""LLM client for B1. OpenAI-compatible endpoint."""

from __future__ import annotations

import time
from dataclasses import dataclass

from openai import OpenAI


@dataclass
class LLMResponse:
    text: str
    latency_ms: float
    prompt_tokens: int
    completion_tokens: int
    model: str
    had_reasoning: bool = False


class LLMClient:
    """Thin wrapper around OpenAI-compatible chat endpoint with thinking toggle."""

    def __init__(self, base_url: str, model: str, api_key: str, timeout: float = 90.0):
        if not api_key:
            raise ValueError("LLM api_key is empty — set B1_LLM_TOKEN env variable")
        self._client = OpenAI(base_url=base_url, api_key=api_key, timeout=timeout)
        self._model = model

    def chat(
        self,
        prompt: str,
        temperature: float = 0.0,
        max_tokens: int = 2048,
        enable_thinking: bool = False,
    ) -> LLMResponse:
        t0 = time.time()

        kwargs = {
            "model": self._model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }

        # Try to disable reasoning mode
        if not enable_thinking:
            kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}

        resp = self._client.chat.completions.create(**kwargs)
        latency_ms = (time.time() - t0) * 1000.0

        choice = resp.choices[0]
        message = choice.message
        content = (message.content or "").strip()
        reasoning = getattr(message, "reasoning_content", None) or ""
        had_reasoning = bool(reasoning)

        # Sanity: if content is empty AND model got cut off
        if not content:
            finish = getattr(choice, "finish_reason", "unknown")
            raise RuntimeError(
                f"LLM returned empty content (finish_reason={finish!r}, "
                f"max_tokens={max_tokens}). "
                f"If finish_reason='length' — increase max_tokens or disable thinking. "
                f"Reasoning preview: {reasoning[:200]!r}"
            )

        usage = resp.usage
        return LLMResponse(
            text=content,
            latency_ms=latency_ms,
            prompt_tokens=int(usage.prompt_tokens) if usage else 0,
            completion_tokens=int(usage.completion_tokens) if usage else 0,
            model=self._model,
            had_reasoning=had_reasoning,
        )