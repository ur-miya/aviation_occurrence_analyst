import json
import time

from datetime import datetime, timezone
from pathlib import Path

from openai import OpenAI
from pydantic import BaseModel

from aviation_eval.config import JudgeConfig

from aviation_eval.models import (
    SufficiencyVerdict,
    SemanticMatchVerdict,
    EvidenceSupportVerdict,
)

from aviation_eval.prompts import (
    build_sufficiency_prompt,
    build_semantic_match_prompt,
    build_evidence_support_prompt,
)


class AviationJudge:

    def __init__(
        self,
        config: JudgeConfig,
        trace_path: Path,
    ):
        self.config = config
        self.trace_path = trace_path

        self.trace_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.client = OpenAI(
            base_url=config.base_url,
            api_key=config.api_key,
            timeout=config.timeout,
            max_retries=0,
        )

    def _write_trace(self, trace: dict):
        with self.trace_path.open(
            "a",
            encoding="utf-8",
        ) as f:
            f.write(
                json.dumps(
                    trace,
                    ensure_ascii=False,
                )
                + "\n"
            )

    @staticmethod
    def _normalize_json(text: str) -> str:

        text = text.strip()

        if (
            text.startswith("```")
            and text.endswith("```")
        ):
            lines = text.splitlines()
            text = "\n".join(
                lines[1:-1]
            ).strip()

        return text

    def _call(
        self,
        task: str,
        item_id: str,
        prompt: str,
        schema: type[BaseModel],
    ) -> BaseModel:

        start = time.perf_counter()

        trace = {
            "timestamp": datetime.now(
                timezone.utc
            ).isoformat(),

            "task": task,
            "item_id": item_id,
            "model": self.config.model,
            "endpoint": self.config.base_url,
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens,
            "prompt": prompt,
            "schema_valid": False,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "usage_available": False,
        }

        try:

            response = (
                self.client.chat.completions.create(
                    model=self.config.model,

                    messages=[
                        {
                            "role": "system",
                            "content": (
                                "You are an independent "
                                "evaluation judge. Return "
                                "only valid JSON following "
                                "the requested schema."
                            ),
                        },
                        {
                            "role": "user",
                            "content": prompt,
                        },
                    ],

                    temperature=self.config.temperature,

                    max_tokens=self.config.max_tokens,

                    response_format={
                        "type": "json_object"
                    },
                )
            )

            if response.usage is not None:
                trace["prompt_tokens"] = (
                    response.usage.prompt_tokens
                )

                trace["completion_tokens"] = (
                    response.usage.completion_tokens
                )

                trace["usage_available"] = True

            trace["response_model"] = response.model

            trace["finish_reason"] = (
                response.choices[0].finish_reason
            )

            raw_text = (
                response.choices[0].message.content
            )

            trace["raw_response"] = raw_text

            if not raw_text:
                raise ValueError(
                    "Judge returned empty content"
                )

            cleaned = self._normalize_json(
                raw_text
            )

            verdict = schema.model_validate_json(
                cleaned
            )

            trace["schema_valid"] = True

            trace["verdict"] = (
                verdict.model_dump()
            )

            return verdict

        except Exception as exc:

            trace["error"] = str(exc)

            trace["error_type"] = (
                type(exc).__name__
            )

            print(
                f"[JUDGE ERROR] "
                f"{item_id}: {exc}"
            )

            raise

        finally:

            trace["wall_latency_ms"] = (
                time.perf_counter() - start
            ) * 1000

            self._write_trace(trace)

    def judge_sufficiency(
        self,
        query_id: str,
        narrative: str,
        metadata: dict,
        investigation_evidence: dict | None = None,
    ) -> SufficiencyVerdict:

        prompt = build_sufficiency_prompt(
            narrative=narrative,
            metadata=metadata,
            investigation_evidence=(
                investigation_evidence
            ),
        )

        return self._call(
            task="evidence_sufficiency",
            item_id=query_id,
            prompt=prompt,
            schema=SufficiencyVerdict,
        )

    def judge_semantic_match(
        self,
        item_id: str,
        report_id: str,
        reference_factor: str,
        predicted_factor: str,
    ) -> SemanticMatchVerdict:

        prompt = build_semantic_match_prompt(
            report_id=report_id,
            reference_factor=reference_factor,
            predicted_factor=predicted_factor,
        )

        return self._call(
            task="semantic_match",
            item_id=item_id,
            prompt=prompt,
            schema=SemanticMatchVerdict,
        )

    def judge_evidence_support(
        self,
        item_id: str,
        report_id: str,
        factor: str,
        evidence: str,
    ) -> EvidenceSupportVerdict:

        prompt = build_evidence_support_prompt(
            report_id=report_id,
            factor=factor,
            evidence=evidence,
        )

        return self._call(
            task="evidence_support",
            item_id=item_id,
            prompt=prompt,
            schema=EvidenceSupportVerdict,
        )