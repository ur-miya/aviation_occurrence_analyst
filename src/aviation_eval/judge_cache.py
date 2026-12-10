
import hashlib
import json

from pathlib import Path

from aviation_eval.judge import AviationJudge

from aviation_eval.models import (
    SemanticMatchVerdict,
    EvidenceSupportVerdict,
)

from aviation_eval.prompts import (
    build_semantic_match_prompt,
    build_evidence_support_prompt,
)


class JudgeCache:

    def __init__(self, config, output_dir):

        self.config = config
        self.output_dir = Path(output_dir)

        self.output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.cache_path = (
            self.output_dir / "judge_cache.jsonl"
        )

        self.judge = AviationJudge(
            config=config,
            trace_path=(
                self.output_dir / "judge_traces.jsonl"
            ),
        )

        self.cache = {}

        self.hits = 0
        self.calls = 0
        self.failures = 0

        self._load_cache()

    def _load_cache(self):

        if not self.cache_path.exists():
            return

        with self.cache_path.open(
            "r", encoding="utf-8"
        ) as f:

            for line in f:

                if not line.strip():
                    continue

                try:
                    row = json.loads(line)
                    self.cache[row["key"]] = row["verdict"]

                except (json.JSONDecodeError, KeyError):
                    print(
                        "Warning: ignored invalid cache row"
                    )

        print(
            "Loaded cached judgments:",
            len(self.cache),
        )

    def _make_key(self, task, prompt):

        payload = {
            "task": task,
            "model": self.config.model,
            "base_url": self.config.base_url,
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens,
            "prompt": prompt,
        }

        serialized = json.dumps(
            payload,
            sort_keys=True,
            ensure_ascii=False,
        )

        return hashlib.sha256(
            serialized.encode("utf-8")
        ).hexdigest()

    def _save(self, key, task, verdict):

        row = {
            "key": key,
            "task": task,
            "verdict": verdict.model_dump(),
        }

        with self.cache_path.open(
            "a", encoding="utf-8"
        ) as f:

            f.write(
                json.dumps(
                    row,
                    ensure_ascii=False,
                ) + "\n"
            )

            f.flush()

        self.cache[key] = row["verdict"]

    def _get_or_call(
        self,
        task,
        prompt,
        schema,
        call,
    ):

        key = self._make_key(task, prompt)

        if key in self.cache:

            try:
                verdict = schema.model_validate(
                    self.cache[key]
                )

                self.hits += 1

                return verdict

            except Exception:
                self.cache.pop(key, None)

        self.calls += 1

        try:
            verdict = call(key)

        except Exception as exc:

            self.failures += 1

            print(
                f"[JUDGE FAILURE] {task}: {exc}"
            )

            return None

        self._save(key, task, verdict)

        if self.calls % 10 == 0:

            print(
                f"Judge calls: {self.calls} | "
                f"Cache hits: {self.hits} | "
                f"Failures: {self.failures}",
                flush=True,
            )

        return verdict

    def semantic_match(
        self,
        report_id,
        reference_factor,
        predicted_factor,
    ):

        prompt = build_semantic_match_prompt(
            report_id,
            reference_factor,
            predicted_factor,
        )

        return self._get_or_call(
            task="semantic_match",
            prompt=prompt,
            schema=SemanticMatchVerdict,
            call=lambda key:
                self.judge.judge_semantic_match(
                    item_id=key,
                    report_id=report_id,
                    reference_factor=reference_factor,
                    predicted_factor=predicted_factor,
                ),
        )

    def evidence_support(
        self,
        report_id,
        factor,
        evidence,
    ):

        prompt = build_evidence_support_prompt(
            report_id,
            factor,
            evidence,
        )

        return self._get_or_call(
            task="evidence_support",
            prompt=prompt,
            schema=EvidenceSupportVerdict,
            call=lambda key:
                self.judge.judge_evidence_support(
                    item_id=key,
                    report_id=report_id,
                    factor=factor,
                    evidence=evidence,
                ),
        )

    def statistics(self):

        return {
            "new_judge_calls": self.calls,
            "cache_hits": self.hits,
            "failed_calls": self.failures,
            "cached_verdicts": len(self.cache),
        }
