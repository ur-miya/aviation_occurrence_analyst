
import argparse

from pathlib import Path

from aviation_eval.config import JudgeConfig
from aviation_eval.evaluate import run_evaluation


def main():

    parser = argparse.ArgumentParser(
        description=(
            "Common deterministic and LLM-assisted "
            "aviation evaluation"
        )
    )

    parser.add_argument(
        "--systems",
        nargs="+",
        choices=["B0", "B1", "V1", "V2"],
        default=["B0", "B1", "V1", "V2"],
    )

    parser.add_argument(
        "--golden",
        type=Path,
        default=Path(
            "data/golden_set_final.jsonl"
        ),
    )

    parser.add_argument(
        "--corpus",
        type=Path,
        default=Path(
            "data/final_reports_2016-23_cons_2024-12-24.csv"
        ),
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(
            "outputs/common_evaluation"
        ),
    )

    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--query-ids",
        nargs="+",
        default=None,
    )

    parser.add_argument(
        "--estimate-only",
        action="store_true",
    )

    parser.add_argument(
        "--judge",
        action="store_true",
    )

    args = parser.parse_args()

    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")

    if args.judge and args.estimate_only:
        parser.error(
            "--judge and --estimate-only "
            "cannot be combined"
        )

    if args.query_ids and not args.judge:
        parser.error(
            "--query-ids requires --judge"
        )

    config = JudgeConfig()

    config.golden_path = args.golden

    if args.judge:

        from aviation_eval.llm_evaluate import (
            run_llm_evaluation,
        )

        run_llm_evaluation(
            config=config,
            corpus_path=args.corpus,
            output_dir=args.output_dir,
            systems=args.systems,
            query_ids=args.query_ids,
            limit=args.limit,
            cache_dir=args.cache_dir,
        )

    else:

        run_evaluation(
            config=config,
            corpus_path=args.corpus,
            output_dir=args.output_dir,
            systems=args.systems,
            limit=args.limit,
            estimate_only=args.estimate_only,
        )


if __name__ == "__main__":
    main()
