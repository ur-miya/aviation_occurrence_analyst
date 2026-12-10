import argparse
import json

from pathlib import Path

from aviation_eval.config import JudgeConfig

from aviation_eval.validate_judge import (
    validate_sufficiency_judge,
)


def main():

    parser = argparse.ArgumentParser(
        description=(
            "Validate the aviation LLM judge"
        )
    )

    parser.add_argument(
        "--mode",
        choices=[
            "narrative_only",
            "reference_context",
            "full_reference_context",
        ],
        default="narrative_only",
        help="Evidence available to the sufficiency judge",
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/judge"),
    )

    parser.add_argument(
        "--model",
        type=str,
        default=None,
    )

    args = parser.parse_args()

    if args.limit is not None and args.limit < 1:
        parser.error(
            "--limit must be positive"
        )

    config = JudgeConfig(
        output_dir=args.output_dir
    )

    if args.model:
        config.model = args.model

    print("=" * 60)
    print("AVIATION LLM JUDGE VALIDATION")
    print("=" * 60)

    print(f"Model: {config.model}")
    print(f"Mode: {args.mode}")
    print(f"Golden set: {config.golden_path}")
    print(f"Output: {config.output_dir}")
    print()

    metrics = validate_sufficiency_judge(
        config=config,
        mode=args.mode,
        limit=args.limit,
    )

    print()
    print("=" * 60)
    print("VALIDATION RESULTS")
    print("=" * 60)

    print(
        json.dumps(
            metrics,
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()