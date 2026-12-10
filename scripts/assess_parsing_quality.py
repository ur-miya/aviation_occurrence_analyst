
"""Automatic quality assessment of the final structural report parser."""

import argparse
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from aviation_v1.config import V1Config
from aviation_v1.index import load_verified_corpus
from aviation_v1.parser import parse_report


# Reference rules for inspecting the original extracted report text.
# These do not import the production parser's regular expressions.

PAGE_PATTERN = re.compile(
    r"^\s*Page\s+(\d+)\s+of\s+\d+\b.*$",
    re.IGNORECASE,
)

PC_INTRO_PATTERN = re.compile(
    r"The\s+National\s+Transportation\s+Safety\s+Board\s+"
    r"determines\s+the\s+probable\s+cause(?:\(s\)|s)?\s+"
    r"of\s+this\s+(?:accident|incident|occurrence)\s+"
    r"to\s+be\s*:",
    re.IGNORECASE,
)

REFERENCE_HEADINGS = {
    "analysis": "analysis",
    "probable cause": "probable_cause",
    "probable cause and findings": "probable_cause",
    "findings": "findings",
    "factual information": "factual_information",
    "pilot information": "pilot_information",
    "co-pilot information": "copilot_information",
    "copilot information": "copilot_information",
    "aircraft and owner/operator information":
        "aircraft_information",
    "meteorological information and flight plan":
        "weather",
    "wreckage and impact information": "wreckage",
    "airport information": "airport",
    "administrative information": "administrative",
    "history of flight": "history_of_flight",
    "medical and pathological information": "medical",
    "tests and research": "tests",
    "preventing similar accidents": "safety_information",
    "additional information": "additional_information",
}


def normalize(text):
    """Normalize whitespace without changing substantive text."""
    return " ".join(text.split())


def normalize_heading(text):
    return text.strip().lower().rstrip(":").strip()


def safe_ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def split_source_pages(text):
    """Extract source pages using the explicit page markers."""

    pages = defaultdict(list)
    current_page = None

    for line in text.splitlines():
        line = line.strip()

        if not line:
            continue

        marker = PAGE_PATTERN.match(line)

        if marker:
            current_page = int(marker.group(1))
        else:
            pages[current_page].append(line)

    return dict(pages)


def source_body_text(lines):
    """
    Remove expected structural markup from source text.

    Page markers have already been removed.
    Section headings and standard probable-cause introductions
    are intentionally excluded from parsed body text.
    """

    body_lines = [
        line
        for line in lines
        if normalize_heading(line) not in REFERENCE_HEADINGS
    ]

    body = normalize(" ".join(body_lines))
    body = PC_INTRO_PATTERN.sub("", body)

    return normalize(body)


def reference_sections(text):
    """
    Detect explicitly marked source sections.

    This is a rule-based reference, not a human-annotated
    semantic ground truth.
    """

    sections = set()

    for line in text.splitlines():
        heading = normalize_heading(line)

        if heading in REFERENCE_HEADINGS:
            sections.add(REFERENCE_HEADINGS[heading])

    # Search normalized source pages to support wrapped introductions
    # without joining text across page boundaries.
    for lines in split_source_pages(text).values():
        page_text = normalize(" ".join(lines))

        if PC_INTRO_PATTERN.search(page_text):
            sections.add("probable_cause")

    return sections


def assess_report(report_id, raw_text, chunks, chunk_size):
    """Evaluate one report and return metrics and error details."""

    errors = []

    def add_error(error_type, **details):
        errors.append({
            "report_id": report_id,
            "error_type": error_type,
            **details,
        })

    source_pages = split_source_pages(raw_text)

    normalized_pages = {
        page: normalize(" ".join(lines))
        for page, lines in source_pages.items()
    }

    normalized_source = normalize(raw_text)

    expected_sections = reference_sections(raw_text)
    actual_sections = {chunk.section for chunk in chunks}

    parsed_by_page = defaultdict(list)
    chunk_ids = set()

    counters = Counter()

    if not chunks:
        add_error("empty_parsed_report")

    # Check important source section detection.
    for section in ("probable_cause", "findings"):
        expected = section in expected_sections
        detected = section in actual_sections

        if expected != detected:
            add_error(
                "section_detection_mismatch",
                section=section,
                expected=expected,
                detected=detected,
            )

    # Check individual chunks.
    for chunk in chunks:
        counters["chunks"] += 1

        chunk_text = normalize(chunk.text)
        words = chunk_text.split()

        parsed_by_page[chunk.page].append(chunk_text)

        if chunk_text:
            counters["nonempty_chunks"] += 1
        else:
            add_error("empty_chunk", chunk_id=chunk.chunk_id)

        if chunk.page is not None:
            counters["chunks_with_page"] += 1
        else:
            add_error(
                "missing_page_metadata",
                chunk_id=chunk.chunk_id,
            )

        # Check that the passage exists in the complete source.
        if chunk_text and chunk_text in normalized_source:
            counters["authentic_chunks"] += 1
        else:
            add_error(
                "nonverbatim_chunk",
                chunk_id=chunk.chunk_id,
                text=chunk_text[:250],
            )

        # Check the assigned source page, not merely the presence
        # of a page number.
        page_text = normalized_pages.get(chunk.page, "")

        if (
            chunk.page is not None
            and chunk_text
            and chunk_text in page_text
        ):
            counters["correct_page_chunks"] += 1
        else:
            add_error(
                "incorrect_or_missing_page",
                chunk_id=chunk.chunk_id,
                page=chunk.page,
                text=chunk_text[:250],
            )

        if 0 < len(words) <= chunk_size:
            counters["size_compliant_chunks"] += 1
        else:
            add_error(
                "invalid_chunk_size",
                chunk_id=chunk.chunk_id,
                word_count=len(words),
            )

        if chunk.report_id == report_id:
            counters["correct_report_id_chunks"] += 1
        else:
            add_error(
                "incorrect_report_id",
                chunk_id=chunk.chunk_id,
                actual_report_id=chunk.report_id,
            )

        if chunk.chunk_id not in chunk_ids:
            counters["unique_chunk_ids"] += 1
        else:
            add_error(
                "duplicate_chunk_id",
                chunk_id=chunk.chunk_id,
            )

        chunk_ids.add(chunk.chunk_id)

    # Compare ordered body text page by page.
    # Unlike substring checks, this can detect omitted, duplicated
    # or reordered text.
    for page in set(source_pages) | set(parsed_by_page):
        expected_body = source_body_text(
            source_pages.get(page, [])
        )

        actual_body = normalize(
            " ".join(parsed_by_page.get(page, []))
        )

        if not expected_body and not actual_body:
            continue

        counters["body_pages_checked"] += 1

        expected_words = expected_body.split()
        actual_words = actual_body.split()

        counters["source_body_words"] += len(expected_words)
        counters["parsed_body_words"] += len(actual_words)

        if expected_body == actual_body:
            counters["body_pages_preserved"] += 1
        else:
            # Find the first difference for easy inspection.
            first_difference = 0

            while (
                first_difference < len(expected_words)
                and first_difference < len(actual_words)
                and expected_words[first_difference]
                == actual_words[first_difference]
            ):
                first_difference += 1

            add_error(
                "body_text_mismatch",
                page=page,
                expected_word_count=len(expected_words),
                actual_word_count=len(actual_words),
                first_difference_word=first_difference,
                expected_excerpt=" ".join(
                    expected_words[
                        max(0, first_difference - 5):
                        first_difference + 15
                    ]
                ),
                actual_excerpt=" ".join(
                    actual_words[
                        max(0, first_difference - 5):
                        first_difference + 15
                    ]
                ),
            )

    # Check whether explicit source headings are retained
    # as standalone text inside chunks.
    # This is a conservative structural check, not a full
    # semantic section-boundary assessment.
    for page, lines in source_pages.items():
        expected_body = source_body_text(lines)

        actual_body = normalize(
            " ".join(parsed_by_page.get(page, []))
        )

        if expected_body == actual_body:
            continue

        for line in lines:
            heading = normalize_heading(line)

            if heading not in REFERENCE_HEADINGS:
                continue

            heading_text = normalize(line)

            if (
                heading_text in actual_body
                and heading_text not in expected_body
            ):
                add_error(
                    "possible_retained_heading",
                    page=page,
                    heading=line,
                )

    pc_expected = "probable_cause" in expected_sections
    pc_detected = "probable_cause" in actual_sections

    findings_expected = "findings" in expected_sections
    findings_detected = "findings" in actual_sections

    row = {
        "report_id": report_id,
        "report_parsed": int(bool(chunks)),
        "chunk_count": counters["chunks"],
        "pc_expected": int(pc_expected),
        "pc_detected": int(pc_detected),
        "pc_detection_correct": int(
            pc_expected == pc_detected
        ),
        "findings_expected": int(findings_expected),
        "findings_detected": int(findings_detected),
        "findings_detection_correct": int(
            findings_expected == findings_detected
        ),
        "nonempty_chunks": counters["nonempty_chunks"],
        "chunks_with_page": counters["chunks_with_page"],
        "authentic_chunks": counters["authentic_chunks"],
        "correct_page_chunks": counters["correct_page_chunks"],
        "size_compliant_chunks":
            counters["size_compliant_chunks"],
        "correct_report_id_chunks":
            counters["correct_report_id_chunks"],
        "unique_chunk_ids": counters["unique_chunk_ids"],
        "body_pages_checked": counters["body_pages_checked"],
        "body_pages_preserved":
            counters["body_pages_preserved"],
        "source_body_words": counters["source_body_words"],
        "parsed_body_words": counters["parsed_body_words"],
        "possible_retained_headings": sum(
            error["error_type"] == "possible_retained_heading"
            for error in errors
        ),
        "error_count": len(errors),
        "all_checks_passed": int(not errors),
    }

    return row, errors


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate the final structural parser."
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/parsing_quality"),
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional report limit for a quick smoke test.",
    )

    args = parser.parse_args()

    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")

    if args.output_dir.exists():
        raise FileExistsError(
            f"Output directory already exists: {args.output_dir}"
        )

    config = V1Config()

    print("Loading verified corpus...")

    df, corpus_stats = load_verified_corpus(config)

    df = df.sort_values("NtsbNo")

    if args.limit is not None:
        df = df.head(args.limit)

    args.output_dir.mkdir(parents=True)

    rows = []
    all_errors = []

    total_reports = len(df)

    if total_reports == 0:
        raise ValueError("No reports available for assessment")

    for i, report in enumerate(
        df.itertuples(index=False),
        start=1,
    ):
        report_id = report.NtsbNo
        raw_text = report.rep_text

        chunks = parse_report(
            report_id,
            raw_text,
            config.chunk_size,
        )

        row, errors = assess_report(
            report_id,
            raw_text,
            chunks,
            config.chunk_size,
        )

        rows.append(row)
        all_errors.extend(errors)

        if i % 1000 == 0 or i == total_reports:
            print(f"Assessed {i}/{total_reports} reports")

    def total(field):
        return sum(row[field] for row in rows)

    total_chunks = total("chunk_count")
    total_pages = total("body_pages_checked")

    pc_source_count = total("pc_expected")
    findings_source_count = total("findings_expected")

    pc_true_positive = sum(
        row["pc_expected"] and row["pc_detected"]
        for row in rows
    )

    findings_true_positive = sum(
        row["findings_expected"] and row["findings_detected"]
        for row in rows
    )

    parser_path = Path(
        "src/aviation_v1/parser.py"
    )

    metrics = {
        "assessment_type":
            "automatic_rule_based_final_parser_assessment",

        "reports_assessed": total_reports,
        "full_corpus": args.limit is None,
        "chunk_size_words": config.chunk_size,

        "total_chunks": total_chunks,

        "report_coverage": safe_ratio(
            total("report_parsed"),
            total_reports,
        ),

        "empty_parsed_reports":
            total_reports - total("report_parsed"),

        "probable_cause_source_reports": pc_source_count,

        "probable_cause_detected_reports":
            total("pc_detected"),

        "probable_cause_coverage": safe_ratio(
            total("pc_detected"),
            total_reports,
        ),

        "probable_cause_detection_accuracy": safe_ratio(
            total("pc_detection_correct"),
            total_reports,
        ),

        "probable_cause_detection_recall": safe_ratio(
            pc_true_positive,
            pc_source_count,
        ),

        "findings_source_reports": findings_source_count,

        "findings_detected_reports":
            total("findings_detected"),

        "findings_coverage": safe_ratio(
            total("findings_detected"),
            total_reports,
        ),

        "findings_detection_accuracy": safe_ratio(
            total("findings_detection_correct"),
            total_reports,
        ),

        "findings_detection_recall": safe_ratio(
            findings_true_positive,
            findings_source_count,
        ),

        "page_metadata_coverage": safe_ratio(
            total("chunks_with_page"),
            total_chunks,
        ),

        "page_attribution_accuracy": safe_ratio(
            total("correct_page_chunks"),
            total_chunks,
        ),

        "chunk_authenticity": safe_ratio(
            total("authentic_chunks"),
            total_chunks,
        ),

        "empty_chunks":
            total_chunks - total("nonempty_chunks"),

        "chunk_size_compliance": safe_ratio(
            total("size_compliant_chunks"),
            total_chunks,
        ),

        "report_id_accuracy": safe_ratio(
            total("correct_report_id_chunks"),
            total_chunks,
        ),

        "within_report_chunk_id_uniqueness": safe_ratio(
            total("unique_chunk_ids"),
            total_chunks,
        ),

        "body_pages_checked": total_pages,

        "body_pages_preserved":
            total("body_pages_preserved"),

        "body_text_preservation_rate": safe_ratio(
            total("body_pages_preserved"),
            total_pages,
        ),

        "source_body_words": total("source_body_words"),

        "parsed_body_words": total("parsed_body_words"),

        "possible_retained_headings":
            total("possible_retained_headings"),

        "reports_with_all_checks_passed":
            total("all_checks_passed"),

        "all_checks_pass_rate": safe_ratio(
            total("all_checks_passed"),
            total_reports,
        ),

        "reports_with_errors":
            total_reports - total("all_checks_passed"),

        "error_counts": dict(
            Counter(
                error["error_type"]
                for error in all_errors
            )
        ),

        "filtered_content_sha256":
            corpus_stats["filtered_content_sha256"],

        "parser_sha256": hashlib.sha256(
            parser_path.read_bytes()
        ).hexdigest(),

        "limitations": [
            "Reference checks use extracted report text, "
            "not original PDF page images.",

            "Section detection uses rule-based source markers, "
            "not independent human annotations.",

            "Body preservation excludes recognized structural "
            "headings and standard probable-cause introductions.",

            "Page attribution uses normalized substring matching; "
            "repeated text may occur on multiple pages.",

            "Retained-heading checks are heuristic and do not "
            "establish complete semantic section correctness.",

            "No LLM or manual annotations are used.",
        ],
    }

    # Per-report metrics.
    with (
        args.output_dir / "per_report.csv"
    ).open(
        "w",
        encoding="utf-8-sig",
        newline="",
    ) as handle:

        writer = csv.DictWriter(
            handle,
            fieldnames=list(rows[0]),
        )

        writer.writeheader()
        writer.writerows(rows)

    # Aggregate metrics.
    (args.output_dir / "metrics.json").write_text(
        json.dumps(
            metrics,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    # Detailed errors for inspection.
    (args.output_dir / "errors.json").write_text(
        json.dumps(
            all_errors,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print("\n========== Parsing Quality ==========")

    print(json.dumps(metrics, indent=2))

    print("\nArtifacts saved to:", args.output_dir)


if __name__ == "__main__":
    main()
