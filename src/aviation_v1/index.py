
"""V1 corpus verification and structural BM25 indexing."""

import csv
import hashlib
import json

import pandas as pd

from aviation_b0.bm25 import BM25Index
from aviation_b0.corpus import compute_file_sha256

from .parser import parse_report


def load_verified_corpus(config):
    """Load, filter and verify the frozen NTSB corpus."""

    corpus_path = config.corpus_path
    manifest_path = config.frozen_manifest_path

    if not corpus_path.exists():
        raise FileNotFoundError(
            f"Corpus not found: {corpus_path}"
        )

    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Manifest not found: {manifest_path}"
        )

    # -----------------------------------------
    # 1. Verify raw corpus integrity
    # -----------------------------------------

    digest = compute_file_sha256(corpus_path)

    if digest != config.corpus_sha256:
        raise ValueError(
            "Raw corpus SHA256 mismatch.\n"
            f"Expected: {config.corpus_sha256}\n"
            f"Actual:   {digest}"
        )

    print("[V1] Raw corpus SHA256 verified.")

    # -----------------------------------------
    # 2. Load original report text
    # -----------------------------------------

    with corpus_path.open(
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as handle:
        header = handle.readline()

    dialect = csv.Sniffer().sniff(
        header,
        delimiters=",;"
    )

    df = pd.read_csv(
        corpus_path,
        sep=dialect.delimiter,
        encoding="utf-8-sig",
        low_memory=False
    )

    required_columns = {
        "NtsbNo",
        "rep_text",
        "Mode",
        "ReportStatus",
        "MostRecentReportType",
        "AirCraftCategory"
    }

    missing_columns = required_columns - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"Missing corpus columns: {missing_columns}"
        )

    df["NtsbNo"] = (
        df["NtsbNo"]
        .fillna("")
        .astype(str)
        .str.strip()
    )

    # Preserve original text, including trailing newlines.
    df["rep_text"] = (
        df["rep_text"]
        .fillna("")
        .astype(str)
    )

    raw_rows = len(df)

    print(f"[V1] Raw CSV rows: {raw_rows}")

    # Match B0's initial eligibility check without
    # modifying the original report text.
    df = df[
        (df["NtsbNo"] != "") &
        (df["rep_text"].str.strip() != "")
    ].copy()

    eligible_rows = len(df)

    if eligible_rows != config.expected_raw_rows:
        raise ValueError(
            f"Expected {config.expected_raw_rows} eligible "
            f"raw reports, found {eligible_rows}"
        )

    # -----------------------------------------
    # 3. Apply documented corpus filters
    # -----------------------------------------

    short_text = (
        df["rep_text"].str.strip().str.len()
        < config.min_report_chars
    )

    multiple_categories = (
        df["AirCraftCategory"]
        .str.contains(",", na=False)
    )

    filtered = df[
        (df["Mode"] == "Aviation") &
        (df["ReportStatus"] == "Completed") &
        (df["MostRecentReportType"] == "Final") &
        (~short_text) &
        (~multiple_categories)
    ].copy()

    print(f"[V1] Filtered reports: {len(filtered)}")

    if len(filtered) != config.expected_rows:
        raise ValueError(
            f"Expected {config.expected_rows} filtered "
            f"reports, found {len(filtered)}"
        )

    if filtered["NtsbNo"].duplicated().any():
        raise ValueError(
            "Duplicate report IDs in filtered corpus."
        )

    # -----------------------------------------
    # 4. Verify frozen manifest
    # -----------------------------------------

    manifest = pd.read_csv(
        manifest_path,
        encoding="utf-8-sig"
    )

    required_manifest_columns = {
        "NtsbNo",
        "rep_text_length"
    }

    if not required_manifest_columns.issubset(
        manifest.columns
    ):
        raise ValueError(
            "Manifest is missing required columns."
        )

    manifest["NtsbNo"] = (
        manifest["NtsbNo"]
        .fillna("")
        .astype(str)
        .str.strip()
    )

    if len(manifest) != config.expected_rows:
        raise ValueError(
            "Unexpected manifest row count."
        )

    if manifest["NtsbNo"].duplicated().any():
        raise ValueError(
            "Duplicate report IDs in manifest."
        )

    filtered_ids = set(filtered["NtsbNo"])
    manifest_ids = set(manifest["NtsbNo"])

    missing_ids = manifest_ids - filtered_ids
    unexpected_ids = filtered_ids - manifest_ids

    if missing_ids or unexpected_ids:
        raise ValueError(
            "Corpus does not match frozen manifest.\n"
            f"Missing IDs: {len(missing_ids)}\n"
            f"Unexpected IDs: {len(unexpected_ids)}"
        )

    print("[V1] All manifest report IDs verified.")

    # -----------------------------------------
    # 5. Verify original text lengths
    # -----------------------------------------

    filtered["actual_text_length"] = (
        filtered["rep_text"].str.len()
    )

    comparison = filtered[
        ["NtsbNo", "actual_text_length"]
    ].merge(
        manifest[["NtsbNo", "rep_text_length"]],
        on="NtsbNo",
        validate="one_to_one"
    )

    length_mismatches = int(
        (
            comparison["actual_text_length"]
            != comparison["rep_text_length"]
        ).sum()
    )

    if length_mismatches:
        raise ValueError(
            f"Manifest text length mismatches: "
            f"{length_mismatches}"
        )

    print("[V1] All report text lengths verified.")

    # Deterministic report ordering
    filtered = filtered.sort_values(
        "NtsbNo",
        kind="mergesort"
    ).reset_index(drop=True)

    # -----------------------------------------
    # 6. Fingerprint filtered report content
    # -----------------------------------------

    hasher = hashlib.sha256()

    for row in filtered.itertuples():
        record = json.dumps(
            [row.NtsbNo, row.rep_text],
            ensure_ascii=False,
            separators=(",", ":")
        )

        hasher.update(record.encode("utf-8"))
        hasher.update(b"\n")

    filtered_digest = hasher.hexdigest()

    # -----------------------------------------
    # 7. Corpus verification statistics
    # -----------------------------------------

    corpus_stats = {
        "raw_csv_rows": int(raw_rows),
        "eligible_raw_reports": int(eligible_rows),
        "filtered_reports": int(len(filtered)),
        "excluded_reports": int(
            eligible_rows - len(filtered)
        ),
        "short_reports": int(short_text.sum()),
        "multiple_category_reports": int(
            multiple_categories.sum()
        ),
        "overlapping_exclusions": int(
            (short_text & multiple_categories).sum()
        ),
        "corpus_sha256": digest,
        "documented_corpus_sha256": (
            config.documented_corpus_sha256
        ),
        "documented_hash_match": (
            digest == config.documented_corpus_sha256
        ),
        "filtered_content_sha256": filtered_digest,
        "manifest_sha256": compute_file_sha256(
            manifest_path
        ),
        "manifest_id_match": True,
        "manifest_text_length_mismatches": (
            length_mismatches
        ),
        "original_text_preserved": True,
        "aircraft_category_distribution": {
            str(category): int(count)
            for category, count in filtered[
                "AirCraftCategory"
            ].value_counts().items()
        }
    }

    print("[V1] Corpus verification PASSED.")

    return filtered, corpus_stats


def build_index(config):
    """Build section-aware BM25 index."""

    # -----------------------------------------
    # 1. Load verified corpus
    # -----------------------------------------

    df, corpus_stats = load_verified_corpus(config)

    # -----------------------------------------
    # 2. Structural report parsing
    # -----------------------------------------

    print("[V1] Parsing report sections and pages...")

    reports = {}

    for i, row in enumerate(df.itertuples(), start=1):

        reports[row.NtsbNo] = parse_report(
            row.NtsbNo,
            row.rep_text,
            config.chunk_size
        )

        if i % 1000 == 0 or i == len(df):
            print(
                f"[V1] Parsed {i}/{len(df)} reports"
            )

    # -----------------------------------------
    # 3. Collect structural chunks
    # -----------------------------------------

    chunks = [
        chunk
        for report_id in sorted(reports)
        for chunk in reports[report_id]
    ]

    if not chunks:
        raise ValueError(
            "Structural parser produced no chunks."
        )

    print(f"[V1] Structural chunks: {len(chunks)}")

    # -----------------------------------------
    # 4. Build BM25 index
    # -----------------------------------------

    print("[V1] Building BM25 index...")

    index = BM25Index.build(
        [chunk.text for chunk in chunks],
        config.bm25_k1,
        config.bm25_b
    )

    # -----------------------------------------
    # 5. Parsing quality statistics
    # -----------------------------------------

    reports_with_pc = sum(
        any(
            chunk.section == "probable_cause"
            for chunk in report_chunks
        )
        for report_chunks in reports.values()
    )

    reports_with_findings = sum(
        any(
            chunk.section == "findings"
            for chunk in report_chunks
        )
        for report_chunks in reports.values()
    )

    chunks_with_page = sum(
        chunk.page is not None
        for chunk in chunks
    )

    empty_reports = sum(
        not report_chunks
        for report_chunks in reports.values()
    )

    stats = {
        **corpus_stats,
        "reports": len(reports),
        "chunks": len(chunks),
        "reports_with_pc": reports_with_pc,
        "reports_with_findings": reports_with_findings,
        "chunks_with_page": chunks_with_page,
        "empty_parsed_reports": empty_reports,
        "probable_cause_coverage": (
            reports_with_pc / len(reports)
        ),
        "findings_coverage": (
            reports_with_findings / len(reports)
        ),
        "page_metadata_coverage": (
            chunks_with_page / len(chunks)
        )
    }

    print("[V1] BM25 index ready.")

    return index, chunks, reports, stats
