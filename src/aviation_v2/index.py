import pandas as pd
from aviation_b0.bm25 import BM25Index
from aviation_v1.index import load_verified_corpus
from aviation_v1.parser import parse_report

def build_index(config):
    """Build section-aware BM25 index + extract metadata for filtering."""

    df, corpus_stats = load_verified_corpus(config)
    
    report_metadata = {}
    for row in df.itertuples():
        report_metadata[row.NtsbNo] = {
            "phase": getattr(row, "BroadPhaseofFlight", "Unknown") or "Unknown",
            "category": getattr(row, "AirCraftCategory", "Unknown") or "Unknown"
        }
    
    print("[V2] Parsing report sections and pages...")
    reports = {}
    for i, row in enumerate(df.itertuples(), start=1):
        reports[row.NtsbNo] = parse_report(row.NtsbNo, row.rep_text, config.chunk_size)
        if i % 1000 == 0 or i == len(df):
            print(f"[V2] Parsed {i}/{len(df)} reports")

    chunks = [chunk for report_id in sorted(reports) for chunk in reports[report_id]]
    if not chunks:
        raise ValueError("Structural parser produced no chunks.")
    
    print(f"[V2] Structural chunks: {len(chunks)}")
    print("[V2] Building BM25 index...")
    index = BM25Index.build([chunk.text for chunk in chunks], config.bm25_k1, config.bm25_b)

    reports_with_pc = sum(any(c.section == "probable_cause" for c in r_chunks) for r_chunks in reports.values())
    reports_with_findings = sum(any(c.section == "findings" for c in r_chunks) for r_chunks in reports.values())
    chunks_with_page = sum(c.page is not None for c in chunks)
    empty_reports = sum(not r_chunks for r_chunks in reports.values())

    stats = {
        **corpus_stats,
        "reports": len(reports),
        "chunks": len(chunks),
        "reports_with_pc": reports_with_pc,
        "reports_with_findings": reports_with_findings,
        "chunks_with_page": chunks_with_page,
        "empty_parsed_reports": empty_reports,
        "probable_cause_coverage": (reports_with_pc / len(reports)),
        "findings_coverage": (reports_with_findings / len(reports)),
        "page_metadata_coverage": (chunks_with_page / len(chunks)) if chunks else 0
    }

    print("[V2] BM25 index ready.")
    return index, chunks, reports, report_metadata, stats