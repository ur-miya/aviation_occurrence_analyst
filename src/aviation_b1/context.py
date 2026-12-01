"""Extract PC + Findings from rep_text and format retrieval context."""

from __future__ import annotations

import re


_PC_RE = re.compile(
    r'The National Transportation Safety Board determines the probable cause\(s\) '
    r'of this accident to be:\s*\n(.*?)(?=\nPage \d+ of \d+|\nFindings)',
    re.DOTALL,
)
_FINDINGS_RE = re.compile(
    r'\nFindings\s*\n(.*?)(?=\nPage \d+ of \d+|\nFactual Information|\nPilot Information)',
    re.DOTALL,
)


def extract_probable_cause(rep_text: str) -> str:
    m = _PC_RE.search(rep_text)
    return m.group(1).strip() if m else ""


def extract_findings(rep_text: str) -> str:
    m = _FINDINGS_RE.search(rep_text)
    return m.group(1).strip() if m else ""


def format_context(context_entries: list[dict]) -> str:
    """Serialize retrieved cases into prompt context."""
    lines: list[str] = []
    for i, entry in enumerate(context_entries, start=1):
        lines.append(f"### Similar Report {i}: {entry['report_id']}")
        lines.append(f"Probable Cause: {entry['probable_cause']}")
        lines.append(f"Findings:\n{entry['findings']}")
        lines.append("")
    return "\n".join(lines).strip()