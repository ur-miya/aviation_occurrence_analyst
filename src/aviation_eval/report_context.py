import csv
import re
from pathlib import Path


CORPUS_PATH = Path(
    "data/final_reports_2016-23_cons_2024-12-24.csv"
)

PAGE_PATTERN = re.compile(
    r"^\s*Page\s+\d+\s+of\s+\d+\b.*$",
    re.IGNORECASE,
)

ANALYSIS_PATTERN = re.compile(
    r"^\s*Analysis\s*$",
    re.IGNORECASE,
)

END_ANALYSIS_PATTERN = re.compile(
    r"^\s*(?:"
    r"Probable Cause(?:\s+and\s+Findings)?"
    r"|Findings"
    r"|Factual Information"
    r"|The National Transportation Safety Board "
    r"determines the probable cause"
    r")",
    re.IGNORECASE,
)


def extract_analysis(report_text: str) -> str:
    """
    Extract the complete Analysis section from
    an original NTSB report.

    Page markers are excluded.
    """

    lines = report_text.splitlines()

    analysis_lines = []
    inside_analysis = False

    for line in lines:

        line = line.strip()

        if not line:
            continue

        if PAGE_PATTERN.match(line):
            continue

        if ANALYSIS_PATTERN.match(line):
            inside_analysis = True
            continue

        if not inside_analysis:
            continue

        if END_ANALYSIS_PATTERN.match(line):
            break

        analysis_lines.append(line)

    return " ".join(analysis_lines).strip()


class ReportContextLoader:
    """
    Load original investigation evidence for
    independent judge validation.

    Human annotation labels and rationales
    are never included.
    """

    def __init__(
        self,
        corpus_path: Path = CORPUS_PATH,
        report_ids: set[str] | None = None,
    ):

        self.corpus_path = Path(corpus_path)
        self.reports = {}

        csv.field_size_limit(100_000_000)

        with self.corpus_path.open(
            "r",
            encoding="utf-8-sig",
            newline="",
        ) as f:

            reader = csv.DictReader(
                f,
                delimiter=";",
            )

            required = {
                "NtsbNo",
                "rep_text",
                "ProbableCause",
                "Findings",
            }

            missing = required - set(
                reader.fieldnames or []
            )

            if missing:
                raise RuntimeError(
                    f"Missing corpus columns: {missing}"
                )

            for row in reader:

                report_id = row["NtsbNo"].strip()

                if (
                    report_ids is not None
                    and report_id not in report_ids
                ):
                    continue

                if report_id in self.reports:
                    raise RuntimeError(
                        f"Duplicate report: {report_id}"
                    )

                report_text = row["rep_text"] or ""

                self.reports[report_id] = {
                    "analysis": extract_analysis(
                        report_text
                    ),
                    "probable_cause": (
                        row["ProbableCause"] or ""
                    ).strip(),
                    "findings": (
                        row["Findings"] or ""
                    ).strip(),
                }

        if report_ids is not None:

            missing_ids = (
                report_ids - set(self.reports)
            )

            if missing_ids:
                raise RuntimeError(
                    f"Missing reports: {missing_ids}"
                )

    def get_context(self, report_id: str) -> dict:

        if report_id not in self.reports:
            raise KeyError(
                f"Report not found: {report_id}"
            )

        context = self.reports[report_id]

        if not context["analysis"]:
            raise ValueError(
                f"Analysis extraction failed: {report_id}"
            )

        return dict(context)