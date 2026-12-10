
import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    report_id: str
    section: str
    page: int | None
    text: str


PAGE = re.compile(
    r"^\s*Page\s+(\d+)\s+of\s+\d+\b.*$",
    re.I
)

# Supports accident, incident and occurrence reports.
# Also supports probable cause and probable cause(s).
PC = re.compile(
    r"^The National Transportation Safety Board "
    r"determines the probable cause(?:\(s\)|s)? "
    r"of this (?:accident|incident|occurrence) "
    r"to be:\s*(.*)$",
    re.I
)

PC_START = re.compile(
    r"^The National Transportation Safety Board "
    r"determines the probable cause",
    re.I
)

HEADINGS = {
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
    "additional information": "additional_information"
}


def parse_report(report_id, text, chunk_size=500):

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    result = []
    buf = []

    section = "header"
    page = None

    def flush():
        words = " ".join(buf).split()

        for i in range(0, len(words), chunk_size):
            result.append(
                Chunk(
                    chunk_id=f"{report_id}:{len(result)}",
                    report_id=report_id,
                    section=section,
                    page=page,
                    text=" ".join(
                        words[i:i + chunk_size]
                    )
                )
            )

        buf.clear()

    lines = [
        line.strip()
        for line in text.splitlines()
        if line.strip()
    ]

    i = 0

    while i < len(lines):

        line = lines[i]

        # 1. Page boundary
        marker = PAGE.match(line)

        if marker:
            flush()
            page = int(marker.group(1))
            i += 1
            continue

        # 2. Probable cause introductory sentence
        pc = PC.match(line)
        consumed = 1

        # Handle introductions wrapped across lines.
        if not pc and PC_START.match(line):

            candidate = line

            for offset in range(1, 3):

                if i + offset >= len(lines):
                    break

                next_line = lines[i + offset]

                # Never merge across a page boundary
                # or another recognized section.
                if PAGE.match(next_line):
                    break

                if next_line.lower().rstrip(":") in HEADINGS:
                    break

                candidate += " " + next_line

                pc = PC.match(candidate)

                if pc:
                    consumed = offset + 1
                    break

        if pc:
            flush()
            section = "probable_cause"

            if pc.group(1):
                buf.append(pc.group(1))

            i += consumed
            continue

        # 3. Structural section heading
        heading = HEADINGS.get(
            line.lower().rstrip(":")
        )

        if heading:
            flush()
            section = heading
            i += 1
            continue

        # 4. Preserve substantive report text
        buf.append(line)
        i += 1

    flush()

    return result
