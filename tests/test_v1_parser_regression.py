
import pytest

from aviation_v1.parser import parse_report

@pytest.mark.parametrize(
    "event_type",
    ["accident", "incident", "occurrence"]
)
def test_probable_cause_event_types(event_type):

    text = f"""
Page 1 of 2
Analysis
The aircraft experienced a loss of engine power.
Probable Cause and Findings
The National Transportation Safety Board determines the probable cause(s) of this {event_type} to be:
Fuel contamination caused the loss of engine power.
Findings
Aircraft Fuel - Fluid condition
"""

    chunks = parse_report("TEST001", text)

    pc = [
        c for c in chunks
        if c.section == "probable_cause"
    ]

    assert len(pc) == 1
    assert pc[0].page == 1

    assert pc[0].text == (
        "Fuel contamination caused the loss "
        "of engine power."
    )


def test_multiline_probable_cause():

    text = """
Page 1 of 2
Analysis
The aircraft experienced an engine malfunction.
Page 2 of 2
Probable Cause and Findings
The National Transportation Safety Board determines the probable cause(s) of this occurrence to
be:
Contaminated fuel caused the engine malfunction.
Findings
Aircraft Fuel - Fluid condition
"""

    chunks = parse_report("TEST002", text)

    pc = [
        c for c in chunks
        if c.section == "probable_cause"
    ]

    assert len(pc) == 1
    assert pc[0].page == 2

    assert pc[0].text == (
        "Contaminated fuel caused the engine malfunction."
    )


def test_combined_heading_not_in_analysis():

    text = """
Page 1 of 1
Analysis
The pilot reported a loss of engine power.
Probable Cause and Findings
The National Transportation Safety Board determines the probable cause(s) of this accident to be:
Fuel contamination.
Findings
Aircraft Fuel - Fluid condition
"""

    chunks = parse_report("TEST003", text)

    analysis = [
        c for c in chunks
        if c.section == "analysis"
    ]

    assert len(analysis) == 1

    assert analysis[0].text == (
        "The pilot reported a loss of engine power."
    )

    assert "Probable Cause and Findings" not in (
        analysis[0].text
    )


def test_probable_cause_across_page_boundary():

    text = """
Page 1 of 2
Analysis
The aircraft experienced a mechanical failure.
Probable Cause and Findings
The National Transportation Safety Board determines the probable cause(s) of this accident to be:
Page 2 of 2
Failure of an engine component.
Findings
Aircraft Engine - Failure
"""

    chunks = parse_report("TEST004", text)

    pc = [
        c for c in chunks
        if c.section == "probable_cause"
    ]

    assert len(pc) == 1
    assert pc[0].page == 2
    assert pc[0].text == "Failure of an engine component."


def test_additional_section_headings():

    text = """
Page 1 of 1
Pilot Information
Certificate: Commercial
Co-pilot Information
Certificate: Airline transport
Preventing Similar Accidents
Safety information for operators.
Additional Information
Additional investigation details.
Administrative Information
Investigation completed.
"""

    chunks = parse_report("TEST005", text)

    sections = {
        c.section: c.text
        for c in chunks
    }

    assert sections["pilot_information"] == (
        "Certificate: Commercial"
    )

    assert sections["copilot_information"] == (
        "Certificate: Airline transport"
    )

    assert sections["safety_information"] == (
        "Safety information for operators."
    )

    assert sections["additional_information"] == (
        "Additional investigation details."
    )

    assert sections["administrative"] == (
        "Investigation completed."
    )


def test_chunk_size_and_page_preservation():

    text = """
Page 1 of 2
Analysis
one two three four five six seven
Page 2 of 2
eight nine ten eleven
"""

    chunks = parse_report(
        "TEST006",
        text,
        chunk_size=3
    )

    assert len(chunks) == 5

    assert all(
        len(c.text.split()) <= 3
        for c in chunks
    )

    assert [c.page for c in chunks] == [
        1, 1, 1, 2, 2
    ]

    reconstructed = " ".join(
        c.text for c in chunks
    )

    assert reconstructed == (
        "one two three four five six seven "
        "eight nine ten eleven"
    )

    assert len({
        c.chunk_id for c in chunks
    }) == len(chunks)


def test_invalid_chunk_size():

    with pytest.raises(ValueError):
        parse_report(
            "TEST007",
            "Analysis\nExample text.",
            chunk_size=0
        )
