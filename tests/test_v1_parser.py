from aviation_v1.parser import parse_report

def test_sections_and_pages():
    cs=parse_report('X','Page 1 of 2\nAnalysis\nText\nPage 2 of 2\nFindings\nPilot judgment')
    assert [(c.section,c.page,c.text) for c in cs]==[('analysis',1,'Text'),('findings',2,'Pilot judgment')]
