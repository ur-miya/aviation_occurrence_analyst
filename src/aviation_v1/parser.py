import re
from dataclasses import dataclass

@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    report_id: str
    section: str
    page: int | None
    text: str

PAGE = re.compile(r'^\s*Page\s+(\d+)\s+of\s+\d+\b.*$', re.I)
PC = re.compile(r'^The National Transportation Safety Board determines the probable cause\(s\) of this accident to be:\s*(.*)$', re.I)
HEADINGS = {'analysis':'analysis','probable cause':'probable_cause','findings':'findings','factual information':'factual_information','pilot information':'pilot_information','aircraft and owner/operator information':'aircraft_information','meteorological information and flight plan':'weather','wreckage and impact information':'wreckage','airport information':'airport','administrative information':'administrative','history of flight':'history_of_flight','medical and pathological information':'medical','tests and research':'tests'}

def parse_report(report_id, text, chunk_size=500):
    if chunk_size <= 0: raise ValueError('chunk_size must be positive')
    result, buf = [], []
    section, page = 'header', None
    def flush():
        words = ' '.join(buf).split()
        for i in range(0,len(words),chunk_size):
            result.append(Chunk(f'{report_id}:{len(result)}',report_id,section,page,' '.join(words[i:i+chunk_size])))
        buf.clear()
    for line in text.splitlines():
        line = line.strip()
        if not line: continue
        marker = PAGE.match(line)
        if marker:
            flush(); page = int(marker.group(1)); continue
        pc = PC.match(line)
        heading = HEADINGS.get(line.lower().rstrip(':'))
        if pc or heading:
            flush(); section = 'probable_cause' if pc else heading
            if pc and pc.group(1): buf.append(pc.group(1))
        else: buf.append(line)
    flush()
    return result
