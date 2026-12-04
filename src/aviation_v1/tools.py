from dataclasses import asdict
class ReportTools:
    """Read-only search and lookup; invalid arguments raise ValueError, missing ID raises KeyError."""
    def __init__(self,index,chunks,reports):
        self.index,self.chunks,self.reports=index,chunks,reports
    def search_reports(self,query: str,exclude_report_id: str,top_k: int=5) -> list[dict]:
        if not query.strip() or not 1<=top_k<=100: raise ValueError('Invalid query or top_k')
        best={}
        for c,s in zip(self.chunks,self.index.score(query)):
            if c.report_id==exclude_report_id or s<=0: continue
            if c.report_id not in best or s>best[c.report_id]['score']:
                best[c.report_id]={'report_id':c.report_id,'score':float(s),'chunk_id':c.chunk_id}
        return sorted(best.values(),key=lambda x:(-x['score'],x['report_id']))[:top_k]
    def lookup_report(self,report_id: str) -> list[dict]:
        if report_id not in self.reports: raise KeyError(report_id)
        return [asdict(c) for c in self.reports[report_id] if c.section in ('probable_cause','findings','analysis')]
