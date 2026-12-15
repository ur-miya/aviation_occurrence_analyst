import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from streamlit.testing.v1 import AppTest

from aviation_b0.models import GoldenRecord
from aviation_b0.retriever import RetrievedResult
from aviation_b1.config import B1Config
from aviation_b1.llm import LLMResponse
from aviation_b1.run import run_one as run_b1
from aviation_v1.config import V1Config
from aviation_v1.run import run_one as run_v1
from aviation_v2.config import V2Config
from aviation_v2.run import run_one


class FakeTools:
    def search_reports(self, narrative, metadata, exclude_report_id, top_k):
        assert exclude_report_id == "CURRENT"
        return [{"report_id": "HISTORICAL", "score": 1.0}]

    def lookup_report(self, report_id):
        return [{
            "report_id": report_id,
            "chunk_id": "HISTORICAL:1",
            "section": "probable_cause",
            "page": 1,
            "text": "Verified source passage.",
        }]


class FakeLLM:
    def __init__(self, passage):
        self.passage = passage

    def chat(self, *args, **kwargs):
        response = {
            "occurrence_summary": "An occurrence.",
            "similar_cases": [{
                "report_id": "HISTORICAL",
                "similarity_reason": "Similar event.",
                "contributing_factors": [{
                    "factor": "A historical factor",
                    "source": "probable_cause",
                    "evidence_citation": {
                        "passage": self.passage,
                        "page": 1,
                        "chunk_id": "HISTORICAL:1",
                    },
                }],
            }],
            "safety_recommendations": [],
            "refusal": False,
            "uncertainty": "medium",
            "uncertainty_rationale": "The events differ.",
            "insufficient_evidence_status": "none",
            "insufficient_evidence_reason": None,
        }
        return LLMResponse(json.dumps(response), 1.0, 10, 5, "test-model")


@pytest.mark.parametrize(
    ("passage", "valid", "refusal"),
    [("Verified source passage.", 1, False), ("Invented passage.", 0, True)],
)
def test_single_query_preserves_citation_guardrail(passage, valid, refusal):
    record = {"id": "CURRENT", "input": {"narrative": "An incident.", "metadata": {}}}
    prediction, trace = run_one(record, V2Config(), FakeTools(), FakeLLM(passage))

    assert prediction["citation_stats"]["valid"] == valid
    assert prediction["response"]["refusal"] is refusal
    assert prediction["final_schema_valid"] is True
    assert trace["tool_calls"][0]["excluded_report_id"] == "CURRENT"


def test_single_query_rejects_self_retrieval():
    class SelfRetrieval(FakeTools):
        def search_reports(self, narrative, metadata, exclude_report_id, top_k):
            return [{"report_id": exclude_report_id, "score": 1.0}]

    record = {"id": "CURRENT", "input": {"narrative": "An incident.", "metadata": {}}}
    with pytest.raises(ValueError, match="Self-retrieval"):
        run_one(record, V2Config(), SelfRetrieval(), FakeLLM("Verified source passage."))


def test_v1_single_query_preserves_citation_guardrail():
    class V1Tools(FakeTools):
        def search_reports(self, narrative, exclude_report_id, top_k):
            return super().search_reports(narrative, {}, exclude_report_id, top_k)

    record = {"id": "CURRENT", "input": {"narrative": "An incident.", "metadata": {}}}
    prediction, trace = run_v1(record, V1Config(), V1Tools(), FakeLLM("Invented passage."))
    assert prediction["citation_stats"]["invalid"] == 1
    assert prediction["response"]["refusal"] is True
    assert trace["tool_calls"][0]["excluded_report_id"] == "CURRENT"


def test_b1_single_query_runs_analysis_and_extraction():
    class Retriever:
        def retrieve(self, query_text, query_id, top_k):
            assert query_id == "CURRENT"
            return RetrievedResult(["HISTORICAL"], [2.0])

    class B1LLM:
        def __init__(self):
            self.prompts = []

        def chat(self, prompt, **kwargs):
            self.prompts.append(prompt)
            text = "Free-text comparison" if len(self.prompts) == 1 else '[{"factor":"control","attributed_to":"HISTORICAL","evidence_quote":"quote"}]'
            return LLMResponse(text, 1.0, 10, 5, "test-model")

    record = GoldenRecord.model_validate({
        "id": "CURRENT", "input": {"narrative": "An incident."}, "reference": {},
    })
    llm = B1LLM()
    result = run_b1(record, B1Config(), Retriever(), {"HISTORICAL": {"rep_text": "text"}}, llm).model_dump()
    assert result["retrieved"] == ["HISTORICAL"]
    assert result["free_text_analysis"] == "Free-text comparison"
    assert result["extracted_factors"][0]["attributed_to"] == "HISTORICAL"
    assert len(llm.prompts) == 2


def test_interface_runs_inference_and_shows_verified_citations(monkeypatch, tmp_path):
    chunk = SimpleNamespace(chunk_id="HISTORICAL:1", report_id="HISTORICAL")
    (tmp_path / "faiss.index").touch()
    (tmp_path / "faiss_metadata.json").touch()

    class FakeHybridTools(FakeTools):
        def __init__(self, *args):
            self.faiss_index = SimpleNamespace(ntotal=1, d=3)
            self.faiss_meta = [{"chunk_id": chunk.chunk_id, "report_id": chunk.report_id}]
            self.embed_model = SimpleNamespace(get_sentence_embedding_dimension=lambda: 3)

        def search_reports(self, narrative, metadata, exclude_report_id, top_k):
            assert exclude_report_id == "ERA18TA144"
            return [{"report_id": "HISTORICAL", "score": 1.0}]

    monkeypatch.setattr("aviation_v2.index.build_index", lambda config: (None, [chunk], {}, {}, {}))
    monkeypatch.setattr("aviation_v2.tools.HybridReportTools", FakeHybridTools)
    monkeypatch.setattr("aviation_b1.llm.LLMClient", lambda *args: FakeLLM("Verified source passage."))
    monkeypatch.setattr(V2Config, "llm_api_key", lambda self: "test-token")

    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=30).run()
    assert not app.exception
    app.button[0].click().run()
    assert app.text_input(key="query_id").value == "ERA18TA144"
    app.text_input[1].set_value(str(tmp_path))
    app.button[1].click().run()

    assert not app.exception
    assert not app.error
    assert any(metric.label == "Verified citations" and metric.value == "1 / 1" for metric in app.metric)
    assert any("Verified source passage." in code.value for code in app.code)


def test_interface_compares_baselines_and_structured_systems(monkeypatch, tmp_path):
    import pandas as pd

    chunk = SimpleNamespace(chunk_id="HISTORICAL:1", report_id="HISTORICAL")
    (tmp_path / "faiss.index").touch()
    (tmp_path / "faiss_metadata.json").touch()

    class Retriever:
        def __init__(self, *args):
            pass

        def retrieve(self, query_text, query_id, top_k):
            assert query_id == "ERA18TA144"
            return RetrievedResult(["HISTORICAL"], [2.0])

    class StructuredTools(FakeTools):
        def __init__(self, *args):
            self.faiss_index = SimpleNamespace(ntotal=1, d=3)
            self.faiss_meta = [{"chunk_id": chunk.chunk_id, "report_id": chunk.report_id}]
            self.embed_model = SimpleNamespace(get_sentence_embedding_dimension=lambda: 3)

        def search_reports(self, narrative, *args):
            assert "ERA18TA144" in args
            return [{"report_id": "HISTORICAL", "score": 1.0}]

    class Model:
        def __init__(self, *args):
            self.structured = FakeLLM("Verified source passage.")

        def chat(self, prompt, **kwargs):
            if prompt.startswith("You are an aviation safety analyst assistant."):
                return LLMResponse("Unverified free-text comparison", 1, 10, 5, "test-model")
            if prompt.startswith("The ANALYSIS below"):
                return LLMResponse("[]", 1, 10, 5, "test-model")
            return self.structured.chat(prompt, **kwargs)

    monkeypatch.setattr("aviation_b0.run._build_or_load_index", lambda *args, **kwargs: (None, [], set(), {}))
    monkeypatch.setattr("aviation_b0.retriever.ReportRetriever", Retriever)
    monkeypatch.setattr("aviation_b0.corpus.load_corpus", lambda path: pd.DataFrame([{"NtsbNo": "HISTORICAL", "rep_text": "text"}]))
    monkeypatch.setattr("aviation_v1.index.build_index", lambda config: (None, [chunk], {}, {}))
    monkeypatch.setattr("aviation_v1.tools.ReportTools", StructuredTools)
    monkeypatch.setattr("aviation_v2.index.build_index", lambda config: (None, [chunk], {}, {}, {}))
    monkeypatch.setattr("aviation_v2.tools.HybridReportTools", StructuredTools)
    monkeypatch.setattr("aviation_b1.llm.LLMClient", Model)
    monkeypatch.setattr(B1Config, "llm_api_key", lambda self: "test-token")

    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=30).run()
    app.button[0].click().run()
    app.text_input[1].set_value(str(tmp_path))
    app.multiselect[0].set_value(["B0", "B1", "V1", "V2"])
    app.button[1].click().run(timeout=60)

    assert not app.exception
    assert not app.error
    assert [tab.label for tab in app.tabs] == ["B0", "B1", "V1", "V2"]
    assert any("Unverified free-text comparison" in element.value for element in app.text)
    assert sum(metric.label == "Verified citations" and metric.value == "1 / 1" for metric in app.metric) == 2
