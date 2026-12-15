import json
import sys
import time
from pathlib import Path
from threading import Lock

import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from aviation_b1.llm import LLMClient
from aviation_b1.config import B1Config
from aviation_b1.run import run_one as run_b1
from aviation_b0.corpus import load_corpus
from aviation_b0.models import GoldenRecord
from aviation_b0.retriever import ReportRetriever
from aviation_b0.run import _build_or_load_index
from aviation_v1.config import V1Config
from aviation_v1.index import build_index as build_v1_index
from aviation_v1.run import run_one as run_v1
from aviation_v1.tools import ReportTools
from aviation_v2.config import V2Config
from aviation_v2.index import build_index
from aviation_v2.run import load_records, run_one
from aviation_v2.tools import HybridReportTools


@st.cache_resource(show_spinner=False)
def load_pipeline(corpus_path: str, index_dir: str):
    config = V2Config(
        corpus_path=Path(corpus_path),
        frozen_manifest_path=ROOT / "data" / "manifest.csv",
        output_dir=Path(index_dir),
    )
    for name in ("faiss.index", "faiss_metadata.json"):
        if not (config.output_dir / name).is_file():
            raise FileNotFoundError(
                f"Missing {config.output_dir / name}. Select a directory with a "
                "previously built V2 index; see the README."
            )

    index, chunks, reports, metadata, stats = build_index(config)
    tools = HybridReportTools(index, chunks, reports, metadata, config)
    if tools.faiss_index.ntotal != len(chunks) or len(tools.faiss_meta) != len(chunks):
        raise ValueError("The FAISS index size does not match the verified corpus.")
    if any(
        entry.get("chunk_id") != chunk.chunk_id
        or entry.get("report_id") != chunk.report_id
        for entry, chunk in zip(tools.faiss_meta, chunks)
    ):
        raise ValueError("The FAISS metadata does not match the verified corpus chunks.")
    if tools.faiss_index.d != tools.embed_model.get_sentence_embedding_dimension():
        raise ValueError("The FAISS index dimension does not match the embedding model.")
    return config, tools, stats, Lock()


@st.cache_resource(show_spinner=False)
def load_baseline(corpus_path: str):
    config = B1Config(corpus_path=Path(corpus_path), index_dir=ROOT / "outputs" / "index")
    config.index_dir.mkdir(parents=True, exist_ok=True)
    index, chunk_report_ids, _, _ = _build_or_load_index(config, write_manifest_file=False)
    return config, ReportRetriever(index, chunk_report_ids), Lock()


@st.cache_resource(show_spinner=False)
def load_baseline_reports(corpus_path: str):
    df = load_corpus(Path(corpus_path))
    return {str(row["NtsbNo"]): row for _, row in df.iterrows()}


@st.cache_resource(show_spinner=False)
def load_v1(corpus_path: str):
    config = V1Config(
        corpus_path=Path(corpus_path),
        frozen_manifest_path=ROOT / "data" / "manifest.csv",
    )
    index, chunks, reports, _ = build_v1_index(config)
    return config, ReportTools(index, chunks, reports), Lock()


def analyze(system, record, corpus_path, index_dir):
    if system in ("B0", "B1"):
        config, retriever, lock = load_baseline(corpus_path)
        if system == "B0":
            start = time.perf_counter()
            with lock:
                retrieval = retriever.retrieve(record["input"]["narrative"], record["id"], config.top_k)
            return {
                "id": record["id"],
                "retrieved": retrieval.retrieved,
                "scores": retrieval.scores,
                "latency_ms": (time.perf_counter() - start) * 1000,
            }
        reports = load_baseline_reports(corpus_path)
        query = GoldenRecord.model_validate({**record, "reference": {}})
        llm = LLMClient(config.llm_base_url, config.llm_model, config.llm_api_key(), config.llm_timeout_s)
        start = time.perf_counter()
        with lock:
            prediction = run_b1(query, config, retriever, reports, llm).model_dump()
        prediction["latency_ms"] = (time.perf_counter() - start) * 1000
        return prediction

    if system == "V1":
        config, tools, lock = load_v1(corpus_path)
        run_query = run_v1
    elif system == "V2":
        config, tools, _, lock = load_pipeline(corpus_path, index_dir)
        run_query = run_one
    else:
        raise ValueError(f"Unknown system: {system}")
    llm = LLMClient(config.llm_base_url, config.llm_model, config.llm_api_key(), config.llm_timeout_s)
    with lock:
        prediction, _ = run_query(record, config, tools, llm)
    if prediction.get("error"):
        raise RuntimeError(f"{prediction['error_type']}: {prediction['error']}")
    if prediction["response"] is None or not prediction["final_schema_valid"]:
        raise RuntimeError("Inference did not produce a valid structured response.")
    return prediction


def load_example():
    records = load_records(ROOT / "data" / "golden_set_final.jsonl")
    record = next((item for item in records if item["id"] == "ERA18TA144"), None)
    if record is None:
        raise ValueError("The example record ERA18TA144 is missing from the golden set.")
    st.session_state["query_id"] = record["id"]
    st.session_state["narrative"] = record["input"]["narrative"]
    metadata = record["input"].get("metadata", {})
    for key in ("aircraft_category", "phase", "weather", "aircraft_make_model", "event_date"):
        st.session_state[key] = str(metadata.get(key) or "")
    st.session_state.pop("results", None)


st.set_page_config(page_title="Aviation Occurrence Analyst", page_icon="✈", layout="wide")
st.title("Aviation Occurrence Analyst")
st.caption("Compare historical occurrence analysis systems")
st.info(
    "For preliminary human review only. Historical factors are not conclusions about "
    "the current occurrence. This system does not provide operational safety advice."
)

default_index = ROOT / "outputs" / "demo_video_take1"
if not (default_index / "faiss.index").is_file():
    default_index = ROOT / "outputs" / "v2"

with st.sidebar:
    st.header("Configuration")
    corpus = st.text_input("Corpus CSV", str(ROOT / "data" / "final_reports_2016-23_cons_2024-12-24.csv"))
    index_dir = st.text_input("Existing V2 index directory", str(default_index))
    st.caption("First analysis loads the corpus and models. Subsequent analyses reuse them.")
    st.caption("The model endpoint and token are configured in the environment or local .env file.")

if st.button("Load example occurrence"):
    try:
        load_example()
    except (OSError, ValueError, KeyError) as error:
        st.error(f"Could not load example: {error}")

with st.form("occurrence"):
    st.subheader("Occurrence")
    systems = st.multiselect(
        "Systems to run",
        ["B0", "B1", "V1", "V2"],
        default=["V2"],
        help="B0 retrieves reports; B1 generates free text; V1 and V2 verify structured citations.",
    )
    narrative = st.text_area("Occurrence narrative", key="narrative", height=200)
    st.caption("Enter only information appropriate to send to the configured model endpoint.")
    columns = st.columns(2)
    with columns[0]:
        query_id = st.text_input("Current report ID, if known", key="query_id")
        category = st.text_input("Aircraft category code (e.g. AIR, GYRO)", key="aircraft_category")
        phase = st.text_input("Phase of flight", key="phase")
    with columns[1]:
        weather = st.text_input("Weather conditions", key="weather")
        aircraft = st.text_input("Aircraft make and model", key="aircraft_make_model")
        event_date = st.text_input("Event date (YYYY-MM-DD)", key="event_date")
    st.caption("Provide the current report ID when available so it is excluded from historical results.")
    submitted = st.form_submit_button("Analyze occurrence", type="primary")

if submitted:
    st.session_state.pop("results", None)
    if not narrative.strip():
        st.error("Enter an occurrence narrative before running the analysis.")
    elif not systems:
        st.error("Select at least one system.")
    else:
        metadata = {
            key: value.strip()
            for key, value in {
                "aircraft_category": category,
                "phase": phase,
                "weather": weather,
                "aircraft_make_model": aircraft,
                "event_date": event_date,
            }.items()
            if value.strip()
        }
        record = {"id": query_id.strip().upper(), "input": {"narrative": narrative.strip(), "metadata": metadata}}
        if not record["id"]:
            st.warning("No current report ID supplied: self-retrieval cannot be prevented.")
        results = {}
        for system in systems:
            try:
                with st.spinner(f"Loading {system} resources and analyzing..."):
                    results[system] = {"prediction": analyze(
                        system, record, str(Path(corpus).expanduser().resolve()),
                        str(Path(index_dir).expanduser().resolve()),
                    )}
            except Exception as error:
                results[system] = {"error": f"{type(error).__name__}: {error}"}
        st.session_state["results"] = results


def render_result(system, prediction):
    st.caption({
        "B0": "Fixed-size BM25 retrieval only; no generated analysis or citations.",
        "B1": "BM25 and free-text LLM baseline; generated factors and citations are not verified.",
        "V1": "Structural BM25 with structured generation and citation verification.",
        "V2": "Hybrid retrieval and reranking with structured generation and citation verification.",
    }[system])
    if system in ("B0", "B1"):
        st.metric("Query time", f"{prediction['latency_ms'] / 1000:.1f} s")
        st.caption("Query time excludes initial corpus and model loading.")
        st.subheader("Retrieved candidates")
        st.write([
            {"report_id": report_id, "score": score}
            for report_id, score in zip(prediction["retrieved"], prediction["scores"])
        ])
        if system == "B1":
            st.warning("B1 text and quotations are not deterministically verified. Do not treat generated recommendations as operational advice.")
            st.subheader("Free-text analysis")
            st.text(prediction["free_text_analysis"])
            with st.expander("Extracted factors (unverified)"):
                st.caption("Extraction is best-effort; parsing warnings appear in the terminal.")
                st.json(prediction["extracted_factors"])
        st.download_button(
            "Download result JSON",
            data=json.dumps(prediction, ensure_ascii=False, indent=2),
            file_name=f"{system.lower()}_analysis.json",
            mime="application/json",
            key=f"download_{system}",
        )
        return

    response = prediction["response"]
    citations = prediction["citation_stats"]
    st.divider()
    st.subheader("Analysis")
    metrics = st.columns(4)
    metrics[0].metric("Retrieved reports", len(prediction["retrieved"]))
    metrics[1].metric("Verified citations", f"{citations['valid']} / {citations['total']}")
    metrics[2].metric("Uncertainty", response["uncertainty"].capitalize())
    metrics[3].metric("Query time", f"{prediction['latency_ms'] / 1000:.1f} s")
    st.caption("Query time excludes initial corpus and model loading.")
    if response["refusal"]:
        st.warning("The system refused to provide a historical comparison.")
    if prediction["guardrail_triggered"]:
        st.warning("Citation guardrails were triggered; invalid factors were removed.")
    st.write(response["occurrence_summary"])
    st.markdown("**Uncertainty rationale**")
    st.write(response["uncertainty_rationale"])
    st.write(f"Evidence insufficiency: {response['insufficient_evidence_status']}")
    if response["insufficient_evidence_reason"]:
        st.write(response["insufficient_evidence_reason"])
    st.caption("A verified quotation exists in the source; verification does not prove that the interpretation is correct.")

    st.subheader("Historical comparisons")
    if not response["similar_cases"]:
        st.write("No historical comparisons were returned.")
    for case in response["similar_cases"]:
        with st.expander(case["report_id"], expanded=True):
            st.write(case["similarity_reason"])
            for factor in case["contributing_factors"]:
                citation = factor["evidence_citation"]
                st.markdown("**Documented historical factor**")
                st.write(factor["factor"])
                st.caption(
                    f"Source: {factor['source']} · Page: {citation['page']} · "
                    f"Chunk: {citation['chunk_id']}"
                )
                st.code(citation["passage"], language=None)

    with st.expander("Retrieved candidates and verification"):
        st.write([
            {"report_id": report_id, "score": score}
            for report_id, score in zip(prediction["retrieved"], prediction["scores"])
        ])
        st.json(citations)
        st.write(f"Final schema valid: {prediction['final_schema_valid']}")
        st.write(f"LLM calls: {prediction['llm_calls']}")
    export = {key: value for key, value in prediction.items() if key != "raw_response"}
    st.download_button(
        "Download result JSON",
        data=json.dumps(export, ensure_ascii=False, indent=2),
        file_name=f"{system.lower()}_analysis.json",
        mime="application/json",
        key=f"download_{system}",
    )


if "results" in st.session_state:
    st.divider()
    results = st.session_state["results"]
    tabs = st.tabs(list(results))
    for tab, (system, result) in zip(tabs, results.items()):
        with tab:
            if "error" in result:
                st.error(f"{system} failed: {result['error']}")
            else:
                render_result(system, result["prediction"])
