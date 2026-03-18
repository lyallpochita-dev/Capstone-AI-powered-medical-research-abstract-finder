"""Simple Streamlit UI for querying medical abstracts."""

from __future__ import annotations

import sys
from pathlib import Path

import requests
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def render_bullet_section(title: str, items: list[str]) -> None:
    if not items:
        return
    st.markdown(f"**{title}**")
    for item in items:
        st.write(f"- {item}")


def render_key_value_block(data: dict, preferred_order: list[str]) -> None:
    for key in preferred_order:
        value = data.get(key)
        if value in (None, "", []):
            continue
        label = key.replace("_", " ").title()
        if isinstance(value, list):
            render_bullet_section(label, [str(item) for item in value])
        else:
            st.markdown(f"**{label}**")
            st.write(value)


st.set_page_config(page_title="Medical Research Abstract Finder", layout="wide")
st.title("AI-Powered Medical Research Abstract Finder")
st.caption("Live PubMed retrieval with semantic ranking, cache reuse, and agent analysis.")

medical_api_url = st.sidebar.text_input(
    "Medical Search API URL", value="http://127.0.0.1:8000/medical-search"
)
document_api_url = st.sidebar.text_input(
    "Document Summary API URL", value="http://127.0.0.1:8000/summarize-document"
)
clear_cache_api_url = st.sidebar.text_input(
    "Clear Cache API URL", value="http://127.0.0.1:8000/clear-medical-cache"
)

if st.sidebar.button("Clear Medical Cache"):
    try:
        response = requests.post(clear_cache_api_url, timeout=120)
        response.raise_for_status()
        payload = response.json()
        removed_files = payload.get("removed_files", [])
        st.sidebar.success("Medical cache cleared.")
        if removed_files:
            st.sidebar.caption(f"Removed {len(removed_files)} file(s)")
    except requests.exceptions.HTTPError as exc:
        show_http_error("Cache clear failed", exc)
    except requests.exceptions.RequestException as exc:
        st.sidebar.error(f"Cache clear failed: {exc}")


def show_http_error(prefix: str, exc: requests.exceptions.HTTPError) -> None:
    detail = ""
    try:
        detail = exc.response.json().get("detail", "")
    except Exception:
        detail = exc.response.text if exc.response is not None else ""
    st.error(f"{prefix}: {detail or exc}")


def render_medical_results(result: dict) -> None:
    papers = result.get("papers", [])
    analysis = result.get("analysis", {})

    if result.get("cached"):
        st.caption("Showing cached results")

    summary_tab, agents_tab, papers_tab = st.tabs(["Summary", "Agents", "Top 5 Papers"])

    with summary_tab:
        summary_agent = analysis.get("summary_agent", {})
        st.subheader("Research Summarization Agent")
        st.write(summary_agent.get("summary", ""))
        render_bullet_section("Key Findings", summary_agent.get("key_findings", []))
        render_bullet_section("Research Trends", summary_agent.get("research_trends", []))
        render_bullet_section("Citations", summary_agent.get("citations", []))

    with agents_tab:
        agent_specs = [
            (
                "Research Agent",
                analysis.get("research_agent", {}),
                ["focus", "evidence_strength", "notable_gaps", "cited_pmids"],
            ),
            (
                "Methodology Critic Agent",
                analysis.get("methodology_agent", {}),
                ["methodology_concerns", "study_limitations", "evidence_cautions"],
            ),
            (
                "Clinical Applicability Agent",
                analysis.get("clinical_agent", {}),
                ["clinical_relevance", "likely_patient_impact", "practice_considerations"],
            ),
        ]
        for title, agent_payload, order in agent_specs:
            with st.container(border=True):
                st.markdown(f"### {title}")
                render_key_value_block(agent_payload, order)

    with papers_tab:
        st.subheader("Top 5 PubMed Papers")
        if not papers:
            st.warning("No PubMed papers matched that query and filter combination.")
        for paper in papers[:5]:
            with st.container(border=True):
                st.markdown(f"### {paper.get('title')}")
                st.caption(
                    f"{paper.get('journal') or 'N/A'} | "
                    f"{paper.get('year') or 'N/A'} | "
                    f"PMID: {paper.get('pmid') or 'N/A'}"
                )
                st.write(paper.get("abstract", ""))
                st.markdown(f"[View on PubMed]({paper.get('pubmed_link')})")


main_tab, upload_tab = st.tabs(["Research Search", "Upload Document"])

with main_tab:
    col1, col2 = st.columns([2, 1])
    with col1:
        medical_query = st.text_input(
            "Medical research question",
            value=st.session_state.get(
                "medical_query",
                "Latest treatments for early-stage pancreatic cancer",
            ),
            key="medical_query",
        )
    with col2:
        medical_year_filter = st.text_input(
            "Minimum publication year",
            value="",
            placeholder="Optional",
            key="medical_year_filter",
        )
    medical_mesh_term = st.text_input(
        "MeSH term",
        value="",
        placeholder="Optional",
        key="medical_mesh_term",
    )

    if st.button("Search PubMed", type="primary"):
        payload = {
            "query": medical_query,
            "year_filter": int(medical_year_filter) if medical_year_filter.strip() else None,
            "mesh_term": medical_mesh_term or None,
        }
        try:
            with st.spinner("Searching PubMed, ranking papers, and running agents..."):
                response = requests.post(medical_api_url, json=payload, timeout=600)
                response.raise_for_status()
                result = response.json()
        except requests.exceptions.HTTPError as exc:
            show_http_error("Medical search failed", exc)
            st.stop()
        except requests.exceptions.RequestException as exc:
            st.error(f"Medical search failed: {exc}")
            st.stop()

        render_medical_results(result)

with upload_tab:
    st.caption("Upload a PDF, DOCX, or TXT document and get a simplified summary.")
    uploaded_document = st.file_uploader(
        "Choose a document",
        type=["pdf", "docx", "txt"],
        key="document_uploader",
    )
    if uploaded_document is not None and st.button("Summarize Document", type="primary"):
        try:
            with st.spinner("Extracting and summarizing the document..."):
                files = {
                    "file": (
                        uploaded_document.name,
                        uploaded_document.getvalue(),
                        uploaded_document.type or "application/octet-stream",
                    )
                }
                response = requests.post(document_api_url, files=files, timeout=600)
                response.raise_for_status()
                result = response.json()
        except requests.exceptions.HTTPError as exc:
            show_http_error("Document summarization failed", exc)
            st.stop()
        except requests.exceptions.RequestException as exc:
            st.error(f"Document summarization failed: {exc}")
            st.stop()

        summary = result.get("summary", {})
        st.subheader(result.get("file_name", "Document"))
        st.caption(f"Extracted characters: {result.get('extracted_characters', 0)}")
        st.write(summary.get("summary", ""))
        render_bullet_section("Key Points", summary.get("key_points", []))
        st.markdown("**Plain Language Summary**")
        st.write(summary.get("plain_language_summary", ""))
        if summary.get("clinical_relevance"):
            st.markdown("**Clinical Relevance**")
            st.write(summary.get("clinical_relevance"))
        render_bullet_section("Action Items", summary.get("action_items", []))
