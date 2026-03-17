"""Simple Streamlit UI for querying medical abstracts."""

from __future__ import annotations

import requests
import streamlit as st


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
st.caption("Semantic PubMed abstract retrieval with lightweight RAG summarization.")

api_url = st.sidebar.text_input("FastAPI URL", value="http://127.0.0.1:8000/query")
medical_api_url = st.sidebar.text_input(
    "Medical Search API URL", value="http://127.0.0.1:8000/medical-search"
)
local_tab, medical_tab = st.tabs(["Dataset Search", "Medical Research Search"])

with local_tab:
    st.caption("Search the locally indexed dataset and generate a synthesized summary.")
    st.info(
        "This local dataset may not contain reliable year or MeSH metadata. Leave filters empty unless you have enriched metadata."
    )
    question = st.text_input("Research question", value="Latest treatments for early-stage pancreatic cancer")
    year_filter_text = st.text_input("Publication year >=", value="", placeholder="Optional")
    mesh_filter = st.text_input("MeSH term / disease filter", value="", placeholder="Optional")

    if st.button("Search Dataset", type="primary"):
        payload = {
            "question": question,
            "year_filter": int(year_filter_text) if year_filter_text.strip() else None,
            "mesh_filter": mesh_filter or None,
        }
        try:
            with st.spinner("Querying backend and summarizing results..."):
                response = requests.post(api_url, json=payload, timeout=600)
                response.raise_for_status()
                result = response.json()
        except requests.exceptions.ReadTimeout:
            st.error(
                "The backend timed out. On the first run, build the FAISS index first with "
                "`python scripts/build_index.py`, then retry."
            )
            st.stop()
        except requests.exceptions.RequestException as exc:
            st.error(f"Request failed: {exc}")
            st.stop()

        summary = result.get("summary", {})
        st.subheader("Summary")
        st.write(summary.get("summary", ""))
        render_bullet_section("Key Findings", summary.get("key_findings", []))
        render_bullet_section("Research Trends", summary.get("research_trends", []))
        render_bullet_section("Citations", summary.get("citations", []))
        render_bullet_section("Notes", summary.get("notes", []))

        st.subheader("Retrieved Papers")
        papers = result.get("retrieved_papers", [])
        if not papers:
            st.warning("No papers were retrieved for this query.")
        for paper in papers:
            with st.container(border=True):
                st.markdown(f"### {paper.get('title')}")
                st.caption(
                    f"PMID: {paper.get('pmid') or 'N/A'} | "
                    f"Year: {paper.get('year') or 'N/A'} | "
                    f"Topic: {paper.get('source_topic') or 'N/A'}"
                )
                st.write(paper.get("abstract", ""))
                if paper.get("keywords"):
                    st.write("Keywords:", ", ".join(paper.get("keywords", [])))
                if paper.get("source_link"):
                    st.write("Source:", paper.get("source_link"))

with medical_tab:
    st.caption("Live PubMed retrieval with semantic ranking, cache reuse, and agent analysis.")
    col1, col2 = st.columns([2, 1])
    with col1:
        medical_query = st.text_input(
            "Medical research question",
            value="Latest treatments for early-stage pancreatic cancer",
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
            detail = ""
            try:
                detail = exc.response.json().get("detail", "")
            except Exception:
                detail = exc.response.text if exc.response is not None else ""
            st.error(f"Medical search failed: {detail or exc}")
            st.stop()
        except requests.exceptions.RequestException as exc:
            st.error(f"Medical search failed: {exc}")
            st.stop()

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
