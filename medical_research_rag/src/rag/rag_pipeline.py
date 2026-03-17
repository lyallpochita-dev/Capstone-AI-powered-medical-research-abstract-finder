"""Core RAG pipeline and OpenAI summarization helpers."""

from __future__ import annotations

from typing import Any

from src.agents.clinical_agent import run_clinical_agent
from src.agents.methodology_agent import run_methodology_agent
from src.agents.research_agent import run_research_agent
from src.agents.summary_agent import run_summary_agent
from src.retrieval.hybrid_search import hybrid_search


def build_citations(papers: list[dict[str, Any]]) -> list[str]:
    return [f"{paper.get('title')} (PMID: {paper.get('pmid')}, {paper.get('year')})" for paper in papers]


def run_rag_pipeline(
    question: str,
    embedder,
    store,
    top_k: int,
    model_name: str,
    api_key: str,
    year_filter: int | None = None,
    mesh_filter: str | None = None,
) -> dict[str, Any]:
    """Run retrieval, summarization, and lightweight agent analysis."""
    papers = hybrid_search(
        question,
        embedder=embedder,
        store=store,
        top_k=top_k,
        year_filter=year_filter,
        mesh_filter=mesh_filter,
    )

    if not papers:
        return {
            "retrieved_papers": [],
            "summary": {
                "summary": "No papers matched the current query and filters.",
                "key_findings": [],
                "research_trends": [],
                "citations": [],
                "notes": [
                    "Your current dataset has sparse metadata.",
                    "Try removing year and MeSH filters, or use a query closer to the uploaded corpus topics.",
                ],
            },
            "analysis": {
                "research_agent": {
                    "focus": question,
                    "evidence_strength": "No matching evidence retrieved",
                    "notable_gaps": ["No papers matched the current filters or query."],
                    "cited_pmids": [],
                },
                "methodology_agent": {
                    "methodology_concerns": ["No retrieved studies available for critique."],
                    "study_limitations": ["No evidence set was retrieved."],
                    "evidence_cautions": ["Do not draw conclusions without matching source papers."],
                },
                "clinical_agent": {
                    "clinical_relevance": "Unavailable because no matching studies were retrieved.",
                    "likely_patient_impact": "Unknown",
                    "practice_considerations": "Relax the filters or use a query supported by the dataset.",
                },
            },
        }

    summary = run_summary_agent(question, papers, model_name=model_name, api_key=api_key)
    if "citations" not in summary:
        summary["citations"] = build_citations(papers)

    analysis = {
        "research_agent": run_research_agent(question, papers, model_name=model_name, api_key=api_key),
        "methodology_agent": run_methodology_agent(
            question, papers, model_name=model_name, api_key=api_key
        ),
        "clinical_agent": run_clinical_agent(question, papers, model_name=model_name, api_key=api_key),
    }

    return {
        "retrieved_papers": papers,
        "summary": summary,
        "analysis": analysis,
    }
