"""Guardrails for live medical search and evidence-grounded output."""

from __future__ import annotations

from datetime import datetime
from typing import Any


def validate_medical_search_input(query: str, year_filter: int | None, mesh_term: str | None) -> None:
    """Validate search inputs before calling PubMed."""
    normalized_query = query.strip()
    if len(normalized_query) < 3:
        raise ValueError("Medical query must be at least 3 characters long.")
    if len(normalized_query) > 300:
        raise ValueError("Medical query is too long. Keep it under 300 characters.")

    current_year = datetime.utcnow().year + 1
    if year_filter is not None and (year_filter < 1900 or year_filter > current_year):
        raise ValueError(f"Publication year filter must be between 1900 and {current_year}.")

    if mesh_term and len(mesh_term.strip()) > 100:
        raise ValueError("MeSH term is too long. Keep it under 100 characters.")


def build_grounded_citations(papers: list[dict[str, Any]]) -> list[str]:
    """Create citations only from retrieved papers."""
    citations: list[str] = []
    for paper in papers:
        title = paper.get("title") or "Untitled paper"
        pmid = paper.get("pmid") or "N/A"
        year = paper.get("year") or "N/A"
        citations.append(f"{title} (PMID: {pmid}, {year})")
    return citations


def apply_analysis_guardrails(query: str, papers: list[dict[str, Any]], analysis: dict[str, Any]) -> dict[str, Any]:
    """Constrain analysis output to retrieved evidence and add clear safety notes."""
    grounded_citations = build_grounded_citations(papers)
    summary_agent = dict(analysis.get("summary_agent", {}))
    summary_agent.setdefault("summary", "")
    summary_agent["citations"] = grounded_citations
    summary_agent.setdefault("key_findings", [])
    summary_agent.setdefault("research_trends", [])
    summary_agent["disclaimer"] = (
        "This output is for literature review support only and is not a substitute for clinical judgment."
    )
    analysis["summary_agent"] = summary_agent

    research_agent = dict(analysis.get("research_agent", {}))
    research_agent["cited_pmids"] = [paper.get("pmid") for paper in papers if paper.get("pmid")]
    analysis["research_agent"] = research_agent
    return analysis
