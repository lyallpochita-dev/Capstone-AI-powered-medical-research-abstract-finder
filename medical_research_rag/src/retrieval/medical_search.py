"""Live PubMed retrieval with caching, embeddings, and FAISS ranking."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from src.agents.clinical_agent import run_clinical_agent
from src.agents.methodology_agent import run_methodology_agent
from src.agents.research_agent import run_research_agent
from src.agents.summary_agent import run_summary_agent
from src.cache.query_cache import QueryCache
from src.config.settings import settings
from src.guardrails.medical import apply_analysis_guardrails, validate_medical_search_input
from src.ingestion.chunking import combine_title_and_abstract
from src.observability.langsmith_utils import traceable_if_available
from src.pubmed.pubmed_client import PubMedClient
from src.vectorstore.faiss_store import FaissStore


def _query_key(query: str, year_filter: int | None, mesh_term: str | None) -> str:
    raw = f"{query.strip().lower()}|{year_filter or ''}|{(mesh_term or '').strip().lower()}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _matches_filters(record: dict[str, Any], year_filter: int | None, mesh_term: str | None) -> bool:
    if year_filter and (record.get("year") is None or int(record["year"]) < year_filter):
        return False
    if mesh_term:
        mesh_lower = mesh_term.lower()
        haystack = [term.lower() for term in record.get("mesh_terms", [])]
        if mesh_lower not in haystack and not any(mesh_lower in term for term in haystack):
            return False
    return True


def _format_results(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    formatted: list[dict[str, Any]] = []
    for record in records:
        formatted.append(
            {
                "title": record.get("title", ""),
                "abstract": record.get("abstract", ""),
                "year": record.get("year"),
                "journal": record.get("journal", ""),
                "pmid": record.get("pmid", ""),
                "pubmed_link": f"https://pubmed.ncbi.nlm.nih.gov/{record.get('pmid')}",
            }
        )
    return formatted


def _keyword_score(record: dict[str, Any], query: str, mesh_term: str | None) -> float:
    query_tokens = {token.lower() for token in query.split() if len(token) > 2}
    text = " ".join(
        [
            str(record.get("title", "")),
            str(record.get("abstract", "")),
            str(record.get("journal", "")),
            " ".join(record.get("mesh_terms", [])),
        ]
    ).lower()
    token_hits = sum(1 for token in query_tokens if token in text)
    score = float(token_hits)
    if mesh_term:
        mesh_lower = mesh_term.lower()
        mesh_terms = [term.lower() for term in record.get("mesh_terms", [])]
        if mesh_lower in mesh_terms or any(mesh_lower in term for term in mesh_terms):
            score += 5.0
    return score


def _hybrid_rank(records: list[dict[str, Any]], query: str, mesh_term: str | None, top_k: int) -> list[dict[str, Any]]:
    for record in records:
        semantic_score = float(record.get("score", 0.0))
        keyword_score = _keyword_score(record, query, mesh_term)
        record["hybrid_score"] = semantic_score + (0.15 * keyword_score)
    ranked = sorted(records, key=lambda item: item.get("hybrid_score", 0.0), reverse=True)
    return ranked[:top_k]


def _store_paths(query: str, year_filter: int | None, mesh_term: str | None) -> tuple[Path, Path]:
    query_hash = _query_key(query, year_filter, mesh_term)
    base_dir = settings.root_dir / settings.pubmed_vector_dir
    base_dir.mkdir(parents=True, exist_ok=True)
    return (
        base_dir / f"{query_hash}.index",
        base_dir / f"{query_hash}_metadata.json",
    )


def _empty_analysis(query: str) -> dict[str, Any]:
    return {
        "summary_agent": {
            "summary": "No PubMed papers matched the current query and filters.",
            "key_findings": [],
            "research_trends": [],
            "citations": [],
        },
        "research_agent": {
            "focus": query,
            "evidence_strength": "No matching evidence retrieved",
            "notable_gaps": ["No PubMed papers matched the current query and filters."],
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
            "practice_considerations": "Adjust the query or relax filters to retrieve supporting papers.",
        },
    }


def _run_agent_analysis(query: str, papers: list[dict[str, Any]]) -> dict[str, Any]:
    try:
        return {
            "summary_agent": run_summary_agent(
                query, papers, model_name=settings.openai_model, api_key=settings.openai_api_key
            ),
            "research_agent": run_research_agent(
                query, papers, model_name=settings.openai_model, api_key=settings.openai_api_key
            ),
            "methodology_agent": run_methodology_agent(
                query, papers, model_name=settings.openai_model, api_key=settings.openai_api_key
            ),
            "clinical_agent": run_clinical_agent(
                query, papers, model_name=settings.openai_model, api_key=settings.openai_api_key
            ),
        }
    except Exception as exc:
        fallback = _empty_analysis(query)
        fallback["summary_agent"]["summary"] = (
            "PubMed papers were retrieved, but LLM agent analysis failed. "
            f"Reason: {exc}"
        )
        fallback["summary_agent"]["citations"] = [
            f"{paper.get('title')} (PMID: {paper.get('pmid')})" for paper in papers
        ]
        return fallback


def _load_or_build_query_store(
    query: str,
    year_filter: int | None,
    mesh_term: str | None,
    embedder,
    retmax: int,
) -> FaissStore:
    index_path, metadata_path = _store_paths(query, year_filter, mesh_term)
    if index_path.exists() and metadata_path.exists():
        return FaissStore.load(index_path, metadata_path)

    client = PubMedClient(
        tool=settings.ncbi_tool,
        email=settings.ncbi_email,
        api_key=settings.ncbi_api_key,
    )
    pmids = client.search_pmids(
        query,
        year_filter=year_filter,
        mesh_term=mesh_term,
        retmax=retmax,
    )
    if not pmids:
        raise ValueError("No PubMed papers matched the current query and filters.")

    records = client.fetch_details(pmids)
    filtered_records = [record for record in records if _matches_filters(record, year_filter, mesh_term)]
    if not filtered_records:
        raise ValueError("PubMed returned records, but none matched the requested filters after parsing.")

    texts = [combine_title_and_abstract(record) for record in filtered_records]
    embeddings = embedder.embed_texts_batched(texts, batch_size=32, show_progress_bar=False)
    store = FaissStore(dimension=embeddings.shape[1])
    store.add(embeddings, filtered_records)
    store.save(index_path=index_path, metadata_path=metadata_path)
    return store


@traceable_if_available(name="medical_search", run_type="chain")
def run_medical_search(
    query: str,
    embedder,
    year_filter: int | None = None,
    mesh_term: str | None = None,
    top_k: int = 5,
    retmax: int = 100,
    cache_path: Path | None = None,
) -> dict[str, Any]:
    """Search PubMed, cache the results, rank semantically, and return top papers."""
    validate_medical_search_input(query, year_filter=year_filter, mesh_term=mesh_term)
    cache = QueryCache(cache_path or settings.resolve_path(settings.pubmed_cache_path))
    cached_results = cache.get(query, year_filter, mesh_term)
    if cached_results is not None:
        if isinstance(cached_results, list):
            return {"papers": cached_results, "analysis": _empty_analysis(query), "cached": True}
        return {**cached_results, "cached": True}

    store = _load_or_build_query_store(
        query=query,
        year_filter=year_filter,
        mesh_term=mesh_term,
        embedder=embedder,
        retmax=retmax or settings.pubmed_retmax,
    )
    query_embedding = embedder.embed_query(query)
    ranked_records = store.search(query_embedding, top_k=max(top_k * 5, 25))
    ranked_records = _hybrid_rank(ranked_records, query=query, mesh_term=mesh_term, top_k=top_k)
    papers = _format_results(ranked_records)
    analysis = _run_agent_analysis(query, papers)
    analysis = apply_analysis_guardrails(query, papers, analysis)
    payload = {"papers": papers, "analysis": analysis}
    cache.set(query, year_filter, mesh_term, payload)
    return {**payload, "cached": False}
