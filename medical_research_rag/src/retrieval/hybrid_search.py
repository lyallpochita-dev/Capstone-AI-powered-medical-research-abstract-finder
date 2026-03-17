"""Semantic search plus lightweight metadata filtering."""

from __future__ import annotations

from typing import Any

from src.retrieval.semantic_search import search_papers


def _matches_year(record: dict[str, Any], year_filter: int | None) -> bool:
    if year_filter is None:
        return True
    return int(record.get("year", 0) or 0) >= year_filter


def _matches_mesh(record: dict[str, Any], mesh_filter: str | None) -> bool:
    if not mesh_filter:
        return True
    mesh_terms = [term.lower() for term in record.get("mesh_terms", [])]
    return mesh_filter.lower() in mesh_terms or any(mesh_filter.lower() in term for term in mesh_terms)


def hybrid_search(
    query: str,
    embedder,
    store,
    top_k: int = 10,
    year_filter: int | None = None,
    mesh_filter: str | None = None,
) -> list[dict[str, Any]]:
    """Retrieve papers semantically, then apply metadata filters."""
    candidates = search_papers(query, embedder=embedder, store=store, top_k=max(top_k * 3, 20))
    filtered = [
        record
        for record in candidates
        if _matches_year(record, year_filter) and _matches_mesh(record, mesh_filter)
    ]
    return filtered[:top_k]
