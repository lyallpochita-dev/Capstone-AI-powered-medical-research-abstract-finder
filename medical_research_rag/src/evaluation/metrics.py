"""Basic retrieval evaluation helpers."""

from __future__ import annotations


def precision_at_k(retrieved_pmids: list[str], relevant_pmids: set[str], k: int) -> float:
    top_items = retrieved_pmids[:k]
    if not top_items:
        return 0.0
    hits = sum(1 for pmid in top_items if pmid in relevant_pmids)
    return hits / len(top_items)
