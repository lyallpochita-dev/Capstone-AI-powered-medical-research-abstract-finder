"""Semantic retrieval over FAISS."""

from __future__ import annotations

from typing import Any

from src.embeddings.embedder import SentenceTransformerEmbedder
from src.vectorstore.faiss_store import FaissStore


def search_papers(
    query: str,
    embedder: SentenceTransformerEmbedder,
    store: FaissStore,
    top_k: int = 10,
) -> list[dict[str, Any]]:
    """Embed a question and return the nearest records."""
    query_embedding = embedder.embed_query(query)
    return store.search(query_embedding, top_k=top_k)
