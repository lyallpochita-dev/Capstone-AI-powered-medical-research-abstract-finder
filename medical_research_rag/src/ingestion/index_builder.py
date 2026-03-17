"""Helpers for building and loading the FAISS index."""

from __future__ import annotations

import time

from src.config.settings import settings
from src.embeddings.embedder import SentenceTransformerEmbedder
from src.ingestion.chunking import combine_title_and_abstract
from src.ingestion.data_loader import load_json_records
from src.vectorstore.faiss_store import FaissStore


def build_index() -> FaissStore:
    """Build and persist a FAISS index from the configured JSON dataset."""
    start_time = time.time()
    records = load_json_records(settings.resolve_path(settings.data_json_path))
    print(f"Loaded {len(records)} records from {settings.data_json_path}")

    embedder = SentenceTransformerEmbedder(settings.embedding_model)
    print(f"Loaded embedding model: {settings.embedding_model}")

    texts = [combine_title_and_abstract(record) for record in records]
    print("Generating embeddings. This can take several minutes on CPU...")
    embeddings = embedder.embed_texts_batched(texts, batch_size=32, show_progress_bar=True)
    print(f"Embeddings shape: {embeddings.shape}")

    store = FaissStore(dimension=embeddings.shape[1])
    store.add(embeddings, records)
    print("Writing FAISS index files...")
    store.save(
        index_path=settings.resolve_path(settings.faiss_index_path),
        metadata_path=settings.resolve_path(settings.faiss_metadata_path),
    )
    elapsed = time.time() - start_time
    print(f"Index build finished in {elapsed:.1f} seconds.")
    return store


def load_or_build_index() -> FaissStore:
    """Load the persisted index if present, otherwise build it once."""
    index_path = settings.resolve_path(settings.faiss_index_path)
    metadata_path = settings.resolve_path(settings.faiss_metadata_path)
    if index_path.exists() and metadata_path.exists():
        return FaissStore.load(index_path, metadata_path)
    return build_index()
