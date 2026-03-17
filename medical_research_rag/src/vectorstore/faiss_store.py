"""FAISS vector store with metadata persistence."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


class FaissStore:
    """Flat inner-product FAISS index using normalized embeddings."""

    def __init__(self, dimension: int) -> None:
        try:
            import faiss
        except ImportError as exc:
            raise ImportError("faiss-cpu is not installed. Run `pip install -r requirements.txt`.") from exc

        self._faiss = faiss
        self.index = faiss.IndexFlatIP(dimension)
        self.metadata: list[dict[str, Any]] = []

    def add(self, embeddings: np.ndarray, records: list[dict[str, Any]]) -> None:
        self.index.add(embeddings)
        self.metadata.extend(records)

    def save(self, index_path: Path, metadata_path: Path) -> None:
        self._faiss.write_index(self.index, str(index_path))
        with metadata_path.open("w", encoding="utf-8") as file:
            json.dump(self.metadata, file, indent=2, ensure_ascii=False)

    @classmethod
    def load(cls, index_path: Path, metadata_path: Path) -> "FaissStore":
        try:
            import faiss
        except ImportError as exc:
            raise ImportError("faiss-cpu is not installed. Run `pip install -r requirements.txt`.") from exc

        index = faiss.read_index(str(index_path))
        with metadata_path.open("r", encoding="utf-8") as file:
            metadata = json.load(file)

        store = cls(index.d)
        store.index = index
        store.metadata = metadata
        return store

    def search(self, query_embedding: np.ndarray, top_k: int = 10) -> list[dict[str, Any]]:
        scores, indices = self.index.search(query_embedding, top_k)
        results: list[dict[str, Any]] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self.metadata):
                continue
            record = dict(self.metadata[idx])
            record["score"] = float(score)
            results.append(record)
        return results
