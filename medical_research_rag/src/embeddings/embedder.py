"""SentenceTransformer embedding wrapper."""

from __future__ import annotations

from typing import Any, Iterable

import numpy as np


class SentenceTransformerEmbedder:
    """Small wrapper to keep embedding logic isolated."""

    def __init__(self, model_name: str) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise ImportError(
                "sentence-transformers is not installed. Run `pip install -r requirements.txt`."
            ) from exc

        self.model: Any = SentenceTransformer(model_name)

    def embed_texts(self, texts: Iterable[str]) -> np.ndarray:
        embeddings = self.model.encode(list(texts), convert_to_numpy=True, normalize_embeddings=True)
        return embeddings.astype("float32")

    def embed_texts_batched(
        self,
        texts: list[str],
        batch_size: int = 64,
        show_progress_bar: bool = True,
    ) -> np.ndarray:
        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=show_progress_bar,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        return embeddings.astype("float32")

    def embed_query(self, query: str) -> np.ndarray:
        embedding = self.model.encode([query], convert_to_numpy=True, normalize_embeddings=True)
        return embedding.astype("float32")
