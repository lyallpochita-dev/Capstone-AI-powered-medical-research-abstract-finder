"""Application settings and path helpers."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv


ROOT_DIR = Path(__file__).resolve().parents[2]
load_dotenv(ROOT_DIR / ".env")


class Settings:
    """Container for configurable project settings."""

    def __init__(self) -> None:
        self.root_dir = ROOT_DIR
        self.data_json_path = Path(os.getenv("DATA_JSON_PATH", "data/pubmed_abstracts_clean.json"))
        self.faiss_index_path = Path(os.getenv("FAISS_INDEX_PATH", "data/faiss.index"))
        self.faiss_metadata_path = Path(os.getenv("FAISS_METADATA_PATH", "data/faiss_metadata.json"))
        self.embedding_model = os.getenv(
            "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
        )
        self.openai_api_key = os.getenv("OPENAI_API_KEY", "")
        self.openai_model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        self.top_k = int(os.getenv("TOP_K", "10"))
        self.pubmed_cache_path = Path(os.getenv("PUBMED_CACHE_PATH", "data/pubmed_query_cache.json"))
        self.pubmed_vector_dir = Path(os.getenv("PUBMED_VECTOR_DIR", "data/pubmed_live_store"))
        self.pubmed_retmax = int(os.getenv("PUBMED_RETMAX", "200"))
        self.ncbi_api_key = os.getenv("NCBI_API_KEY", "")
        self.ncbi_email = os.getenv("NCBI_EMAIL", "")
        self.ncbi_tool = os.getenv("NCBI_TOOL", "medical_research_rag")
        self.langsmith_tracing = os.getenv("LANGSMITH_TRACING", "false").lower() == "true"
        self.langsmith_api_key = os.getenv("LANGSMITH_API_KEY", "")
        self.langsmith_endpoint = os.getenv("LANGSMITH_ENDPOINT", "")
        self.langsmith_project = os.getenv("LANGSMITH_PROJECT", "medical_research_rag")

    def resolve_path(self, relative_path: Path) -> Path:
        """Resolve a project-relative path and create parents if needed."""
        path = relative_path if relative_path.is_absolute() else self.root_dir / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        return path


settings = Settings()
