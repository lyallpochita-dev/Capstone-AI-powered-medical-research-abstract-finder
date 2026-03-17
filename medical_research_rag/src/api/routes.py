"""FastAPI route definitions."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from requests.exceptions import RequestException

from src.config.settings import settings
from src.embeddings.embedder import SentenceTransformerEmbedder
from src.ingestion.index_builder import build_index, load_or_build_index
from src.rag.rag_pipeline import run_rag_pipeline
from src.retrieval.medical_search import run_medical_search


router = APIRouter()


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=3)
    year_filter: int | None = None
    mesh_filter: str | None = None


class MedicalSearchRequest(BaseModel):
    query: str = Field(..., min_length=3)
    year_filter: int | None = None
    mesh_term: str | None = None


@lru_cache(maxsize=1)
def get_embedder() -> SentenceTransformerEmbedder:
    return SentenceTransformerEmbedder(settings.embedding_model)


@lru_cache(maxsize=1)
def get_store():
    return load_or_build_index()


@router.get("/health")
def healthcheck() -> dict[str, str]:
    return {"status": "ok"}


@router.post("/build-index")
def build_index_endpoint() -> dict[str, str]:
    get_store.cache_clear()
    build_index()
    return {"status": "built"}


@router.post("/query")
def query_endpoint(payload: QueryRequest) -> dict[str, Any]:
    embedder = get_embedder()
    store = get_store()
    return run_rag_pipeline(
        question=payload.question,
        embedder=embedder,
        store=store,
        top_k=settings.top_k,
        model_name=settings.openai_model,
        api_key=settings.openai_api_key,
        year_filter=payload.year_filter,
        mesh_filter=payload.mesh_filter,
    )


@router.post("/medical-search")
def medical_search_endpoint(payload: MedicalSearchRequest) -> dict[str, Any]:
    embedder = get_embedder()
    try:
        return run_medical_search(
            query=payload.query,
            embedder=embedder,
            year_filter=payload.year_filter,
            mesh_term=payload.mesh_term,
            top_k=5,
        )
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except RequestException as exc:
        raise HTTPException(status_code=502, detail=f"PubMed request failed: {exc}") from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Medical search failed: {exc}") from exc
