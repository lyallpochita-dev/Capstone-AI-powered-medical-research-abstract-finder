"""FastAPI route definitions."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

from fastapi import APIRouter, File, HTTPException, UploadFile
from pydantic import BaseModel, Field
from requests.exceptions import RequestException

from src.audio.transcription import transcribe_audio_bytes
from src.config.settings import settings
from src.documents.parser import extract_text_from_upload
from src.documents.summarizer import summarize_document_text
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


@router.post("/summarize-document")
async def summarize_document_endpoint(file: UploadFile = File(...)) -> dict[str, Any]:
    try:
        file_bytes = await file.read()
        extracted_text = extract_text_from_upload(file.filename or "document", file_bytes)
        if not extracted_text.strip():
            raise HTTPException(
                status_code=400,
                detail="No readable text was extracted from the uploaded document.",
            )
        summary = summarize_document_text(extracted_text, file_name=file.filename or "document")
        return {
            "file_name": file.filename or "document",
            "extracted_characters": len(extracted_text),
            "summary": summary,
        }
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ImportError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Document summarization failed: {exc}") from exc


@router.post("/transcribe-audio")
async def transcribe_audio_endpoint(file: UploadFile = File(...)) -> dict[str, str]:
    try:
        file_bytes = await file.read()
        transcript = transcribe_audio_bytes(file_bytes, file_name=file.filename or "voice_input.wav")
        if not transcript:
            raise HTTPException(status_code=400, detail="Audio transcription returned empty text.")
        return {"transcript": transcript}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ImportError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Audio transcription failed: {exc}") from exc


@router.post("/clear-medical-cache")
def clear_medical_cache_endpoint() -> dict[str, Any]:
    try:
        cache_path = settings.resolve_path(settings.pubmed_cache_path)
        live_store_dir = settings.root_dir / settings.pubmed_vector_dir

        removed_files: list[str] = []

        if cache_path.exists():
            cache_path.unlink()
            removed_files.append(str(cache_path.name))

        if live_store_dir.exists():
            for file_path in live_store_dir.iterdir():
                if file_path.is_file():
                    file_path.unlink()
                    removed_files.append(str(Path("pubmed_live_store") / file_path.name))

        return {
            "status": "cleared",
            "removed_files": removed_files,
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to clear medical cache: {exc}") from exc
