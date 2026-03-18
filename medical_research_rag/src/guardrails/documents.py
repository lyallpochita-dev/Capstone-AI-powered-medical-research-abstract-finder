"""Guardrails for uploaded document summarization."""

from __future__ import annotations

from typing import Any


MAX_DOCUMENT_CHARS = 200_000


def validate_document_text(text: str) -> str:
    """Validate and normalize extracted document text."""
    normalized_text = " ".join(text.split())
    if not normalized_text:
        raise ValueError("No readable text was found in the uploaded document.")
    if len(normalized_text) > MAX_DOCUMENT_CHARS:
        raise ValueError(
            f"Document is too large to summarize safely in one pass. Limit is {MAX_DOCUMENT_CHARS} characters."
        )
    return normalized_text


def apply_document_summary_guardrails(summary: dict[str, Any]) -> dict[str, Any]:
    """Ensure a stable summary structure and include a safety note."""
    result = {
        "summary": summary.get("summary", ""),
        "plain_language_summary": summary.get("plain_language_summary", ""),
        "key_points": summary.get("key_points", []),
        "clinical_relevance": summary.get("clinical_relevance", ""),
        "action_items": summary.get("action_items", []),
        "disclaimer": (
            "This summary is generated for information support and should be reviewed against the original document."
        ),
    }
    return result
