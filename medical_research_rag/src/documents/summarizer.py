"""Document summarization helpers."""

from __future__ import annotations

from typing import Any

from src.config.settings import settings
from src.guardrails.documents import apply_document_summary_guardrails, validate_document_text
from src.llm.client import call_llm_json
from src.observability.langsmith_utils import traceable_if_available


@traceable_if_available(name="summarize_document", run_type="chain")
def summarize_document_text(text: str, file_name: str = "document") -> dict[str, Any]:
    """Generate a simplified structured summary for an uploaded document."""
    normalized_text = validate_document_text(text)

    # Keep prompt size manageable for local demos.
    excerpt = normalized_text[:12000]
    prompt = (
        "You are simplifying a medical or research document for a busy clinician or researcher.\n"
        "Return JSON with keys: summary, plain_language_summary, key_points, clinical_relevance, action_items.\n"
        "Make the explanation concise, practical, easy to scan, and do not provide direct medical diagnosis.\n"
        f"Document name: {file_name}\n"
        f"Document text:\n{excerpt}"
    )
    result = call_llm_json(prompt=prompt, model_name=settings.openai_model, api_key=settings.openai_api_key)
    if "message" in result:
        return apply_document_summary_guardrails(
            {
            "summary": "Document text extracted successfully, but LLM summarization is unavailable.",
            "plain_language_summary": normalized_text[:800],
            "key_points": [],
            "clinical_relevance": "",
            "action_items": [],
            }
        )
    return apply_document_summary_guardrails(result)
