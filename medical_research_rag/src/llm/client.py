"""OpenAI JSON response helper."""

from __future__ import annotations

import json
import re
from typing import Any

from src.observability.langsmith_utils import traceable_if_available


def _strip_code_fences(text: str) -> str:
    """Remove markdown code fences around JSON payloads."""
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


@traceable_if_available(name="openai_json_call", run_type="llm")
def call_llm_json(prompt: str, model_name: str, api_key: str) -> dict[str, Any]:
    """Call OpenAI and attempt to parse a JSON response."""
    if not api_key:
        return {
            "message": "OPENAI_API_KEY not configured. Retrieval works, but LLM summarization is disabled.",
        }

    try:
        from openai import OpenAI
    except ImportError as exc:
        raise ImportError("openai is not installed. Run `pip install -r requirements.txt`.") from exc

    client = OpenAI(api_key=api_key)
    response = client.responses.create(
        model=model_name,
        input=[
            {
                "role": "system",
                "content": [
                    {
                        "type": "input_text",
                        "text": "Return valid JSON only. Do not use markdown fences or prose outside the JSON object.",
                    }
                ],
            },
            {"role": "user", "content": [{"type": "input_text", "text": prompt}]},
        ],
    )
    text_output = _strip_code_fences(response.output_text)
    try:
        return json.loads(text_output)
    except json.JSONDecodeError:
        return {"raw_response": text_output}
