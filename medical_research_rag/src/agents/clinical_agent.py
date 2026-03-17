"""Clinical applicability agent prompt."""

from __future__ import annotations

from src.llm.client import call_llm_json


def run_clinical_agent(question: str, papers: list[dict], model_name: str, api_key: str) -> dict:
    prompt = (
        "You are evaluating clinical applicability of research findings.\n"
        "Return JSON with: clinical_relevance, likely_patient_impact, practice_considerations.\n"
        f"Question: {question}\n"
        f"Papers: {papers}"
    )
    return call_llm_json(prompt=prompt, model_name=model_name, api_key=api_key)
