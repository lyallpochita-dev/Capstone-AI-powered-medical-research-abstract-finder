"""Methodology critic agent prompt."""

from __future__ import annotations

from src.llm.client import call_llm_json


def run_methodology_agent(question: str, papers: list[dict], model_name: str, api_key: str) -> dict:
    prompt = (
        "You are a clinical research methodology critic.\n"
        "Return JSON with: methodology_concerns, study_limitations, evidence_cautions.\n"
        f"Question: {question}\n"
        f"Papers: {papers}"
    )
    return call_llm_json(prompt=prompt, model_name=model_name, api_key=api_key)
