"""Research-focused agent prompt."""

from __future__ import annotations

from src.llm.client import call_llm_json


def run_research_agent(question: str, papers: list[dict], model_name: str, api_key: str) -> dict:
    prompt = (
        "You are a medical research analyst.\n"
        "Review the provided abstracts and answer with JSON containing: "
        "focus, evidence_strength, notable_gaps, cited_pmids.\n"
        f"Question: {question}\n"
        f"Papers: {papers}"
    )
    return call_llm_json(prompt=prompt, model_name=model_name, api_key=api_key)
