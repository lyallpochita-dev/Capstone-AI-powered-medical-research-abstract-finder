"""Summary agent prompt."""

from __future__ import annotations

from src.llm.client import call_llm_json


def run_summary_agent(question: str, papers: list[dict], model_name: str, api_key: str) -> dict:
    prompt = (
        "Summarize the research evidence in JSON with keys: summary, key_findings, "
        "research_trends, citations.\n"
        f"Question: {question}\n"
        f"Papers: {papers}"
    )
    return call_llm_json(prompt=prompt, model_name=model_name, api_key=api_key)
