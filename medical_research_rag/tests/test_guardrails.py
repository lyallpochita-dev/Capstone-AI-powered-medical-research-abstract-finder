from src.guardrails.documents import apply_document_summary_guardrails
from src.guardrails.medical import apply_analysis_guardrails, validate_medical_search_input


def test_validate_medical_search_input_accepts_valid_values():
    validate_medical_search_input("pancreatic cancer treatment", 2022, "pancreatic neoplasms")


def test_apply_analysis_guardrails_replaces_citations_with_grounded_ones():
    papers = [
        {"title": "Paper A", "pmid": "123", "year": 2024},
        {"title": "Paper B", "pmid": "456", "year": 2023},
    ]
    analysis = {
        "summary_agent": {"summary": "text", "citations": ["hallucinated"]},
        "research_agent": {},
    }
    guarded = apply_analysis_guardrails("query", papers, analysis)
    assert guarded["summary_agent"]["citations"] == [
        "Paper A (PMID: 123, 2024)",
        "Paper B (PMID: 456, 2023)",
    ]
    assert guarded["research_agent"]["cited_pmids"] == ["123", "456"]


def test_apply_document_summary_guardrails_adds_disclaimer():
    summary = apply_document_summary_guardrails({"summary": "ok"})
    assert "disclaimer" in summary
