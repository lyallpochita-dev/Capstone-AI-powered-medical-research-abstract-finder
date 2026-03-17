"""Simple text builders used before embedding."""

from __future__ import annotations


def combine_title_and_abstract(record: dict) -> str:
    """Create the text payload used for embeddings."""
    title = str(record.get("title", "")).strip()
    abstract = str(record.get("abstract", "")).strip()
    return f"{title}\n\n{abstract}".strip()
