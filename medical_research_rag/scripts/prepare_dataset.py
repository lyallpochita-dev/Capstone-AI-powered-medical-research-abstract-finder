"""Prepare a cleaned PubMed JSON dataset from a raw export."""

from __future__ import annotations

import argparse
import ast
import json
import re
import sys
from pathlib import Path
from typing import Any

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


STANDARD_REQUIRED_COLUMNS = [
    "PMID",
    "title",
    "abstract",
    "publication_date",
    "authors",
    "MeSH_terms",
    "keywords",
]


TOPIC_COLUMNS = [
    "deep_learning",
    "covid_19",
    "human_connectome",
    "virtual_reality",
    "brain_machine_interfaces",
    "electroactive_polymers",
    "pedot_electrodes",
    "neuroprosthetics",
]


def clean_text(value: Any) -> str:
    text = "" if pd.isna(value) else str(value)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def split_field(value: Any) -> list[str]:
    cleaned = clean_text(value)
    if not cleaned:
        return []
    return [item.strip() for item in re.split(r"[;|,]", cleaned) if item.strip()]


def parse_topic_cell(value: Any) -> tuple[str, str]:
    """Parse a topic cell formatted like: ([abstract], 'title')."""
    cleaned = clean_text(value)
    if not cleaned:
        return "", ""

    try:
        parsed = ast.literal_eval(cleaned)
    except (SyntaxError, ValueError):
        return "", cleaned

    if not isinstance(parsed, tuple) or len(parsed) != 2:
        return "", cleaned

    abstract_part, title_part = parsed
    if isinstance(abstract_part, list):
        abstract = " ".join(clean_text(item) for item in abstract_part if clean_text(item))
    else:
        abstract = clean_text(abstract_part)
    title = clean_text(title_part)
    return abstract, title


def extract_pmid_from_link(link: str) -> str:
    match = re.search(r"/pubmed/(\d+)", link)
    return match.group(1) if match else ""


def prepare_records(input_path: Path, limit: int = 10_000) -> list[dict[str, Any]]:
    dataframe = pd.read_csv(input_path)
    if set(STANDARD_REQUIRED_COLUMNS).issubset(dataframe.columns):
        records: list[dict[str, Any]] = []
        for _, row in dataframe.head(limit).iterrows():
            publication_date = clean_text(row.get("publication_date"))
            year_match = re.search(r"(19|20)\d{2}", publication_date)
            record = {
                "pmid": clean_text(row.get("PMID")),
                "title": clean_text(row.get("title")),
                "abstract": clean_text(row.get("abstract")),
                "year": int(year_match.group()) if year_match else None,
                "publication_date": publication_date,
                "authors": split_field(row.get("authors")),
                "mesh_terms": split_field(row.get("MeSH_terms")),
                "keywords": split_field(row.get("keywords")),
            }
            if record["title"] and record["abstract"]:
                records.append(record)
                if len(records) >= limit:
                    break
        return records

    available_topic_columns = [column for column in TOPIC_COLUMNS if column in dataframe.columns]
    if not available_topic_columns:
        raise ValueError(
            "Unsupported dataset schema. Expected standard PubMed metadata columns or known topic columns."
        )

    records = []
    for _, row in dataframe.iterrows():
        for topic in available_topic_columns:
            abstract, title = parse_topic_cell(row.get(topic))
            link = clean_text(row.get(f"{topic}_links"))
            pmid = extract_pmid_from_link(link)
            record = {
                "pmid": pmid,
                "title": title,
                "abstract": abstract,
                "year": None,
                "publication_date": "",
                "authors": [],
                "mesh_terms": [],
                "keywords": [topic.replace("_", " ")],
                "source_topic": topic,
                "source_link": link,
            }
            if record["title"] and record["abstract"]:
                records.append(record)
                if len(records) >= limit:
                    return records
    return records


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Path to Kaggle CSV export")
    parser.add_argument("--output", default="data/pubmed_sample.json")
    parser.add_argument("--limit", type=int, default=10_000)
    args = parser.parse_args()

    records = prepare_records(Path(args.input), limit=args.limit)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(records, file, indent=2, ensure_ascii=False)

    print(f"Saved {len(records)} cleaned records to {output_path}")


if __name__ == "__main__":
    main()
