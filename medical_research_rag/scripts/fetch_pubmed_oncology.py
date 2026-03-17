"""Fetch a focused oncology subset from PubMed using official NCBI E-utilities."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import requests
from dotenv import load_dotenv
from requests.exceptions import ChunkedEncodingError, ConnectionError, HTTPError, ReadTimeout


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

load_dotenv(PROJECT_ROOT / ".env")

ESEARCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
EFETCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"


def build_common_params() -> dict[str, str]:
    params: dict[str, str] = {"db": "pubmed"}
    api_key = os.getenv("NCBI_API_KEY", "").strip()
    tool = os.getenv("NCBI_TOOL", "medical_research_rag").strip()
    email = os.getenv("NCBI_EMAIL", "").strip()
    if api_key:
        params["api_key"] = api_key
    if tool:
        params["tool"] = tool
    if email:
        params["email"] = email
    return params


def text_or_empty(node: ET.Element | None) -> str:
    if node is None:
        return ""
    return "".join(node.itertext()).strip()


def search_pubmed_ids(term: str, retmax: int, mindate: str | None, maxdate: str | None) -> list[str]:
    params = {
        **build_common_params(),
        "term": term,
        "retmax": str(retmax),
        "retmode": "json",
        "sort": "relevance",
    }
    if mindate or maxdate:
        params["datetype"] = "pdat"
        params["mindate"] = mindate or "1900"
        params["maxdate"] = maxdate or "3000"

    response = request_with_retries(ESEARCH_URL, params=params, timeout=120)
    response.raise_for_status()
    payload = response.json()
    return payload.get("esearchresult", {}).get("idlist", [])


def chunked(items: list[str], batch_size: int):
    for index in range(0, len(items), batch_size):
        yield items[index : index + batch_size]


def request_with_retries(
    url: str,
    params: dict[str, str],
    timeout: int,
    max_attempts: int = 5,
    base_delay: float = 2.0,
) -> requests.Response:
    """Retry transient HTTP and transport failures with exponential backoff."""
    last_error: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            response = requests.get(url, params=params, timeout=timeout)
            response.raise_for_status()
            return response
        except (ChunkedEncodingError, ConnectionError, ReadTimeout, HTTPError) as exc:
            last_error = exc
            if attempt == max_attempts:
                break
            sleep_seconds = base_delay * attempt
            print(
                f"Request failed on attempt {attempt}/{max_attempts}: {exc}. "
                f"Retrying in {sleep_seconds:.1f}s..."
            )
            time.sleep(sleep_seconds)
    assert last_error is not None
    raise last_error


def parse_article(article: ET.Element) -> dict[str, Any]:
    medline = article.find("MedlineCitation")
    article_node = medline.find("Article") if medline is not None else None

    pmid = text_or_empty(medline.find("PMID") if medline is not None else None)
    title = text_or_empty(article_node.find("ArticleTitle") if article_node is not None else None)

    abstract_parts: list[str] = []
    if article_node is not None:
        abstract = article_node.find("Abstract")
        if abstract is not None:
            for abstract_text in abstract.findall("AbstractText"):
                label = abstract_text.attrib.get("Label", "").strip()
                section_text = text_or_empty(abstract_text)
                if label and section_text:
                    abstract_parts.append(f"{label}: {section_text}")
                elif section_text:
                    abstract_parts.append(section_text)

    publication_date = ""
    year = None
    if article_node is not None:
        pub_date = article_node.find("./Journal/JournalIssue/PubDate")
        if pub_date is not None:
            year_text = text_or_empty(pub_date.find("Year"))
            medline_date = text_or_empty(pub_date.find("MedlineDate"))
            publication_date = year_text or medline_date
            for token in publication_date.replace("-", " ").split():
                if token.isdigit() and len(token) == 4:
                    year = int(token)
                    break

    authors: list[str] = []
    if article_node is not None:
        author_list = article_node.find("AuthorList")
        if author_list is not None:
            for author in author_list.findall("Author"):
                last_name = text_or_empty(author.find("LastName"))
                fore_name = text_or_empty(author.find("ForeName"))
                collective_name = text_or_empty(author.find("CollectiveName"))
                if collective_name:
                    authors.append(collective_name)
                elif last_name or fore_name:
                    authors.append(f"{fore_name} {last_name}".strip())

    mesh_terms: list[str] = []
    if medline is not None:
        mesh_list = medline.find("MeshHeadingList")
        if mesh_list is not None:
            for mesh_heading in mesh_list.findall("MeshHeading"):
                descriptor = text_or_empty(mesh_heading.find("DescriptorName"))
                if descriptor:
                    mesh_terms.append(descriptor)

    keywords: list[str] = []
    if medline is not None:
        keyword_list = medline.find("KeywordList")
        if keyword_list is not None:
            for keyword in keyword_list.findall("Keyword"):
                keyword_text = text_or_empty(keyword)
                if keyword_text:
                    keywords.append(keyword_text)

    return {
        "pmid": pmid,
        "title": title,
        "abstract": " ".join(part for part in abstract_parts if part).strip(),
        "year": year,
        "publication_date": publication_date,
        "authors": authors,
        "mesh_terms": mesh_terms,
        "keywords": keywords,
    }


def fetch_pubmed_records(pmids: list[str], batch_size: int, delay_seconds: float) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for batch_number, batch_pmids in enumerate(chunked(pmids, batch_size), start=1):
        params = {
            **build_common_params(),
            "db": "pubmed",
            "id": ",".join(batch_pmids),
            "retmode": "xml",
        }
        print(f"Fetching batch {batch_number} with {len(batch_pmids)} PMIDs...")
        response = request_with_retries(EFETCH_URL, params=params, timeout=120)
        root = ET.fromstring(response.text)
        for article in root.findall(".//PubmedArticle"):
            record = parse_article(article)
            if record["pmid"] and record["title"] and record["abstract"]:
                records.append(record)
        print(f"Fetched batch {batch_number}: {len(records)} records accumulated")
        time.sleep(delay_seconds)
    return records


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--term",
        default=(
            '("pancreatic neoplasms"[MeSH Terms] OR "breast neoplasms"[MeSH Terms] '
            'OR "lung neoplasms"[MeSH Terms] OR "colorectal neoplasms"[MeSH Terms]) '
            'AND english[Language] AND hasabstract[text]'
        ),
        help="PubMed search term",
    )
    parser.add_argument("--retmax", type=int, default=2000, help="Maximum PMIDs to fetch")
    parser.add_argument("--mindate", default="2020", help="Minimum publication date/year")
    parser.add_argument("--maxdate", default="", help="Maximum publication date/year")
    parser.add_argument("--batch-size", type=int, default=100, help="EFetch batch size")
    parser.add_argument("--delay", type=float, default=0.5, help="Delay between EFetch requests")
    parser.add_argument("--output", default="data/pubmed_oncology_subset.json", help="Output JSON path")
    args = parser.parse_args()

    print("Searching PubMed for matching oncology records...")
    pmids = search_pubmed_ids(
        term=args.term,
        retmax=args.retmax,
        mindate=args.mindate.strip() or None,
        maxdate=args.maxdate.strip() or None,
    )
    print(f"Found {len(pmids)} PMIDs")
    if not pmids:
        print("No PubMed records matched the query.")
        return

    print("Fetching PubMed records...")
    records = fetch_pubmed_records(pmids, batch_size=args.batch_size, delay_seconds=args.delay)

    output_path = PROJECT_ROOT / args.output
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(records, file, indent=2, ensure_ascii=False)

    print(f"Saved {len(records)} cleaned oncology records to {output_path}")


if __name__ == "__main__":
    main()
