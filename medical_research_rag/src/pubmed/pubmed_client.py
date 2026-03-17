"""NCBI PubMed E-utilities client used for live medical search."""

from __future__ import annotations

import time
import xml.etree.ElementTree as ET
from typing import Any

import requests
from requests.exceptions import ChunkedEncodingError, ConnectionError, HTTPError, ReadTimeout

from src.pubmed.pubmed_parser import parse_pubmed_article


class PubMedClient:
    """Small client for PubMed E-utilities with retry support."""

    ESEARCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
    EFETCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"

    def __init__(self, tool: str = "medical_research_rag", email: str = "", api_key: str = "") -> None:
        self.tool = tool
        self.email = email
        self.api_key = api_key

    def _common_params(self) -> dict[str, str]:
        params = {"db": "pubmed", "tool": self.tool}
        if self.email:
            params["email"] = self.email
        if self.api_key:
            params["api_key"] = self.api_key
        return params

    def _request_with_retries(
        self,
        url: str,
        params: dict[str, str],
        timeout: int = 120,
        max_attempts: int = 4,
    ) -> requests.Response:
        last_error: Exception | None = None
        for attempt in range(1, max_attempts + 1):
            try:
                response = requests.get(url, params=params, timeout=timeout)
                response.raise_for_status()
                return response
            except (ChunkedEncodingError, ConnectionError, HTTPError, ReadTimeout) as exc:
                last_error = exc
                if attempt == max_attempts:
                    break
                time.sleep(float(attempt))
        assert last_error is not None
        raise last_error

    def search_pmids(
        self,
        query: str,
        year_filter: int | None = None,
        mesh_term: str | None = None,
        retmax: int = 200,
        page_size: int = 100,
    ) -> list[str]:
        search_terms = self._build_search_terms(query, year_filter=year_filter, mesh_term=mesh_term)
        for term in search_terms:
            idlist = self._run_esearch(term=term, retmax=retmax, page_size=page_size)
            if idlist:
                return idlist
        return []

    def _build_search_terms(
        self,
        query: str,
        year_filter: int | None = None,
        mesh_term: str | None = None,
    ) -> list[str]:
        query = query.strip()
        terms: list[str] = []

        strict_parts = [f"({query}[Title/Abstract] OR {query}[All Fields])"]
        if mesh_term:
            strict_parts.append(f"({mesh_term}[MeSH Terms] OR {mesh_term}[Title/Abstract])")
        if year_filter:
            strict_parts.append(f"{year_filter}:3000[pdat]")
        terms.append(" AND ".join(strict_parts))

        if mesh_term:
            mesh_first_parts = [
                f"({mesh_term}[MeSH Terms] OR {mesh_term}[Title/Abstract])",
                f"({query}[All Fields])",
            ]
            if year_filter:
                mesh_first_parts.append(f"{year_filter}:3000[pdat]")
            terms.append(" AND ".join(mesh_first_parts))

        relaxed_parts = [f"({query}[All Fields])"]
        if year_filter:
            relaxed_parts.append(f"{year_filter}:3000[pdat]")
        terms.append(" AND ".join(relaxed_parts))

        if mesh_term:
            mesh_only_parts = [f"({mesh_term}[MeSH Terms] OR {mesh_term}[Title/Abstract])"]
            if year_filter:
                mesh_only_parts.append(f"{year_filter}:3000[pdat]")
            terms.append(" AND ".join(mesh_only_parts))

        deduped_terms: list[str] = []
        for term in terms:
            if term not in deduped_terms:
                deduped_terms.append(term)
        return deduped_terms

    def _run_esearch(self, term: str, retmax: int, page_size: int) -> list[str]:
        params = {
            **self._common_params(),
            "term": term,
            "retmax": str(min(page_size, retmax)),
            "retstart": "0",
            "retmode": "json",
        }
        response = self._request_with_retries(self.ESEARCH_URL, params=params)
        payload = response.json()
        result = payload.get("esearchresult", {})
        total_count = int(result.get("count", "0"))
        idlist = list(result.get("idlist", []))
        target_count = min(total_count, retmax)

        while len(idlist) < target_count:
            params["retstart"] = str(len(idlist))
            params["retmax"] = str(min(page_size, target_count - len(idlist)))
            response = self._request_with_retries(self.ESEARCH_URL, params=params)
            page_payload = response.json()
            page_ids = page_payload.get("esearchresult", {}).get("idlist", [])
            if not page_ids:
                break
            idlist.extend(page_ids)
            time.sleep(0.34)
        return idlist[:target_count]

    def fetch_details(self, pmids: list[str], batch_size: int = 50) -> list[dict[str, Any]]:
        records: list[dict[str, Any]] = []
        for start in range(0, len(pmids), batch_size):
            batch_pmids = pmids[start : start + batch_size]
            params = {
                **self._common_params(),
                "db": "pubmed",
                "id": ",".join(batch_pmids),
                "retmode": "xml",
            }
            response = self._request_with_retries(self.EFETCH_URL, params=params)
            root = ET.fromstring(response.text)
            for article in root.findall(".//PubmedArticle"):
                record = parse_pubmed_article(article)
                if record["pmid"] and record["title"] and record["abstract"]:
                    records.append(record)
            time.sleep(0.34)
        return records
