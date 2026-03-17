"""Helpers for parsing PubMed XML responses into structured records."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from typing import Any


def text_or_empty(node: ET.Element | None) -> str:
    if node is None:
        return ""
    return "".join(node.itertext()).strip()


def parse_pubmed_article(article: ET.Element) -> dict[str, Any]:
    """Parse a PubMed XML article into the local record shape."""
    medline = article.find("MedlineCitation")
    article_node = medline.find("Article") if medline is not None else None

    pmid = text_or_empty(medline.find("PMID") if medline is not None else None)
    title = text_or_empty(article_node.find("ArticleTitle") if article_node is not None else None)
    journal = text_or_empty(article_node.find("./Journal/Title") if article_node is not None else None)

    abstract_sections: list[str] = []
    if article_node is not None:
        abstract = article_node.find("Abstract")
        if abstract is not None:
            for abstract_text in abstract.findall("AbstractText"):
                label = abstract_text.attrib.get("Label", "").strip()
                section_text = text_or_empty(abstract_text)
                if label and section_text:
                    abstract_sections.append(f"{label}: {section_text}")
                elif section_text:
                    abstract_sections.append(section_text)

    publication_year = None
    if article_node is not None:
        pub_date = article_node.find("./Journal/JournalIssue/PubDate")
        if pub_date is not None:
            year_text = text_or_empty(pub_date.find("Year"))
            medline_date = text_or_empty(pub_date.find("MedlineDate"))
            publication_text = year_text or medline_date
            for token in publication_text.replace("-", " ").split():
                if token.isdigit() and len(token) == 4:
                    publication_year = int(token)
                    break

    mesh_terms: list[str] = []
    if medline is not None:
        mesh_list = medline.find("MeshHeadingList")
        if mesh_list is not None:
            for mesh_heading in mesh_list.findall("MeshHeading"):
                descriptor = text_or_empty(mesh_heading.find("DescriptorName"))
                if descriptor:
                    mesh_terms.append(descriptor)

    return {
        "pmid": pmid,
        "title": title,
        "abstract": " ".join(section for section in abstract_sections if section).strip(),
        "year": publication_year,
        "journal": journal,
        "mesh_terms": mesh_terms,
    }
