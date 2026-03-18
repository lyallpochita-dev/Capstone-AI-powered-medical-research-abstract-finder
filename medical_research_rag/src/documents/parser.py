"""Document text extraction helpers for PDF, DOCX, and TXT uploads."""

from __future__ import annotations

from io import BytesIO


def extract_text_from_upload(file_name: str, file_bytes: bytes) -> str:
    """Extract plain text from a supported uploaded document."""
    suffix = file_name.lower().rsplit(".", 1)[-1] if "." in file_name else ""
    if suffix == "pdf":
        return _extract_pdf_text(file_bytes)
    if suffix == "docx":
        return _extract_docx_text(file_bytes)
    if suffix == "txt":
        return file_bytes.decode("utf-8", errors="ignore")
    raise ValueError("Unsupported file type. Please upload a PDF, DOCX, or TXT document.")


def _extract_pdf_text(file_bytes: bytes) -> str:
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise ImportError("pypdf is not installed. Run `pip install -r requirements.txt`.") from exc

    reader = PdfReader(BytesIO(file_bytes))
    pages: list[str] = []
    for page in reader.pages:
        pages.append(page.extract_text() or "")
    return "\n".join(page.strip() for page in pages if page.strip())


def _extract_docx_text(file_bytes: bytes) -> str:
    try:
        from docx import Document
    except ImportError as exc:
        raise ImportError("python-docx is not installed. Run `pip install -r requirements.txt`.") from exc

    document = Document(BytesIO(file_bytes))
    return "\n".join(paragraph.text.strip() for paragraph in document.paragraphs if paragraph.text.strip())
