"""PDF -> text with PyMuPDF, with clear errors instead of silent empty strings."""
from __future__ import annotations

import fitz  # PyMuPDF


class PDFReadError(ValueError):
    """Raised with a human-readable reason; the API turns it into a 400 response."""


MAX_PAGES = 20


def pdf_to_text(data: bytes) -> str:
    if not data:
        raise PDFReadError("The uploaded file is empty.")
    if not data[:1024].lstrip().startswith(b"%PDF"):
        raise PDFReadError("The file is not a PDF (missing %PDF header).")
    try:
        doc = fitz.open(stream=data, filetype="pdf")
    except Exception as e:  # corrupted / truncated files
        raise PDFReadError(f"The PDF could not be opened: {e}") from e
    if doc.needs_pass:
        raise PDFReadError("The PDF is password-protected.")
    if doc.page_count > MAX_PAGES:
        raise PDFReadError(f"The PDF has {doc.page_count} pages; resumes over {MAX_PAGES} pages are not supported.")
    # "blocks" keeps reading order per text block and preserves line breaks between them
    text = "\n".join(b[4] for page in doc for b in page.get_text("blocks") if b[4].strip())
    doc.close()
    if len(text.strip()) < 50:
        raise PDFReadError("No readable text found. The PDF is probably a scanned image (OCR is not supported).")
    return text
