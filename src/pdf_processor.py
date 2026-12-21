"""
Validates an uploaded PDF and extracts its text page by page with PyPDF.

We keep text *per page* so every answer can point back to a page number.
Every problem raises PDFProcessingError with a message that is safe to show users.
"""

from __future__ import annotations

import io
import re
from dataclasses import dataclass, field

from pypdf import PdfReader


class PDFProcessingError(Exception):
    """A user-friendly error about an uploaded file."""


@dataclass
class PageText:
    page_number: int  # 1-based, as a human would count
    text: str


@dataclass
class Document:
    name: str
    pages: list[PageText]
    total_pages: int
    warnings: list[str] = field(default_factory=list)

    @property
    def char_count(self) -> int:
        return sum(len(p.text) for p in self.pages)


def clean_text(text: str) -> str:
    """Tidy raw PDF text: join hyphenated line breaks and squash extra whitespace."""
    text = text.replace("\x00", "")
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)  # "impor-\ntant" -> "important"
    text = re.sub(r"[ \t]+", " ", text)  # many spaces -> one space
    text = re.sub(r"\n\s*\n+", "\n\n", text)  # many blank lines -> one blank line
    return text.strip()


def extract_pdf(data: bytes, filename: str, max_mb: int = 20, max_pages: int = 300) -> Document:
    """Validate a PDF and return its text. Raises PDFProcessingError on any problem."""
    # 1. Basic checks before we even try to open it.
    if not filename.lower().endswith(".pdf"):
        raise PDFProcessingError("Unsupported file type. Please upload a .pdf file.")
    if not data:
        raise PDFProcessingError("The file is empty (0 bytes).")
    size_mb = len(data) / (1024 * 1024)
    if size_mb > max_mb:
        raise PDFProcessingError(f"The file is {size_mb:.1f} MB. The limit is {max_mb} MB.")
    if b"%PDF" not in data[:1024]:
        raise PDFProcessingError("This file is not a valid PDF (it may have been renamed).")

    # 2. Open the PDF.
    try:
        reader = PdfReader(io.BytesIO(data))
    except Exception as exc:
        raise PDFProcessingError("The PDF could not be read. It may be corrupted.") from exc

    # 3. Encrypted PDFs: many open with an empty password; otherwise we stop.
    if reader.is_encrypted:
        try:
            unlocked = reader.decrypt("")
        except Exception:
            unlocked = 0
        if not unlocked:
            raise PDFProcessingError("This PDF is password-protected. Remove the password and try again.")

    try:
        total_pages = len(reader.pages)
    except Exception as exc:
        raise PDFProcessingError("The PDF structure is damaged and its pages can't be read.") from exc
    if total_pages == 0:
        raise PDFProcessingError("The PDF has no pages.")

    # 4. Extract the text of each page.
    warnings: list[str] = []
    pages_to_read = min(total_pages, max_pages)
    if total_pages > max_pages:
        warnings.append(f"Only the first {max_pages} of {total_pages} pages were processed.")

    pages: list[PageText] = []
    for index in range(pages_to_read):
        try:
            raw = reader.pages[index].extract_text() or ""
        except Exception:
            raw = ""  # One broken page shouldn't stop the whole document.
        text = clean_text(raw)
        if text:
            pages.append(PageText(page_number=index + 1, text=text))

    if not pages:
        raise PDFProcessingError(
            "No readable text was found. The PDF may contain only scanned images "
            "(text recognition/OCR is not supported yet)."
        )

    skipped = pages_to_read - len(pages)
    if skipped:
        warnings.append(f"{skipped} page(s) had no extractable text (probably images) and were skipped.")

    return Document(name=filename, pages=pages, total_pages=total_pages, warnings=warnings)
