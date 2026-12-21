"""
Splits document text into small, overlapping "chunks".

Why? An AI can't search a whole book at once. We cut the text into pieces of about
CHUNK_SIZE characters, so we can find and send only the most relevant pieces.
The overlap keeps a sentence that crosses a boundary from losing its context.

Chunks never cross page boundaries, so each chunk has one exact page number.
"""

from __future__ import annotations

from dataclasses import dataclass

from .pdf_processor import Document


@dataclass(frozen=True)
class Chunk:
    chunk_id: int
    source: str  # file name
    page: int  # 1-based page number
    text: str


def split_text(text: str, chunk_size: int = 1000, overlap: int = 200) -> list[str]:
    """Split text into pieces of at most `chunk_size` characters, overlapping by `overlap`."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if not 0 <= overlap < chunk_size:
        raise ValueError("overlap must be >= 0 and smaller than chunk_size")

    text = text.strip()
    if not text:
        return []

    pieces: list[str] = []
    start, length = 0, len(text)
    while start < length:
        end = min(start + chunk_size, length)
        if end < length:
            # Prefer to cut at a space (not mid-word), but not too early in the window.
            space = text.rfind(" ", start + chunk_size // 2, end)
            if space != -1:
                end = space
        piece = text[start:end].strip()
        if piece:
            pieces.append(piece)
        if end >= length:
            break
        start = max(end - overlap, start + 1)  # always move forward
    return pieces


def chunk_documents(documents: list[Document], chunk_size: int = 1000, overlap: int = 200) -> list[Chunk]:
    """Turn a list of documents into numbered chunks that remember their file and page."""
    chunks: list[Chunk] = []
    for doc in documents:
        for page in doc.pages:
            for piece in split_text(page.text, chunk_size, overlap):
                chunks.append(Chunk(chunk_id=len(chunks), source=doc.name, page=page.page_number, text=piece))
    return chunks
