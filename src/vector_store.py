"""
A tiny in-memory vector store built on NumPy.

Each chunk is turned into an "embedding": a list of numbers that represents its
meaning. Texts with similar meaning have similar vectors. To find relevant chunks we
compare the question's vector with every chunk's vector using cosine similarity.

This is fast enough for thousands of chunks. For millions you would swap this class
for a vector database (FAISS, ChromaDB, ...) with the same add/search methods.
"""

from __future__ import annotations

import numpy as np

from .chunker import Chunk


def _normalize(matrix: np.ndarray) -> np.ndarray:
    """Scale each row to length 1, so a dot product equals cosine similarity."""
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0  # avoid dividing by zero
    return matrix / norms


class VectorStore:
    def __init__(self) -> None:
        self.chunks: list[Chunk] = []
        self._matrix: np.ndarray | None = None

    def __len__(self) -> int:
        return len(self.chunks)

    def add(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError("Each chunk needs exactly one embedding.")
        if not chunks:
            return
        new = _normalize(np.asarray(embeddings, dtype=np.float32))
        self._matrix = new if self._matrix is None else np.vstack([self._matrix, new])
        self.chunks.extend(chunks)

    def search(self, query_embedding: list[float], top_k: int = 5) -> list[tuple[Chunk, float]]:
        """Return the `top_k` most similar chunks with their similarity scores (-1 to 1)."""
        if self._matrix is None or not self.chunks:
            return []
        query = _normalize(np.asarray([query_embedding], dtype=np.float32))[0]
        scores = self._matrix @ query
        k = min(top_k, len(self.chunks))
        best = np.argsort(-scores)[:k]
        return [(self.chunks[i], float(scores[i])) for i in best]
