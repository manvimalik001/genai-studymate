"""
Retrieval-Augmented Generation (RAG).

  build_index():     chunks -> embeddings -> VectorStore            (once per upload)
  answer_question(): question -> find similar chunks -> Gemini answers using
                     ONLY those chunks -> answer + sources        (every question)
"""

from __future__ import annotations

from dataclasses import dataclass

from . import prompts
from .chunker import Chunk, chunk_documents
from .gemini_client import GeminiClient
from .pdf_processor import Document
from .vector_store import VectorStore


@dataclass
class Answer:
    text: str
    sources: list[tuple[Chunk, float]]


def build_index(documents: list[Document], client: GeminiClient, chunk_size: int, overlap: int) -> VectorStore:
    chunks = chunk_documents(documents, chunk_size, overlap)
    if not chunks:
        raise ValueError("No text to index.")
    embeddings = client.embed([c.text for c in chunks], task_type="RETRIEVAL_DOCUMENT")
    store = VectorStore()
    store.add(chunks, embeddings)
    return store


def format_context(results: list[tuple[Chunk, float]]) -> str:
    blocks = [
        f"[Source {i}: {chunk.source}, page {chunk.page}]\n{chunk.text}"
        for i, (chunk, _score) in enumerate(results, start=1)
    ]
    return "\n\n---\n\n".join(blocks)


def _format_history(history: list[dict], max_turns: int = 4) -> str:
    recent = history[-max_turns * 2 :]
    if not recent:
        return "(none)"
    return "\n".join(f"{m['role'].title()}: {m['content'][:500]}" for m in recent)


def answer_question(
    question: str,
    store: VectorStore,
    client: GeminiClient,
    *,
    top_k: int = 5,
    history: list[dict] | None = None,
    detail: str = "Balanced",
) -> Answer:
    history = history or []

    # Short follow-ups ("explain more", "why?") retrieve poorly on their own,
    # so we add the previous user question to the search query.
    search_query = question
    previous_questions = [m["content"] for m in history if m["role"] == "user"]
    if previous_questions and len(question.split()) < 6:
        search_query = f"{previous_questions[-1]} {question}"

    query_vector = client.embed([search_query], task_type="RETRIEVAL_QUERY")[0]
    results = store.search(query_vector, top_k=top_k)

    prompt = prompts.RAG_ANSWER.format(
        history=_format_history(history),
        context=format_context(results) or "(no excerpts found)",
        detail=prompts.DETAIL_STYLES.get(detail, prompts.DETAIL_STYLES["Balanced"]),
        question=question,
    )
    text = client.generate(prompt, system_instruction=prompts.RAG_SYSTEM, temperature=0.2)
    return Answer(text=text, sources=results)
