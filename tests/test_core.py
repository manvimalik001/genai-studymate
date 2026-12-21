"""
Offline tests: no API key or internet needed.
Run with:  python -m pytest
"""

import io

import pytest
from pypdf import PdfWriter

from src.chunker import chunk_documents, split_text
from src.gemini_client import GeminiError
from src.pdf_processor import Document, PageText, PDFProcessingError, extract_pdf
from src.study_tools import build_full_text, parse_json_list, validate_quiz_items
from src.vector_store import VectorStore


# ---------- chunker ----------

def test_split_text_respects_size_and_overlap():
    text = " ".join(f"word{i}" for i in range(500))
    pieces = split_text(text, chunk_size=200, overlap=50)
    assert len(pieces) > 1
    assert all(len(p) <= 200 for p in pieces)
    # Overlap: the end of one chunk appears at the start of the next.
    assert pieces[0].split()[-1] in pieces[1]


def test_split_text_empty_and_invalid():
    assert split_text("   ") == []
    with pytest.raises(ValueError):
        split_text("abc", chunk_size=100, overlap=100)


def test_chunks_keep_page_numbers():
    doc = Document("notes.pdf", [PageText(1, "alpha " * 50), PageText(4, "beta " * 50)], total_pages=4)
    chunks = chunk_documents([doc], chunk_size=100, overlap=20)
    assert {c.page for c in chunks} == {1, 4}
    assert all(c.source == "notes.pdf" for c in chunks)
    assert [c.chunk_id for c in chunks] == list(range(len(chunks)))


# ---------- vector store ----------

def test_vector_store_returns_most_similar_first():
    doc = Document("n.pdf", [PageText(1, "a"), PageText(2, "b"), PageText(3, "c")], total_pages=3)
    chunks = chunk_documents([doc])
    store = VectorStore()
    store.add(chunks, [[1, 0], [0, 1], [0.7, 0.7]])
    results = store.search([1, 0.1], top_k=2)
    assert [c.page for c, _ in results] == [1, 3]
    assert results[0][1] > results[1][1]


def test_vector_store_empty():
    assert VectorStore().search([1, 0]) == []


# ---------- PDF validation ----------

def _blank_pdf() -> bytes:
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


def test_rejects_non_pdf_extension():
    with pytest.raises(PDFProcessingError, match="Unsupported"):
        extract_pdf(b"hello", "notes.docx")


def test_rejects_empty_file():
    with pytest.raises(PDFProcessingError, match="empty"):
        extract_pdf(b"", "notes.pdf")


def test_rejects_renamed_file():
    with pytest.raises(PDFProcessingError, match="not a valid PDF"):
        extract_pdf(b"just some text", "fake.pdf")


def test_rejects_pdf_without_text():
    with pytest.raises(PDFProcessingError, match="No readable text"):
        extract_pdf(_blank_pdf(), "scanned.pdf")


# ---------- study tools helpers ----------

def test_parse_json_list_handles_fences_and_wrappers():
    assert parse_json_list('```json\n[{"a": 1}]\n```') == [{"a": 1}]
    assert parse_json_list('{"questions": [{"a": 2}]}') == [{"a": 2}]
    with pytest.raises(GeminiError):
        parse_json_list("not json at all")


def test_validate_quiz_items_drops_bad_questions():
    items = [
        {"question": "Q1", "options": ["a", "b", "c", "d"], "answer_index": 2, "page": "3"},
        {"question": "Q2", "options": ["a", "b"], "answer_index": 0},  # wrong option count
        {"question": "Q3", "options": ["a", "b", "c", "d"], "answer_index": 9},  # bad index
    ]
    clean = validate_quiz_items(items, "Multiple choice")
    assert len(clean) == 1
    assert clean[0]["answer"] == "c" and clean[0]["page"] == 3


def test_gemini_client_retries_then_reports_friendly_errors(monkeypatch):
    from google.genai import errors

    from src import gemini_client

    monkeypatch.setattr(gemini_client.time, "sleep", lambda _s: None)
    client = gemini_client.GeminiClient("fake-key", "chat", "embed")

    calls = []

    def flaky():
        calls.append(1)
        if len(calls) < 3:
            raise errors.APIError(503, {"error": {"message": "overloaded"}})
        return "ok"

    assert client._call(flaky) == "ok" and len(calls) == 3  # retried twice, then succeeded

    def bad_key():
        raise errors.APIError(400, {"error": {"message": "API key not valid."}})

    with pytest.raises(GeminiError, match="invalid"):
        client._call(bad_key)

    def offline():
        raise ConnectionError("no internet")

    with pytest.raises(GeminiError, match="Network"):
        client._call(offline)


def test_generate_switches_to_fallback_model_when_overloaded(monkeypatch):
    from types import SimpleNamespace

    from google.genai import errors

    from src import gemini_client

    monkeypatch.setattr(gemini_client.time, "sleep", lambda _s: None)
    client = gemini_client.GeminiClient("fake-key", "busy-model", "embed", fallback_model="backup-model")
    used = []

    def fake_generate(model, contents, config):
        used.append(model)
        if model == "busy-model":
            raise errors.APIError(503, {"error": {"message": "high demand"}})
        return SimpleNamespace(text="answer from backup")

    monkeypatch.setattr(client._client.models, "generate_content", fake_generate)
    assert client.generate("hi") == "answer from backup"
    assert used[-1] == "backup-model" and "busy-model" in used


def test_rag_pipeline_with_fake_gemini():
    from src.rag import answer_question, build_index

    class FakeGemini:
        def embed(self, texts, task_type):
            # 2-D "meaning": does the text mention photosynthesis or not?
            return [[1.0, 0.0] if "photosynthesis" in t.lower() else [0.0, 1.0] for t in texts]

        def generate(self, prompt, **kwargs):
            assert "[Source 1: bio.pdf, page 2]" in prompt  # best chunk is passed to the model
            return "Plants make food from light [Source 1]."

    doc = Document("bio.pdf", [PageText(1, "Cells divide by mitosis."),
                               PageText(2, "Photosynthesis converts light into energy.")], total_pages=2)
    fake = FakeGemini()
    store = build_index([doc], fake, chunk_size=500, overlap=50)
    answer = answer_question("What is photosynthesis?", store, fake, top_k=1)
    assert answer.sources[0][0].page == 2
    assert "[Source 1]" in answer.text


def test_build_full_text_adds_markers_and_truncates():
    doc = Document("n.pdf", [PageText(1, "x" * 100), PageText(2, "y" * 100)], total_pages=2)
    text, truncated = build_full_text([doc], max_chars=10_000)
    assert "[n.pdf - Page 2]" in text and not truncated
    _, truncated = build_full_text([doc], max_chars=150)
    assert truncated
