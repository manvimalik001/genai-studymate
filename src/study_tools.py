"""
Summaries, important topics, quizzes and interview questions.

These tools need the *whole* document, not a few chunks, so we send the full text
(with [file - Page N] markers so Gemini can give page references). Gemini Flash
models have a very large context window. As a safety net we cap the text length.

Quizzes and interview questions are requested as JSON so the app can make them
interactive. The parse_* / validate_* helpers clean whatever comes back.
"""

from __future__ import annotations

import json
import re

from . import prompts
from .gemini_client import GeminiClient, GeminiError
from .pdf_processor import Document

MAX_CONTEXT_CHARS = 300_000  # about 75k tokens


def build_full_text(documents: list[Document], max_chars: int = MAX_CONTEXT_CHARS) -> tuple[str, bool]:
    """Join all pages with page markers. Returns (text, was_truncated)."""
    parts: list[str] = []
    total = 0
    for doc in documents:
        for page in doc.pages:
            block = f"[{doc.name} - Page {page.page_number}]\n{page.text}\n"
            if total + len(block) > max_chars:
                return "\n".join(parts), True
            parts.append(block)
            total += len(block)
    return "\n".join(parts), False


# ---------------- JSON helpers (no API needed, unit-tested) ----------------


def parse_json_list(raw: str) -> list[dict]:
    """Parse a JSON list from a model reply, tolerating ```json fences or a wrapping object."""
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip())
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\[.*\]", cleaned, re.DOTALL)  # last resort: find the [...] part
        if not match:
            raise GeminiError("The AI response was not in the expected format. Please try again.")
        try:
            data = json.loads(match.group(0))
        except json.JSONDecodeError as exc:
            raise GeminiError("The AI response was not in the expected format. Please try again.") from exc
    if isinstance(data, dict):  # e.g. {"questions": [...]}
        data = next((v for v in data.values() if isinstance(v, list)), [])
    if not isinstance(data, list):
        raise GeminiError("The AI response was not a list of questions. Please try again.")
    return [item for item in data if isinstance(item, dict)]


def _page(value) -> int | None:
    try:
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def validate_quiz_items(items: list[dict], quiz_type: str) -> list[dict]:
    """Keep only well-formed questions, in one consistent shape."""
    clean: list[dict] = []
    for item in items:
        question = str(item.get("question", "")).strip()
        if not question:
            continue
        explanation = str(item.get("explanation", "")).strip()
        page = _page(item.get("page"))

        if quiz_type == "Short answer":
            answer = str(item.get("answer", "")).strip()
            if answer:
                clean.append({"question": question, "options": [], "answer_index": None,
                              "answer": answer, "explanation": explanation, "page": page})
            continue

        options = [str(o).strip() for o in item.get("options") or [] if str(o).strip()]
        expected = 2 if quiz_type == "True / False" else 4
        try:
            answer_index = int(item.get("answer_index"))
        except (TypeError, ValueError):
            continue
        if len(options) != expected or not 0 <= answer_index < expected:
            continue
        clean.append({"question": question, "options": options, "answer_index": answer_index,
                      "answer": options[answer_index], "explanation": explanation, "page": page})
    return clean


def validate_interview_items(items: list[dict]) -> list[dict]:
    clean = []
    for item in items:
        question = str(item.get("question", "")).strip()
        answer = str(item.get("answer", "")).strip()
        if question and answer:
            clean.append({"question": question, "answer": answer,
                          "difficulty": str(item.get("difficulty", "")).strip() or "Medium",
                          "page": _page(item.get("page"))})
    return clean


# ---------------- Generators (call Gemini) ----------------


def generate_summary(documents: list[Document], client: GeminiClient) -> str:
    text, _ = build_full_text(documents)
    return client.generate(prompts.SUMMARY_PROMPT.format(text=text), system_instruction=prompts.STUDY_SYSTEM)


def generate_topics(documents: list[Document], client: GeminiClient) -> str:
    text, _ = build_full_text(documents)
    return client.generate(prompts.TOPICS_PROMPT.format(text=text), system_instruction=prompts.STUDY_SYSTEM)


def generate_quiz(documents: list[Document], client: GeminiClient, quiz_type: str, n: int, difficulty: str) -> list[dict]:
    text, _ = build_full_text(documents)
    prompt = prompts.QUIZ_PROMPTS[quiz_type].format(n=n, difficulty=difficulty.lower()) + prompts.QUIZ_SUFFIX.format(text=text)
    raw = client.generate(prompt, system_instruction=prompts.STUDY_SYSTEM, temperature=0.5, json_output=True)
    items = validate_quiz_items(parse_json_list(raw), quiz_type)
    if not items:
        raise GeminiError("The AI did not return any usable questions. Please try again.")
    return items[:n]


def generate_interview_questions(documents: list[Document], client: GeminiClient, n: int, level: str) -> list[dict]:
    text, _ = build_full_text(documents)
    prompt = prompts.INTERVIEW_PROMPT.format(n=n, level=level.lower(), text=text)
    raw = client.generate(prompt, system_instruction=prompts.STUDY_SYSTEM, temperature=0.5, json_output=True)
    items = validate_interview_items(parse_json_list(raw))
    if not items:
        raise GeminiError("The AI did not return any usable questions. Please try again.")
    return items[:n]


# ---------------- Markdown export (for download buttons) ----------------


def _page_ref(page: int | None) -> str:
    return f" *(page {page})*" if page else ""


def quiz_to_markdown(items: list[dict], title: str = "Quiz") -> str:
    lines = [f"# {title}\n"]
    for i, q in enumerate(items, start=1):
        lines.append(f"**Q{i}. {q['question']}**{_page_ref(q.get('page'))}\n")
        for j, option in enumerate(q["options"]):
            lines.append(f"- {chr(65 + j)}. {option}")
        lines.append(f"\n**Answer:** {q['answer']}")
        if q.get("explanation"):
            lines.append(f"\n*Explanation:* {q['explanation']}")
        lines.append("\n---\n")
    return "\n".join(lines)


def interview_to_markdown(items: list[dict]) -> str:
    lines = ["# Interview Questions\n"]
    for i, q in enumerate(items, start=1):
        lines.append(f"## {i}. {q['question']}  `{q['difficulty']}`{_page_ref(q.get('page'))}\n")
        lines.append(f"{q['answer']}\n")
    return "\n".join(lines)
