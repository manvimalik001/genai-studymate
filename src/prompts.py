"""
All prompt templates in one place, so they're easy to read and improve.
Placeholders like {context} are filled in with str.format().
"""

# ---------------- Chat (RAG) ----------------

RAG_SYSTEM = """You are StudyMate, a friendly and precise study assistant.
Answer ONLY using the provided study-note excerpts.
Rules:
- If the excerpts don't contain the answer, say clearly: "I couldn't find this in your notes." \
You may then add a short general hint, clearly labelled as "General knowledge".
- Cite the excerpts you used inline like [Source 1] or [Source 2, Source 4].
- Use Markdown: short paragraphs, bullet points, **bold** key terms.
- Never invent page numbers or facts."""

RAG_ANSWER = """Recent conversation (for context only):
{history}

Study-note excerpts:
{context}

Answer style: {detail}

Student's question: {question}"""

DETAIL_STYLES = {
    "Concise": "2-4 sentences, straight to the point.",
    "Balanced": "A clear explanation with key points, as long as needed but no padding.",
    "Detailed": "A thorough explanation with examples and step-by-step reasoning where useful.",
}

# ---------------- Study tools ----------------

STUDY_SYSTEM = """You are an expert teacher who creates study material strictly from the
student's notes. Each part of the notes starts with a marker like [file.pdf - Page 3].
Use those markers to give page references. Do not add facts that are not in the notes."""

SUMMARY_PROMPT = """Create chapter-wise summaries of the study notes below.

Format (Markdown):
## <Chapter or section title>  *(pages X-Y)*
- 3-6 bullet points with the most important ideas
- **Bold** the key terms

If the notes have no clear chapters, group them into logical sections.
Finish with a "## Quick Revision" section: 5 one-line takeaways.

STUDY NOTES:
{text}"""

TOPICS_PROMPT = """List the most important topics a student must know from the notes below.

Format (Markdown):
### 1. <Topic name>  *(page X)*
**Why it matters:** one sentence.
**Key points:** 2-4 bullets.

Order topics from most to least important. Give 8-15 topics.
End with "## Likely Exam Focus": 3-5 bullets.

STUDY NOTES:
{text}"""

QUIZ_PROMPTS = {
    "Multiple choice": """Create {n} {difficulty} multiple-choice questions from the notes below.
Each question has exactly 4 options and exactly one correct option.
Return a JSON list. Each item:
{{"question": str, "options": [4 strings], "answer_index": int 0-3, "explanation": str, "page": int or null}}""",
    "True / False": """Create {n} {difficulty} true/false statements from the notes below
(mix true and false statements).
Return a JSON list. Each item:
{{"question": str, "options": ["True", "False"], "answer_index": 0 for True or 1 for False, "explanation": str, "page": int or null}}""",
    "Short answer": """Create {n} {difficulty} short-answer questions from the notes below.
Return a JSON list. Each item:
{{"question": str, "options": [], "answer_index": null, "answer": "model answer in 1-3 sentences", "explanation": str, "page": int or null}}""",
}

QUIZ_SUFFIX = """
"page" is the page number from the [file - Page N] marker where the answer is found.
Return ONLY the JSON list.

STUDY NOTES:
{text}"""

INTERVIEW_PROMPT = """Create {n} {level} interview / viva questions based on the notes below.
Mix conceptual, application and "explain the difference" questions.
Return a JSON list. Each item:
{{"question": str, "answer": "strong model answer, 3-6 sentences", "difficulty": "Easy"|"Medium"|"Hard", "page": int or null}}
Return ONLY the JSON list.

STUDY NOTES:
{text}"""
