"""
GenAI StudyMate: AI-powered PDF study assistant.

Run with:  streamlit run app.py

How Streamlit works (for beginners): the whole script re-runs from top to bottom
every time you click something. Anything we need to remember between runs
(uploaded documents, chat history, quiz...) is stored in st.session_state.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import streamlit as st

from src import study_tools
from src.config import Settings, get_settings
from src.gemini_client import GeminiClient, GeminiError
from src.pdf_processor import PDFProcessingError, extract_pdf
from src.rag import answer_question, build_index

st.set_page_config(page_title="GenAI StudyMate", page_icon="📚", layout="wide")

# Results that belong to the current set of documents (cleared when files change).
DOC_RESULT_KEYS = ["store", "index_error", "messages", "summary", "topics", "quiz", "quiz_submitted", "interview"]


# ====================================================================
# Setup helpers
# ====================================================================


def load_css() -> None:
    css_file = Path(__file__).parent / "assets" / "styles.css"
    if css_file.exists():
        st.markdown(f"<style>{css_file.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


def init_state() -> None:
    defaults = {
        "documents": [],
        "files_key": None,
        "upload_errors": [],
        "store": None,
        "index_error": None,
        "messages": [],
        "summary": None,
        "topics": None,
        "quiz": None,
        "quiz_submitted": False,
        "quiz_round": 0,  # changes widget keys so a new quiz starts blank
        "interview": None,
        "uploader_round": 0,  # changes the uploader key to clear it
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


def reset_document_results() -> None:
    for key in DOC_RESULT_KEYS:
        st.session_state[key] = [] if key == "messages" else (False if key == "quiz_submitted" else None)


@st.cache_resource(show_spinner=False)
def get_client(api_key: str, chat_model: str, embedding_model: str, embedding_dim: int,
               fallback_model: str) -> GeminiClient:
    return GeminiClient(api_key, chat_model, embedding_model, embedding_dim, fallback_model=fallback_model)


def run_ai(task, spinner_text: str):
    """Run an AI task with a spinner; show a friendly error instead of crashing."""
    try:
        with st.spinner(spinner_text):
            return task()
    except GeminiError as exc:
        st.error(f"⚠️ {exc}")
    except Exception as exc:  # unexpected bug: show type only, never secrets
        st.error(f"⚠️ Something went wrong ({type(exc).__name__}). Please try again.")
    return None


# ====================================================================
# Sidebar
# ====================================================================


def render_sidebar(settings: Settings):
    with st.sidebar:
        st.markdown("## 📚 StudyMate")
        st.caption("Your AI study companion")

        # ---- API key status ----
        api_key = settings.api_key
        if api_key:
            st.success("Gemini API key loaded", icon="🔐")
        else:
            st.warning("No Gemini API key found", icon="🔑")
            with st.expander("How to add your key", expanded=True):
                st.markdown(
                    "1. Get a free key at [Google AI Studio](https://aistudio.google.com/apikey)\n"
                    "2. Copy `.env.example` to `.env`\n"
                    "3. Paste your key after `GEMINI_API_KEY=`\n"
                    "4. Restart the app"
                )
            session_key = st.text_input(
                "…or paste a key for this session only",
                type="password",
                help="Kept only in memory for this browser tab. Never saved to disk.",
            )
            api_key = session_key.strip() or None

        st.divider()

        # ---- Upload ----
        st.markdown("### 📄 Your notes")
        uploaded = st.file_uploader(
            "Upload PDF study notes",
            type=["pdf"],
            accept_multiple_files=True,
            key=f"uploader_{st.session_state.uploader_round}",
            help=f"Up to {settings.max_file_mb} MB per file.",
        )

        docs = st.session_state.documents
        if docs:
            pages = sum(len(d.pages) for d in docs)
            col1, col2 = st.columns(2)
            col1.metric("Files", len(docs))
            col2.metric("Pages", pages)
            if st.session_state.store is not None:
                st.caption(f"✅ Indexed into {len(st.session_state.store)} searchable chunks")

        st.divider()

        # ---- Preferences ----
        st.markdown("### ⚙️ Settings")
        detail = st.select_slider("Answer detail", ["Concise", "Balanced", "Detailed"], value="Balanced")
        top_k = st.slider("Sources per answer", 2, 10, settings.top_k,
                          help="How many note excerpts the AI reads before answering.")

        st.divider()
        if st.button("🗑️ Clear everything", use_container_width=True):
            st.session_state.documents = []
            st.session_state.files_key = None
            st.session_state.upload_errors = []
            st.session_state.uploader_round += 1
            reset_document_results()
            st.rerun()

        st.caption(f"Model: `{settings.chat_model}`")

    return api_key, uploaded, {"detail": detail, "top_k": top_k}


# ====================================================================
# Document processing
# ====================================================================


def process_uploads(uploaded, settings: Settings) -> None:
    """Extract text when the set of uploaded files changes."""
    if not uploaded:
        if st.session_state.files_key is not None:
            st.session_state.documents = []
            st.session_state.files_key = None
            st.session_state.upload_errors = []
            reset_document_results()
        return

    files_key = tuple((f.name, hashlib.md5(f.getvalue()).hexdigest()) for f in uploaded)
    if files_key == st.session_state.files_key:
        return  # same files as before: nothing to do

    documents, upload_errors = [], []
    with st.spinner("Reading your PDFs…"):
        for f in uploaded:
            try:
                documents.append(extract_pdf(f.getvalue(), f.name, settings.max_file_mb, settings.max_pages))
            except PDFProcessingError as exc:
                upload_errors.append(f"**{f.name}**: {exc}")

    st.session_state.documents = documents
    st.session_state.files_key = files_key
    st.session_state.upload_errors = upload_errors
    reset_document_results()


def ensure_index(client: GeminiClient | None, settings: Settings) -> None:
    """Build the search index once we have documents and an API key."""
    docs = st.session_state.documents
    if not docs or client is None or st.session_state.store is not None or st.session_state.index_error:
        return
    try:
        with st.spinner("Creating embeddings for smart search… (only once per upload)"):
            st.session_state.store = build_index(docs, client, settings.chunk_size, settings.chunk_overlap)
    except GeminiError as exc:
        st.session_state.index_error = str(exc)
    except Exception as exc:
        st.session_state.index_error = f"Indexing failed ({type(exc).__name__})."


# ====================================================================
# Main area
# ====================================================================


def render_header() -> None:
    st.markdown(
        """
        <div class="hero">
            <h1>📚 GenAI StudyMate</h1>
            <p>Upload your notes. Ask questions, get summaries, and practise with quizzes, all grounded in <b>your</b> PDFs.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_welcome() -> None:
    st.markdown("### 👋 Get started")
    cards = [
        ("📤", "Upload", "Add one or more PDF notes from the sidebar."),
        ("💬", "Ask", "Chat with your notes. Every answer cites its pages."),
        ("📝", "Summarise", "Chapter summaries and the most important topics."),
        ("✅", "Practise", "MCQs, true/false, short-answer and interview questions."),
    ]
    for col, (icon, title, text) in zip(st.columns(4), cards):
        col.markdown(f'<div class="feature-card"><div class="icon">{icon}</div><h4>{title}</h4><p>{text}</p></div>',
                     unsafe_allow_html=True)


def render_sources(sources: list[dict]) -> None:
    if not sources:
        return
    with st.expander(f"📄 Sources ({len(sources)})"):
        for i, s in enumerate(sources, start=1):
            st.markdown(f"**[Source {i}]** `{s['source']}`, **page {s['page']}** · relevance {s['score']:.0%}")
            excerpt = s["excerpt"] if len(s["excerpt"]) <= 400 else s["excerpt"][:400] + "…"
            st.markdown(f'<div class="excerpt">{_escape(excerpt)}</div>', unsafe_allow_html=True)


def _escape(text: str) -> str:
    import html
    return html.escape(text).replace("\n", "<br>")


def render_chat_tab(client: GeminiClient | None, prefs: dict) -> None:
    store = st.session_state.store
    if store is None:
        st.info("Add your Gemini API key to start chatting with your notes." if client is None
                else "Your notes are not indexed yet.")
        return

    top = st.columns([4, 1])
    top[0].caption("Ask anything about your notes. Answers are grounded in your PDFs, with page references.")
    if top[1].button("Clear chat", use_container_width=True, disabled=not st.session_state.messages):
        st.session_state.messages = []
        st.rerun()

    chat_box = st.container()
    with chat_box:
        if not st.session_state.messages:
            st.markdown('<div class="hint">💡 Try: <i>"Explain the main concept of chapter 1"</i> or '
                        '<i>"What are the differences between X and Y?"</i></div>', unsafe_allow_html=True)
        for msg in st.session_state.messages:
            with st.chat_message(msg["role"], avatar="🧑‍🎓" if msg["role"] == "user" else "🤖"):
                st.markdown(msg["content"])
                render_sources(msg.get("sources", []))

    question = st.chat_input("Ask a question about your notes…")
    if not question:
        return

    history = list(st.session_state.messages)
    st.session_state.messages.append({"role": "user", "content": question})
    with chat_box:
        with st.chat_message("user", avatar="🧑‍🎓"):
            st.markdown(question)
        with st.chat_message("assistant", avatar="🤖"):
            answer = run_ai(
                lambda: answer_question(question, store, client, top_k=prefs["top_k"],
                                        history=history, detail=prefs["detail"]),
                "Searching your notes…",
            )
            if answer is None:
                st.session_state.messages.pop()  # let the user try again
                return
            sources = [{"source": c.source, "page": c.page, "excerpt": c.text, "score": score}
                       for c, score in answer.sources]
            st.markdown(answer.text)
            render_sources(sources)
    st.session_state.messages.append({"role": "assistant", "content": answer.text, "sources": sources})


def render_summary_tab(client: GeminiClient | None) -> None:
    docs = st.session_state.documents
    _, truncated = study_tools.build_full_text(docs)
    if truncated:
        st.warning("Your notes are very long. Only the first part is used for summaries and quizzes.")

    col1, col2 = st.columns(2)
    if col1.button("📝 Generate chapter summaries", use_container_width=True, disabled=client is None, type="primary"):
        st.session_state.summary = run_ai(lambda: study_tools.generate_summary(docs, client), "Summarising chapters…")
    if col2.button("⭐ Find important topics", use_container_width=True, disabled=client is None):
        st.session_state.topics = run_ai(lambda: study_tools.generate_topics(docs, client), "Finding key topics…")

    if client is None:
        st.info("Add your Gemini API key to use study tools.")

    for key, title, filename in [("summary", "Chapter Summaries", "summary.md"),
                                 ("topics", "Important Topics", "important_topics.md")]:
        content = st.session_state[key]
        if content:
            with st.container(border=True):
                head = st.columns([4, 1])
                head[0].markdown(f"### {title}")
                head[1].download_button("⬇️ Download", content, file_name=filename,
                                        mime="text/markdown", key=f"dl_{key}", use_container_width=True)
                st.markdown(content)


def render_quiz_tab(client: GeminiClient | None) -> None:
    docs = st.session_state.documents
    with st.container(border=True):
        c1, c2, c3 = st.columns(3)
        quiz_type = c1.selectbox("Question type", ["Multiple choice", "True / False", "Short answer"])
        count = c2.slider("Number of questions", 3, 15, 5)
        difficulty = c3.selectbox("Difficulty", ["Easy", "Medium", "Hard"], index=1)
        if st.button("✨ Generate quiz", type="primary", disabled=client is None):
            items = run_ai(lambda: study_tools.generate_quiz(docs, client, quiz_type, count, difficulty),
                           "Writing your quiz…")
            if items:
                st.session_state.quiz = {"type": quiz_type, "items": items}
                st.session_state.quiz_submitted = False
                st.session_state.quiz_round += 1
    if client is None:
        st.info("Add your Gemini API key to generate quizzes.")

    quiz = st.session_state.quiz
    if not quiz:
        return

    items, round_id = quiz["items"], st.session_state.quiz_round
    with st.form(f"quiz_form_{round_id}"):
        for i, q in enumerate(items):
            st.markdown(f"**Q{i + 1}. {q['question']}**")
            if q["options"]:
                st.radio("Your answer", q["options"], index=None, key=f"q_{round_id}_{i}",
                         label_visibility="collapsed")
            else:
                st.text_area("Your answer", key=f"q_{round_id}_{i}", height=80, label_visibility="collapsed",
                             placeholder="Type your answer, then compare with the model answer")
            st.write("")
        if st.form_submit_button("Submit answers", type="primary"):
            st.session_state.quiz_submitted = True

    if st.session_state.quiz_submitted:
        render_quiz_results(items, round_id)

    st.download_button("⬇️ Download quiz with answers", study_tools.quiz_to_markdown(items, f"{quiz['type']} Quiz"),
                       file_name="quiz.md", mime="text/markdown")


def render_quiz_results(items: list[dict], round_id: int) -> None:
    scored = [q for q in items if q["options"]]
    correct = 0
    st.markdown("### 📊 Results")
    for i, q in enumerate(items):
        given = st.session_state.get(f"q_{round_id}_{i}")
        page = f" · 📄 page {q['page']}" if q.get("page") else ""
        if q["options"]:
            ok = given == q["answer"]
            correct += ok
            icon = "✅" if ok else "❌"
            with st.expander(f"{icon} Q{i + 1}. {q['question']}", expanded=not ok):
                st.markdown(f"**Your answer:** {given or '*(not answered)*'}  \n**Correct answer:** {q['answer']}{page}")
                if q.get("explanation"):
                    st.caption(q["explanation"])
        else:
            with st.expander(f"📝 Q{i + 1}. {q['question']}"):
                st.markdown(f"**Your answer:** {given or '*(not answered)*'}  \n**Model answer:** {q['answer']}{page}")
                if q.get("explanation"):
                    st.caption(q["explanation"])
    if scored:
        pct = correct / len(scored)
        st.metric("Score", f"{correct} / {len(scored)}", f"{pct:.0%}")
        if pct == 1:
            st.balloons()


def render_interview_tab(client: GeminiClient | None) -> None:
    docs = st.session_state.documents
    with st.container(border=True):
        c1, c2 = st.columns(2)
        level = c1.selectbox("Level", ["Beginner", "Intermediate", "Advanced"], index=1)
        count = c2.slider("Number of questions", 3, 15, 8, key="interview_count")
        if st.button("🎤 Generate interview questions", type="primary", disabled=client is None):
            items = run_ai(lambda: study_tools.generate_interview_questions(docs, client, count, level),
                           "Preparing interview questions…")
            if items:
                st.session_state.interview = items
    if client is None:
        st.info("Add your Gemini API key to generate interview questions.")

    items = st.session_state.interview
    if not items:
        return
    st.caption("Think about your answer first, then expand to compare.")
    badge = {"Easy": "🟢", "Medium": "🟡", "Hard": "🔴"}
    for i, q in enumerate(items, start=1):
        with st.expander(f"{badge.get(q['difficulty'], '⚪')} **{i}. {q['question']}**"):
            st.markdown(q["answer"])
            if q.get("page"):
                st.caption(f"📄 Based on page {q['page']}")
    st.download_button("⬇️ Download interview questions", study_tools.interview_to_markdown(items),
                       file_name="interview_questions.md", mime="text/markdown")


# ====================================================================
# Main
# ====================================================================


def main() -> None:
    load_css()
    init_state()
    settings = get_settings()

    api_key, uploaded, prefs = render_sidebar(settings)

    client = None
    if api_key:
        try:
            client = get_client(api_key, settings.chat_model, settings.embedding_model, settings.embedding_dim,
                                settings.fallback_model)
        except Exception:
            st.sidebar.error("Could not start the Gemini client. Check your API key.")

    render_header()
    process_uploads(uploaded, settings)

    for err in st.session_state.upload_errors:
        st.error(f"❌ {err}")
    for doc in st.session_state.documents:
        for warning in doc.warnings:
            st.warning(f"⚠️ **{doc.name}**: {warning}")

    if not st.session_state.documents:
        render_welcome()
        return

    ensure_index(client, settings)
    if st.session_state.index_error:
        st.error(f"⚠️ Could not index your notes: {st.session_state.index_error}")
        if st.button("🔄 Retry indexing"):
            st.session_state.index_error = None
            st.rerun()

    chat_tab, summary_tab, quiz_tab, interview_tab = st.tabs(
        ["💬 Chat", "📝 Summary & Topics", "✅ Quiz", "🎤 Interview Prep"]
    )
    with chat_tab:
        render_chat_tab(client, prefs)
    with summary_tab:
        render_summary_tab(client)
    with quiz_tab:
        render_quiz_tab(client)
    with interview_tab:
        render_interview_tab(client)


main()
