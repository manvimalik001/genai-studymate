# 📚 GenAI StudyMate: AI-Powered PDF Study Assistant

Upload your PDF study notes and turn them into an interactive study partner. Ask questions
and get answers **grounded in your own notes, with page references**. Generate chapter
summaries, key topics, quizzes and interview questions in one click.

Built with **Python**, **Streamlit**, **PyPDF** and **Google Gemini**, using
**Retrieval-Augmented Generation (RAG)**.

---

## ✨ Features

| Feature | Description |
|---|---|
| 📤 **PDF upload** | Upload one or more PDFs; text is extracted page by page with PyPDF |
| 💬 **Chat with your notes (RAG)** | Answers come only from your notes, with `[Source N]` citations |
| 📄 **Source excerpts** | Each answer shows the file name, page number and the exact passage used |
| 📝 **Chapter summaries** | Section-by-section summaries with page ranges and a quick-revision list |
| ⭐ **Important topics** | Ranked key topics with "why it matters" and likely exam focus |
| ✅ **Quizzes** | Interactive MCQ, true/false and short-answer quizzes with scoring and explanations |
| 🎤 **Interview prep** | Interview/viva questions with model answers by difficulty |
| ⬇️ **Downloads** | Export summaries, quizzes and questions as Markdown |
| 🛡️ **Robust error handling** | Empty, scanned, encrypted, corrupted or non-PDF files; missing or invalid keys; rate limits; network failures |
| 🔐 **Secure by design** | API key read from environment variables only; `.env` is git-ignored |

---

## 🏗️ Architecture

```
                 ┌──────────────── Indexing (once per upload) ────────────────┐
  PDF upload ──► │ pdf_processor ──► chunker ──► Gemini embeddings ──► VectorStore │
                 │ (PyPDF, per page)  (overlapping chunks      (NumPy cosine      │
                 │                     with page numbers)       similarity)        │
                 └────────────────────────────────────────────────────────────┘

                 ┌──────────────── Question answering (RAG) ─────────────────┐
  Question ────► │ embed question ──► top-k similar chunks ──► Gemini answers   │ ──► Answer
                 │                                              using ONLY those │     + sources
                 │                                              chunks           │     (page refs)
                 └────────────────────────────────────────────────────────────┘

  Study tools ─► full text with [file - Page N] markers ──► Gemini (JSON for quizzes) ──► UI
```

### Project structure

```
genai-studymate/
├── app.py                 # Streamlit UI: sidebar, tabs, chat, quiz
├── src/
│   ├── config.py          # Settings and API key from environment variables
│   ├── pdf_processor.py   # PDF validation and text extraction (PyPDF)
│   ├── chunker.py         # Overlapping text chunks that keep page numbers
│   ├── vector_store.py    # In-memory NumPy vector search
│   ├── gemini_client.py   # Gemini wrapper: retries and friendly errors
│   ├── rag.py             # Retrieval + grounded answer generation
│   ├── study_tools.py     # Summaries, topics, quizzes, interview questions
│   └── prompts.py         # All prompt templates
├── assets/styles.css      # Custom UI styling
├── .streamlit/config.toml # Theme
├── tests/test_core.py     # Offline unit tests
├── requirements.txt
├── requirements-dev.txt
├── .env.example           # Template for your .env (no real secrets)
└── .gitignore
```

---

## 🚀 Installation (Windows)

**Prerequisites:** [Python 3.10+](https://www.python.org/downloads/) and a free
[Gemini API key](https://aistudio.google.com/apikey).

Open **PowerShell** in the project folder and run:

```powershell
# 1. Create a virtual environment (an isolated place for this project's packages)
python -m venv venv

# 2. Activate it (you'll see (venv) at the start of the prompt)
.\venv\Scripts\Activate.ps1

# 3. Install dependencies
pip install -r requirements.txt

# 4. Create your private .env file from the template
copy .env.example .env

# 5. Open .env and paste your key after GEMINI_API_KEY=
notepad .env
```

> **"running scripts is disabled on this system"?** Run this once, then retry step 2:
> `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`
>
> **Using Command Prompt (cmd) instead?** Activate with `venv\Scripts\activate.bat`.

<details>
<summary>macOS / Linux</summary>

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # then edit .env
```
</details>

---

## ▶️ Running the app

```powershell
.\venv\Scripts\Activate.ps1
streamlit run app.py
```

Your browser opens at **http://localhost:8501**. Press `Ctrl + C` in the terminal to stop.

## 🧪 Running the tests

```powershell
pip install -r requirements-dev.txt
python -m pytest
```

The tests run offline. They need no API key.

---

## ⚙️ Configuration

All settings live in `.env` (see `.env.example`):

| Variable | Default | Purpose |
|---|---|---|
| `GEMINI_API_KEY` | *(required)* | Your Gemini API key |
| `GEMINI_CHAT_MODEL` | `gemini-3.8-flash` | Model used for answers and study tools |
| `GEMINI_FALLBACK_MODEL` | `gemini-2.5-flash` | Used automatically if the main model is overloaded or unavailable |
| `GEMINI_EMBEDDING_MODEL` | `gemini-embedding-001` | Model used for embeddings |
| `MAX_FILE_SIZE_MB` | `20` | Maximum PDF size |
| `MAX_PAGES` | `300` | Maximum pages processed per PDF |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `1000` / `200` | Chunk length and overlap in characters |
| `TOP_K` | `5` | Default number of excerpts used per answer |

If you see *"model was not found"*, Google has renamed or retired that model. Pick a
current one from the [Gemini models page](https://ai.google.dev/gemini-api/docs/models)
and set it in `.env`.

---

## 🔐 Security

- The API key is **never** in the source code. It is read from `.env`, an environment variable or Streamlit secrets.
- `.env` and `.streamlit/secrets.toml` are listed in `.gitignore`, so they are never committed.
- Uploaded PDFs are processed **in memory only** and are never saved to disk.
- Error messages shown in the app never include the key.

## ☁️ Deploying to Streamlit Community Cloud (optional)

1. Push this repo to GitHub.
2. On [share.streamlit.io](https://share.streamlit.io), create an app from your repo with `app.py` as the entry point.
3. Under **Settings → Secrets**, add: `GEMINI_API_KEY = "your-key"`

---

## 🧩 Limitations and ideas

- Scanned or image-only PDFs need OCR, which is not supported yet.
- The vector index lives in memory and is rebuilt when files change. Swap `VectorStore` for FAISS or ChromaDB to make it persistent.
- Ideas: flashcards with spaced repetition, OCR support, multi-language answers, saved study sessions.

## 📄 License

[MIT](LICENSE)
