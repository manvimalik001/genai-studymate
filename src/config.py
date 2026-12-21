"""
Loads all settings from environment variables.

The API key is read from (in order):
  1. A real environment variable / the local .env file
  2. Streamlit secrets (.streamlit/secrets.toml), used when deploying to Streamlit Cloud

The key is NEVER written in the code. If it is missing, `api_key` is None and the
app shows setup instructions instead of crashing.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv

# Read the .env file (if it exists) into environment variables.
load_dotenv()

# The example value from .env.example, which we treat as "no key".
_PLACEHOLDER_KEYS = {"", "your_gemini_api_key_here"}


def _read_value(name: str) -> str | None:
    """Return a setting from the environment, or from Streamlit secrets."""
    value = os.getenv(name)
    if value and value.strip():
        return value.strip()
    try:
        import streamlit as st

        if name in st.secrets:
            return str(st.secrets[name]).strip()
    except Exception:  # No secrets.toml file, or not running inside Streamlit.
        pass
    return None


def _read_int(name: str, default: int, minimum: int = 1) -> int:
    """Read a whole number, falling back to the default if it's missing or invalid."""
    raw = _read_value(name)
    try:
        return max(minimum, int(raw)) if raw else default
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    api_key: str | None
    chat_model: str
    fallback_model: str
    embedding_model: str
    embedding_dim: int
    max_file_mb: int
    max_pages: int
    chunk_size: int
    chunk_overlap: int
    top_k: int


def get_settings() -> Settings:
    """Build a Settings object from the environment."""
    api_key = _read_value("GEMINI_API_KEY")
    if api_key in _PLACEHOLDER_KEYS:
        api_key = None

    chunk_size = _read_int("CHUNK_SIZE", 1000, minimum=200)
    # Overlap must be smaller than the chunk itself.
    chunk_overlap = min(_read_int("CHUNK_OVERLAP", 200, minimum=0), chunk_size // 2)

    return Settings(
        api_key=api_key,
        chat_model=_read_value("GEMINI_CHAT_MODEL") or "gemini-3.8-flash",
        fallback_model=_read_value("GEMINI_FALLBACK_MODEL") or "gemini-2.5-flash",
        embedding_model=_read_value("GEMINI_EMBEDDING_MODEL") or "gemini-embedding-001",
        embedding_dim=_read_int("EMBEDDING_DIM", 768, minimum=64),
        max_file_mb=_read_int("MAX_FILE_SIZE_MB", 20),
        max_pages=_read_int("MAX_PAGES", 300),
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        top_k=_read_int("TOP_K", 5),
    )
