"""
One small wrapper around the Google Gen AI SDK.

All Gemini calls go through here, so error handling lives in one place:
  * temporary problems (rate limits, server hiccups, network) are retried with backoff
  * every failure becomes a GeminiError with a friendly message for the UI
"""

from __future__ import annotations

import time
from typing import Callable, TypeVar

from google import genai
from google.genai import errors, types

T = TypeVar("T")

_RETRYABLE_CODES = {429, 500, 502, 503, 504}
_EMBED_BATCH_SIZE = 100  # max texts per embedding request


def _is_network_error(exc: Exception) -> bool:
    """True for connection/timeout errors, whichever HTTP library the SDK uses
    (httpx, httpx2, requests...), so we don't depend on one specific library."""
    if isinstance(exc, (ConnectionError, TimeoutError)):
        return True
    network_libs = ("httpx", "httpx2", "requests", "urllib3", "aiohttp")
    return any(
        cls.__module__.split(".")[0] in network_libs
        and any(word in cls.__name__ for word in ("Connect", "Timeout", "Network", "Transport"))
        for cls in type(exc).__mro__
    )


class GeminiError(Exception):
    """An AI error with a message that is safe to show users (never contains the key)."""

    def __init__(self, message: str, *, can_fallback: bool = False) -> None:
        super().__init__(message)
        self.can_fallback = can_fallback  # True if another model might succeed


def _friendly_message(exc: errors.APIError) -> str:
    code = exc.code or 0
    detail = (exc.message or "").lower()
    if code == 400 and "api key" in detail:
        return "Your Gemini API key is invalid. Check GEMINI_API_KEY in your .env file."
    if code in (401, 403):
        return "Gemini rejected the API key (no permission). Check the key and that the API is enabled."
    if code == 404:
        return (
            "The Gemini model was not found. It may have been renamed or retired. "
            "Set GEMINI_CHAT_MODEL / GEMINI_EMBEDDING_MODEL in .env to a current model."
        )
    if code == 429:
        return "Gemini rate limit or quota reached. Wait a minute and try again."
    if code >= 500:
        return "The Gemini service is temporarily unavailable. Please try again shortly."
    return f"Gemini API error ({code}): {exc.message}"


class GeminiClient:
    def __init__(
        self,
        api_key: str,
        chat_model: str,
        embedding_model: str,
        embedding_dim: int = 768,
        max_retries: int = 3,
        fallback_model: str | None = None,
    ) -> None:
        if not api_key:
            raise GeminiError("No Gemini API key configured.")
        self._client = genai.Client(api_key=api_key)
        self.chat_model = chat_model
        # Used automatically if the main model is overloaded or unavailable.
        self.fallback_model = fallback_model if fallback_model and fallback_model != chat_model else None
        self.embedding_model = embedding_model
        self.embedding_dim = embedding_dim
        self.max_retries = max_retries

    # ---------- public API ----------

    def generate(
        self,
        prompt: str,
        *,
        system_instruction: str | None = None,
        temperature: float = 0.3,
        json_output: bool = False,
    ) -> str:
        """Ask Gemini a question and return its text reply."""
        config = types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=temperature,
            response_mime_type="application/json" if json_output else None,
        )
        models = [self.chat_model] + ([self.fallback_model] if self.fallback_model else [])
        for i, model in enumerate(models):
            try:
                response = self._call(
                    lambda m=model: self._client.models.generate_content(model=m, contents=prompt, config=config)
                )
                break
            except GeminiError as exc:
                # Overloaded, rate-limited or missing model: try the fallback model, if any.
                if exc.can_fallback and i < len(models) - 1:
                    continue
                raise
        text = (response.text or "").strip()
        if not text:
            raise GeminiError(
                "Gemini returned an empty response (it may have been blocked by safety filters). "
                "Try rephrasing your request."
            )
        return text

    def embed(self, texts: list[str], *, task_type: str) -> list[list[float]]:
        """Turn texts into embedding vectors.
        task_type is "RETRIEVAL_DOCUMENT" for chunks and "RETRIEVAL_QUERY" for questions."""
        config = types.EmbedContentConfig(task_type=task_type, output_dimensionality=self.embedding_dim)
        vectors: list[list[float]] = []
        for start in range(0, len(texts), _EMBED_BATCH_SIZE):
            batch = texts[start : start + _EMBED_BATCH_SIZE]
            result = self._call(
                lambda b=batch: self._client.models.embed_content(model=self.embedding_model, contents=b, config=config)
            )
            vectors.extend(list(e.values) for e in (result.embeddings or []))
        if len(vectors) != len(texts):
            raise GeminiError("Gemini returned an unexpected number of embeddings. Please try again.")
        return vectors

    # ---------- internals ----------

    def _call(self, fn: Callable[[], T]) -> T:
        """Run an API call, retrying temporary failures (wait 2s, 4s, ...)."""
        delay = 2.0
        for attempt in range(1, self.max_retries + 1):
            last_attempt = attempt == self.max_retries
            try:
                return fn()
            except errors.APIError as exc:
                if exc.code in _RETRYABLE_CODES and not last_attempt:
                    time.sleep(delay)
                    delay *= 2
                    continue
                can_fallback = exc.code in _RETRYABLE_CODES or exc.code == 404
                raise GeminiError(_friendly_message(exc), can_fallback=can_fallback) from exc
            except Exception as exc:
                if not _is_network_error(exc):
                    raise
                if not last_attempt:
                    time.sleep(delay)
                    delay *= 2
                    continue
                raise GeminiError("Network error: could not reach Gemini. Check your internet connection.") from exc
        raise GeminiError("Gemini request failed.")  # not reached; keeps type checkers happy
