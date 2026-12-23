"""Local embedding helpers using sentence-transformers (no API key required)."""

from __future__ import annotations

import logging
import threading
from typing import Any

logger = logging.getLogger(__name__)

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

_model: Any | None = None
_model_lock = threading.Lock()


def _get_model() -> Any | None:
    """Create/reuse the local sentence-transformers model."""
    global _model

    if _model is not None:
        return _model

    with _model_lock:
        if _model is not None:
            return _model

        try:
            from sentence_transformers import SentenceTransformer
        except ImportError:
            logger.error(
                "sentence-transformers is not installed. Install it to enable embeddings."
            )
            return None

        try:
            # The local copy skips slow Hub checks; the first run falls through to a download.
            _model = SentenceTransformer(EMBEDDING_MODEL, local_files_only=True)
        except Exception:
            try:
                _model = SentenceTransformer(EMBEDDING_MODEL)
            except Exception as exc:  # pragma: no cover - depends on model download/cache
                logger.error("Failed to load embedding model '%s': %s", EMBEDDING_MODEL, exc)
                return None

    return _model


def _embed(text: str) -> list[float]:
    """Generate a normalized embedding vector for text."""
    if not isinstance(text, str):
        logger.error("Embedding input must be a string.")
        return []

    cleaned_text = text.strip()
    if not cleaned_text:
        return []

    model = _get_model()
    if model is None:
        return []

    try:
        vector = model.encode(cleaned_text, normalize_embeddings=True, show_progress_bar=False)
    except Exception as exc:  # pragma: no cover - depends on runtime environment
        logger.error("Embedding error: %s", exc)
        return []

    return [float(value) for value in vector]


def get_embedding(text: str) -> list[float]:
    """Generate document embedding vector."""
    return _embed(text)


def get_embeddings(texts: list[str]) -> list[list[float]]:
    """Generate document embedding vectors in one batch, or [] on failure."""
    model = _get_model()
    if model is None:
        return []

    try:
        vectors = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
    except Exception as exc:  # pragma: no cover - depends on runtime environment
        logger.error("Embedding error: %s", exc)
        return []

    return [[float(value) for value in vector] for vector in vectors]


def get_query_embedding(text: str) -> list[float]:
    """Generate query embedding vector."""
    return _embed(text)
