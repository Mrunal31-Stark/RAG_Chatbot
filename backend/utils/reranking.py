"""Cross-encoder reranking for retrieved chunks (no API key required)."""

from __future__ import annotations

import logging
import threading
from typing import Any

logger = logging.getLogger(__name__)

RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

_model: Any | None = None
_model_lock = threading.Lock()


def _get_model() -> Any | None:
    """Create/reuse the local cross-encoder model."""
    global _model

    if _model is not None:
        return _model

    with _model_lock:
        if _model is not None:
            return _model

        try:
            from sentence_transformers import CrossEncoder
        except ImportError:
            logger.error(
                "sentence-transformers is not installed. Install it to enable reranking."
            )
            return None

        try:
            _model = CrossEncoder(RERANKER_MODEL)
        except Exception as exc:
            # A flaky network can break an incidental metadata check (e.g. an
            # optional processor_config.json probe) even though the model
            # files themselves are already fully cached. Retry local-only
            # before giving up.
            logger.warning(
                "Online load of reranker model '%s' failed (%s); retrying from local cache.",
                RERANKER_MODEL,
                exc,
            )
            try:
                _model = CrossEncoder(RERANKER_MODEL, local_files_only=True)
            except Exception as exc2:  # pragma: no cover - depends on model download/cache
                logger.error("Failed to load reranker model '%s': %s", RERANKER_MODEL, exc2)
                return None

    return _model


def rerank(
    query: str,
    candidates: list[dict[str, Any]],
    top_k: int = 3,
) -> list[dict[str, Any]]:
    """Rerank candidate chunks by relevance to the query.

    Each candidate must have a "content" key. Adds a "rerank_score" key to
    each returned item. Falls back to the input order (truncated to top_k)
    if the reranker model is unavailable.
    """
    if not candidates:
        return []

    model = _get_model()
    if model is None:
        return candidates[:top_k]

    pairs = [(query, candidate.get("content", "")) for candidate in candidates]
    try:
        scores = model.predict(pairs)
    except Exception as exc:  # pragma: no cover - depends on runtime environment
        logger.error("Reranking failed: %s", exc)
        return candidates[:top_k]

    scored = [
        {**candidate, "rerank_score": float(score)}
        for candidate, score in zip(candidates, scores)
    ]
    scored.sort(key=lambda item: item["rerank_score"], reverse=True)
    return scored[:top_k]
