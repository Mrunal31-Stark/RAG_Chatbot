"""Cross-encoder reranking for retrieved chunks (no API key required)."""

from __future__ import annotations

import logging
import threading
from typing import Any

logger = logging.getLogger(__name__)

RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

_model: Any | None = None
_model_lock = threading.Lock()


def _check_scores(model: Any) -> None:
    """Reject a model that loads from an incomplete cache and scores everything alike."""
    question = "what is the capital of France"
    good, bad = model.predict(
        [(question, "Paris is the capital of France."), (question, "Bananas are yellow.")]
    )
    if good - bad < 5:
        raise RuntimeError(f"reranker cannot tell passages apart ({good:.1f} vs {bad:.1f})")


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

        for local_only in (True, False):
            try:
                model = CrossEncoder(RERANKER_MODEL, local_files_only=local_only)
                _check_scores(model)
            except Exception as exc:
                logger.warning(
                    "Reranker load failed (local_files_only=%s): %s", local_only, exc
                )
                continue
            _model = model
            break
        else:
            logger.error("Reranker '%s' is unavailable.", RERANKER_MODEL)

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
        scores = model.predict(pairs, show_progress_bar=False)
    except Exception as exc:  # pragma: no cover - depends on runtime environment
        logger.error("Reranking failed: %s", exc)
        return candidates[:top_k]

    scored = [
        {**candidate, "rerank_score": float(score)}
        for candidate, score in zip(candidates, scores)
    ]
    scored.sort(key=lambda item: item["rerank_score"], reverse=True)
    return scored[:top_k]
