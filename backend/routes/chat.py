"""Chat route for RAG-style retrieval and local LLM generation."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict

from utils.accounts import get_session_user
from utils.local_llm import LocalLLMError
from utils.observability import record_chat_metrics
from utils.rag import EmbeddingError, answer_question
from utils.runtime_store import get_readable_chunks, session_memory, session_memory_lock


logger = logging.getLogger(__name__)

router = APIRouter(tags=["Chat"])

VECTOR_STORE_PATH = Path(__file__).resolve().parent.parent / "data" / "vector_store.json"
MAX_SESSION_MESSAGES = 5


class ChatRequest(BaseModel):
    """Incoming chat payload."""

    model_config = ConfigDict(extra="forbid")

    sessionId: str | None = None
    message: str | None = None


class ChatResponse(BaseModel):
    """Outgoing chat payload."""

    reply: str
    retrievedChunks: int
    sources: list[str]


def add_message(session_id: str, role: str, content: str) -> None:
    """Append a message and keep only the last MAX_SESSION_MESSAGES entries."""
    if role not in {"user", "assistant"}:
        return

    cleaned = content.strip()
    if not cleaned:
        return

    with session_memory_lock:
        messages = session_memory.setdefault(session_id, [])
        messages.append({"role": role, "content": cleaned})
        if len(messages) > MAX_SESSION_MESSAGES:
            session_memory[session_id] = messages[-MAX_SESSION_MESSAGES:]


def get_recent_messages(session_id: str, limit: int = 5) -> list[dict[str, str]]:
    """Return a copy of the most recent messages for a session."""
    if limit <= 0:
        return []

    with session_memory_lock:
        messages = session_memory.setdefault(session_id, [])
        return [message.copy() for message in messages[-limit:]]


def _load_vector_store(path: Path = VECTOR_STORE_PATH) -> list[dict[str, Any]]:
    """Load vector store entries from disk."""
    if not path.exists():
        raise FileNotFoundError(f"Vector store file not found: {path}")

    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    if not isinstance(data, list):
        raise ValueError("vector_store.json must contain a list.")

    return data


@router.post("/api/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    """Process a user message with retrieval-augmented generation."""
    session_id = (request.sessionId or "").strip()
    message = (request.message or "").strip()

    if not session_id:
        raise HTTPException(status_code=400, detail="sessionId is required.")
    if not message:
        raise HTTPException(status_code=400, detail="message cannot be empty.")

    user = get_session_user(session_id)
    # Separate history per role, so answers given with HR access don't outlive that access.
    history_id = f"{user.role if user else 'guest'}:{session_id}"
    add_message(history_id, "user", message)
    history = get_recent_messages(history_id, limit=MAX_SESSION_MESSAGES)

    try:
        documents = _load_vector_store() + get_readable_chunks(user)
    except (FileNotFoundError, ValueError, json.JSONDecodeError) as exc:
        logger.error("Unable to load vector store: %s", exc)
        raise HTTPException(status_code=500, detail="Vector store is unavailable.") from exc

    try:
        answer = answer_question(
            message, documents, history, can_see_pay=user is not None and user.is_hr
        )
    except (EmbeddingError, LocalLLMError) as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    add_message(history_id, "assistant", answer.reply)
    record_chat_metrics(
        session_id=session_id,
        outcome=answer.outcome,
        retrieved_count=len(answer.chunks),
        top_similarity=max((c["similarity"] for c in answer.chunks), default=None),
        latency_ms=answer.latency_ms,
        prompt_tokens=answer.usage.get("prompt_tokens"),
        completion_tokens=answer.usage.get("completion_tokens"),
    )
    return ChatResponse(
        reply=answer.reply, retrievedChunks=len(answer.chunks), sources=answer.sources
    )
