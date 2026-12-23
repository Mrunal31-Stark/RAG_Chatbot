"""Chat route for RAG-style retrieval and local LLM generation."""

from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict

from utils.embeddings import get_query_embedding
from utils.local_llm import LocalLLMError, generate_reply
from utils.observability import record_chat_metrics
from utils.reranking import rerank
from utils.runtime_store import (
    get_user_documents_for_session,
    resolve_document_owner,
    session_memory,
    session_memory_lock,
)
from utils.similarity import retrieve_top_k


load_dotenv()

logger = logging.getLogger(__name__)

router = APIRouter(tags=["Chat"])

VECTOR_STORE_PATH = Path(__file__).resolve().parent.parent / "data" / "vector_store.json"
RETRIEVAL_TOP_K = 3
RETRIEVAL_CANDIDATE_POOL = 10
SIMILARITY_THRESHOLD = float(os.getenv("RAG_SIMILARITY_THRESHOLD", "0.35"))
MAX_SESSION_MESSAGES = 5

NO_CONTEXT_FALLBACK = (
    "I don't know"
)


class ChatRequest(BaseModel):
    """Incoming chat payload."""

    model_config = ConfigDict(extra="forbid")

    sessionId: str | None = None
    message: str | None = None


class ChatResponse(BaseModel):
    """Outgoing chat payload."""

    reply: str
    retrievedChunks: int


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


def _format_history(history: list[dict[str, str]]) -> str:
    """Format prior messages for prompt injection."""
    if not history:
        return "No prior history."

    formatted_lines: list[str] = []
    for message in history:
        role = message.get("role", "user")
        content = message.get("content", "").strip()
        if not content:
            continue
        speaker = "Assistant" if role == "assistant" else "User"
        formatted_lines.append(f"{speaker}: {content}")

    return "\n".join(formatted_lines) if formatted_lines else "No prior history."


def _load_vector_store(path: Path = VECTOR_STORE_PATH) -> list[dict[str, Any]]:
    """Load vector store entries from disk."""
    if not path.exists():
        raise FileNotFoundError(f"Vector store file not found: {path}")

    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    if not isinstance(data, list):
        raise ValueError("vector_store.json must contain a list.")

    return data


def _get_documents_for_session(session_id: str) -> list[dict[str, Any]]:
    """Merge global documents with user-specific uploaded chunks."""
    global_documents = _load_vector_store()
    scoped_documents = get_user_documents_for_session(session_id)
    return global_documents + scoped_documents


def _build_prompt(
    question: str,
    retrieved_chunks: list[dict[str, Any]],
    history: list[dict[str, str]],
) -> str:
    """Build a grounded prompt from retrieved context and user question."""
    top_chunks = "\n\n".join(chunk.get("content", "") for chunk in retrieved_chunks)
    formatted_history = _format_history(history)
    return (
        "You are a helpful AI assistant.\n\n"
        "STRICT RULES:\n"
        "- Answer ONLY from provided context\n"
        "- Chat history is only for continuity\n"
        "- If answer not found -> say 'I don't know'\n\n"
        "CONTEXT:\n"
        f"{top_chunks}\n\n"
        "CHAT HISTORY:\n"
        f"{formatted_history}\n\n"
        "USER QUESTION:\n"
        f"{question}\n\n"
        "ANSWER:"
    )


@router.post("/api/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    """Process a user message with retrieval-augmented generation."""
    session_id = (request.sessionId or "").strip()
    message = (request.message or "").strip()

    if not session_id:
        raise HTTPException(status_code=400, detail="sessionId is required.")
    if not message:
        raise HTTPException(status_code=400, detail="message cannot be empty.")

    with session_memory_lock:
        session_memory.setdefault(session_id, [])
    add_message(session_id, "user", message)
    history = get_recent_messages(session_id, limit=MAX_SESSION_MESSAGES)

    stage_started = time.perf_counter()
    latency_ms: dict[str, float] = {}

    def _mark(stage: str) -> None:
        nonlocal stage_started
        now = time.perf_counter()
        latency_ms[stage] = round((now - stage_started) * 1000, 1)
        stage_started = now

    total_started = time.perf_counter()

    query_vector = get_query_embedding(message)
    _mark("embed")
    if not query_vector:
        raise HTTPException(
            status_code=502,
            detail="Embedding generation failed for query.",
        )

    try:
        documents = _get_documents_for_session(session_id)
    except (FileNotFoundError, ValueError, json.JSONDecodeError) as exc:
        logger.error("Unable to load vector store: %s", exc)
        raise HTTPException(status_code=500, detail="Vector store is unavailable.") from exc

    candidates = retrieve_top_k(
        query_vector=query_vector,
        documents=documents,
        k=RETRIEVAL_CANDIDATE_POOL,
        threshold=SIMILARITY_THRESHOLD,
    )
    _mark("retrieve")

    retrieved = rerank(query=message, candidates=candidates, top_k=RETRIEVAL_TOP_K)
    _mark("rerank")

    logger.info(
        "Chat retrieval for session '%s': total_docs=%s user_docs=%s candidates=%s retrieved=%s threshold=%.2f",
        session_id,
        len(documents),
        len(get_user_documents_for_session(session_id)),
        len(candidates),
        len(retrieved),
        SIMILARITY_THRESHOLD,
    )

    top_similarity = retrieved[0]["similarity"] if retrieved else None

    if not retrieved:
        add_message(session_id, "assistant", NO_CONTEXT_FALLBACK)
        latency_ms["total"] = round((time.perf_counter() - total_started) * 1000, 1)
        record_chat_metrics(
            session_id=session_id,
            answered=False,
            retrieved_count=0,
            top_similarity=top_similarity,
            latency_ms=latency_ms,
        )
        return ChatResponse(reply=NO_CONTEXT_FALLBACK, retrievedChunks=0)

    prompt = _build_prompt(
        question=message,
        retrieved_chunks=retrieved,
        history=history,
    )
    try:
        reply, usage = generate_reply(prompt)
    except LocalLLMError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    _mark("generate")

    add_message(session_id, "assistant", reply)
    latency_ms["total"] = round((time.perf_counter() - total_started) * 1000, 1)
    record_chat_metrics(
        session_id=session_id,
        answered=True,
        retrieved_count=len(retrieved),
        top_similarity=top_similarity,
        latency_ms=latency_ms,
        prompt_tokens=usage.get("prompt_tokens"),
        completion_tokens=usage.get("completion_tokens"),
    )
    return ChatResponse(reply=reply, retrievedChunks=len(retrieved))


@router.get("/api/debug/session/{session_id}")
def debug_session(session_id: str) -> dict[str, Any]:
    """Inspect what the backend has indexed for a given session."""
    cleaned_session_id = session_id.strip()
    if not cleaned_session_id:
        raise HTTPException(status_code=400, detail="sessionId is required.")

    try:
        global_documents = _load_vector_store()
    except (FileNotFoundError, ValueError, json.JSONDecodeError) as exc:
        logger.error("Unable to load vector store for debug: %s", exc)
        raise HTTPException(status_code=500, detail="Vector store is unavailable.") from exc

    scoped_documents = get_user_documents_for_session(cleaned_session_id)
    owner_key = resolve_document_owner(cleaned_session_id)

    return {
        "sessionId": cleaned_session_id,
        "documentOwner": owner_key,
        "globalChunks": len(global_documents),
        "userChunks": len(scoped_documents),
        "totalChunks": len(global_documents) + len(scoped_documents),
        "similarityThreshold": SIMILARITY_THRESHOLD,
        "sampleUserChunk": scoped_documents[0]["content"][:200] if scoped_documents else "",
    }
