"""Question answering pipeline shared by the chat route and the evaluation script."""

from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass, field
from typing import Any

from dotenv import load_dotenv

from utils.embeddings import get_query_embedding
from utils.guardrails import (
    RESTRICTED_REPLY,
    check_message,
    enforce_persona,
    leaks_executive_pay,
    redact_executive_pay,
    system_prompt,
)
from utils.local_llm import generate_reply
from utils.reranking import rerank
from utils.similarity import retrieve_top_k


load_dotenv()

CANDIDATE_POOL = 20
CHUNKS_PER_QUESTION = 3
MAX_CONTEXT_CHUNKS = 5
# Relevance is decided by the reranker: in testing, right answers scored above -5 and
# unrelated text below -8. Cosine similarity overlaps between the two, so it only
# orders candidates and is used as a cutoff when the reranker is unavailable.
RERANK_THRESHOLD = float(os.getenv("RAG_RERANK_THRESHOLD", "-7"))
# Chunks this far below the best match are dropped, so a file that answers the question
# is not mixed with one that merely shares a few words.
MAX_SCORE_GAP = 10.0
SIMILARITY_THRESHOLD = float(os.getenv("RAG_SIMILARITY_THRESHOLD", "0.35"))

NO_CONTEXT_FALLBACK = "I don't know"


class EmbeddingError(Exception):
    """Raised when the question cannot be embedded."""


@dataclass
class Answer:
    """Result of answering one question."""

    reply: str
    outcome: str
    chunks: list[dict[str, Any]] = field(default_factory=list)
    latency_ms: dict[str, float] = field(default_factory=dict)
    usage: dict[str, int] = field(default_factory=dict)

    @property
    def sources(self) -> list[str]:
        return list(dict.fromkeys(c["fileName"] for c in self.chunks if c.get("fileName")))


def _keep_relevant(ranked: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if ranked and "rerank_score" in ranked[0]:
        cutoff = max(RERANK_THRESHOLD, ranked[0]["rerank_score"] - MAX_SCORE_GAP)
        return [chunk for chunk in ranked if chunk["rerank_score"] >= cutoff]
    return [chunk for chunk in ranked if chunk["similarity"] >= SIMILARITY_THRESHOLD]


def split_question(question: str) -> list[str]:
    """Return the question plus its parts, so each part can match a different file."""
    parts = re.split(r"[?;\n]+|,?\s+\b(?:and|also|plus)\b\s+", question, flags=re.IGNORECASE)
    parts = [part.strip(" ,.") for part in parts]
    parts = [part for part in parts if len(part.split()) >= 3]
    return [question, *parts] if len(parts) > 1 else [question]


def retrieve(
    question: str,
    documents: list[dict[str, Any]],
    latency_ms: dict[str, float] | None = None,
) -> list[dict[str, Any]]:
    """Find the most relevant chunks across all files, dropping files that don't match."""
    latency = latency_ms if latency_ms is not None else {}
    latency.update(embed=0.0, retrieve=0.0, rerank=0.0)
    ranked_lists: list[list[dict[str, Any]]] = []

    for query in split_question(question):
        started = time.perf_counter()
        vector = get_query_embedding(query)
        if not vector:
            raise EmbeddingError("Embedding generation failed for query.")
        embedded = time.perf_counter()
        candidates = retrieve_top_k(vector, documents, k=CANDIDATE_POOL, threshold=-1.0)
        searched = time.perf_counter()
        ranked = rerank(query, candidates, top_k=CHUNKS_PER_QUESTION)
        ranked_lists.append(_keep_relevant(ranked))
        latency["embed"] += (embedded - started) * 1000
        latency["retrieve"] += (searched - embedded) * 1000
        latency["rerank"] += (time.perf_counter() - searched) * 1000

    # Take the best chunk of every part before anyone's second best, so one
    # strongly matching file cannot crowd out the other parts of the question.
    selected: dict[tuple[str, str], dict[str, Any]] = {}
    for rank in range(CHUNKS_PER_QUESTION):
        for ranked in ranked_lists:
            if rank < len(ranked) and len(selected) < MAX_CONTEXT_CHUNKS:
                chunk = ranked[rank]
                selected.setdefault((chunk.get("fileName", ""), chunk["content"]), chunk)

    # Keep each file's chunks together and in reading order for the LLM.
    order = {(d.get("fileName", ""), d.get("content", "")): i for i, d in enumerate(documents)}
    return [selected[key] for key in sorted(selected, key=lambda key: order[key])]


def _format_history(history: list[dict[str, str]]) -> str:
    lines = [
        f"{'Assistant' if m.get('role') == 'assistant' else 'User'}: {m['content'].strip()}"
        for m in history
        if m.get("content", "").strip()
    ]
    return "\n".join(lines) or "No prior history."


def build_prompt(
    question: str, chunks: list[dict[str, Any]], history: list[dict[str, str]]
) -> str:
    """Build the user message: labelled context, chat history, and the question."""
    context = "\n\n".join(
        f"[File: {chunk.get('fileName') or 'unnamed'}]\n{chunk['content']}" for chunk in chunks
    )
    return (
        f"CONTEXT:\n{context}\n\n"
        f"CHAT HISTORY (for continuity only):\n{_format_history(history)}\n\n"
        f"QUESTION:\n{question}"
    )


def answer_question(
    question: str,
    documents: list[dict[str, Any]],
    history: list[dict[str, str]] | None = None,
    can_see_pay: bool = False,
) -> Answer:
    """Apply guardrails, retrieve context, and generate a grounded reply.

    documents must contain only what the user may read.
    """
    started = time.perf_counter()
    latency: dict[str, float] = {}

    def finish(answer: Answer) -> Answer:
        latency["total"] = (time.perf_counter() - started) * 1000
        answer.latency_ms = {stage: round(ms, 1) for stage, ms in latency.items()}
        return answer

    blocked = check_message(question, can_see_pay)
    if blocked:
        outcome, reply = blocked
        return finish(Answer(reply=reply, outcome=outcome))

    chunks = retrieve(question, documents, latency)
    context = "\n".join(chunk["content"] for chunk in chunks)
    if not can_see_pay:
        redacted = [{**c, "content": redact_executive_pay(c["content"])} for c in chunks]
        chunks = [chunk for chunk in redacted if chunk["content"]]
    if not chunks:
        return finish(Answer(reply=NO_CONTEXT_FALLBACK, outcome="no_context"))

    prompt = build_prompt(question, chunks, history or [])
    generation_started = time.perf_counter()
    reply, usage = generate_reply(prompt, system_prompt=system_prompt(can_see_pay))
    latency["generate"] = (time.perf_counter() - generation_started) * 1000

    if not can_see_pay and leaks_executive_pay(reply, context):
        return finish(Answer(reply=RESTRICTED_REPLY, outcome="restricted", usage=usage))
    reply = enforce_persona(reply, context)
    return finish(Answer(reply=reply, outcome="answered", chunks=chunks, usage=usage))
