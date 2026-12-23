"""Chat history (in memory) and uploaded document chunks (persisted to disk)."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from threading import Lock
from typing import Any

from utils.accounts import User


logger = logging.getLogger(__name__)

PRIVATE = "private"
HR_ONLY = "hr"
EVERYONE = "everyone"

USER_DOCUMENTS_PATH = Path(__file__).resolve().parent.parent / "data" / "user_documents.json"

session_memory: dict[str, list[dict[str, str]]] = {}
session_memory_lock = Lock()


def _load_chunks() -> list[dict[str, Any]]:
    """Load persisted chunks from disk."""
    if not USER_DOCUMENTS_PATH.exists():
        return []

    try:
        payload = json.loads(USER_DOCUMENTS_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        logger.error("Failed to load persisted documents: %s", exc)
        return []

    if not isinstance(payload, list):
        logger.error("Persisted documents must be a JSON list; ignoring the file.")
        return []
    return payload


_chunks: list[dict[str, Any]] = _load_chunks()
_chunks_lock = Lock()


def can_read(user: User | None, chunk: dict[str, Any]) -> bool:
    """Decide whether a user may see a chunk. Anything unrecognized is hidden."""
    if user is None:
        return False
    audience = chunk.get("audience")
    if audience == EVERYONE:
        return True
    if audience == HR_ONLY:
        return user.is_hr
    return audience == PRIVATE and chunk.get("owner") == user.username


def get_readable_chunks(user: User | None) -> list[dict[str, Any]]:
    """Return the uploaded chunks a user may see. Guests see none."""
    with _chunks_lock:
        return [chunk for chunk in _chunks if can_read(user, chunk)]


def _is_replaced(chunk: dict[str, Any], user: User, audience: str, names: set[str]) -> bool:
    if chunk.get("fileName") not in names:
        return False
    is_own = chunk.get("owner") == user.username
    if chunk.get("audience") == PRIVATE:
        return is_own
    return user.is_hr and (is_own or audience != PRIVATE)


def save_files(user: User, audience: str, files: dict[str, list[dict[str, Any]]]) -> None:
    """Store chunks by file name, replacing earlier versions of the same files.

    HR replaces shared files whoever uploaded them, so uploading a file again with a
    narrower audience withdraws the wider one.
    """
    global _chunks

    new_chunks = [
        {**chunk, "fileName": name, "owner": user.username, "audience": audience}
        for name, chunks in files.items()
        for chunk in chunks
    ]
    with _chunks_lock:
        kept = [c for c in _chunks if not _is_replaced(c, user, audience, set(files))]
        updated = kept + new_chunks
        USER_DOCUMENTS_PATH.parent.mkdir(parents=True, exist_ok=True)
        temporary = USER_DOCUMENTS_PATH.with_suffix(".tmp")
        temporary.write_text(json.dumps(updated), encoding="utf-8")
        os.replace(temporary, USER_DOCUMENTS_PATH)
        _chunks = updated
