"""Lightweight metrics logging for answer quality, latency, and cost.

No external telemetry service required: metrics are appended as JSON lines
to a local file, which the evaluation script (scripts/evaluate.py) and
scripts/metrics_report.py can read back for analysis.
"""

from __future__ import annotations

import hashlib
import json
import logging
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

METRICS_PATH = Path(__file__).resolve().parent.parent / "data" / "metrics.jsonl"
_write_lock = threading.Lock()


def _hash_session_id(session_id: str) -> str:
    """Derive a non-reversible correlation id from a session token.

    sessionId is the bearer credential issued by /api/login and /api/register
    (see routes/auth.py), so the raw value must never be persisted to disk.
    A plain SHA-256 digest is sufficient here (no HMAC key needed) because
    session ids are high-entropy UUIDs, not guessable low-entropy secrets.
    """
    return hashlib.sha256(session_id.encode("utf-8")).hexdigest()[:16]


def record_chat_metrics(
    *,
    session_id: str,
    outcome: str,
    retrieved_count: int,
    top_similarity: float | None,
    latency_ms: dict[str, float],
    prompt_tokens: int | None = None,
    completion_tokens: int | None = None,
) -> None:
    """Append one metrics record for a /api/chat request.

    outcome is "answered", "no_context", "identity", or "restricted".

    latency_ms is a dict of stage name -> milliseconds, e.g.
    {"embed": 12.3, "retrieve": 1.1, "rerank": 8.4, "generate": 340.2, "total": 362.0}
    """
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "sessionId": _hash_session_id(session_id),
        "outcome": outcome,
        "retrievedCount": retrieved_count,
        "topSimilarity": top_similarity,
        "latencyMs": latency_ms,
        "promptTokens": prompt_tokens,
        "completionTokens": completion_tokens,
    }

    try:
        with _write_lock:
            METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
            with METRICS_PATH.open("a", encoding="utf-8") as file:
                file.write(json.dumps(record) + "\n")
    except OSError as exc:  # pragma: no cover - depends on filesystem state
        logger.error("Failed to write chat metrics: %s", exc)


def load_metrics() -> list[dict[str, Any]]:
    """Read back all recorded metrics records."""
    if not METRICS_PATH.exists():
        return []

    records: list[dict[str, Any]] = []
    with METRICS_PATH.open("r", encoding="utf-8") as file:
        for line in file:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return records
