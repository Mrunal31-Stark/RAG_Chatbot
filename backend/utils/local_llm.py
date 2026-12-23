"""Local chat generation using llama-cpp-python (no API key required)."""

from __future__ import annotations

import logging
import os
import threading
from pathlib import Path
from typing import Any

from dotenv import load_dotenv


load_dotenv()

logger = logging.getLogger(__name__)

BACKEND_DIR = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = BACKEND_DIR / "models" / "qwen2.5-1.5b-instruct-q4_k_m.gguf"
MODEL_PATH = Path(os.getenv("LOCAL_LLM_MODEL_PATH", str(DEFAULT_MODEL_PATH)))
CONTEXT_SIZE = int(os.getenv("LOCAL_LLM_CONTEXT_SIZE", "4096"))

MODEL_REPO_ID = "Qwen/Qwen2.5-1.5B-Instruct-GGUF"
MODEL_FILENAME = "qwen2.5-1.5b-instruct-q4_k_m.gguf"

_llm: Any | None = None
_llm_lock = threading.Lock()


class LocalLLMError(Exception):
    """Raised when the local LLM fails to load or generate a response."""


def _ensure_model_downloaded() -> Path:
    """Download the GGUF model to MODEL_PATH if it isn't already present."""
    if MODEL_PATH.exists():
        return MODEL_PATH

    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise LocalLLMError(
            "huggingface_hub is not installed and no local model file was found at "
            f"'{MODEL_PATH}'."
        ) from exc

    logger.info(
        "Local LLM model not found at '%s'; downloading '%s' from '%s' (first run only).",
        MODEL_PATH,
        MODEL_FILENAME,
        MODEL_REPO_ID,
    )
    try:
        downloaded_path = hf_hub_download(
            repo_id=MODEL_REPO_ID,
            filename=MODEL_FILENAME,
            local_dir=str(MODEL_PATH.parent),
        )
    except Exception as exc:  # pragma: no cover - depends on network/environment
        raise LocalLLMError(f"Failed to download local LLM model: {exc}") from exc

    return Path(downloaded_path)


def _get_llm() -> Any:
    """Create/reuse the local llama.cpp model instance."""
    global _llm

    if _llm is not None:
        return _llm

    with _llm_lock:
        if _llm is not None:
            return _llm

        try:
            from llama_cpp import Llama
        except ImportError as exc:
            raise LocalLLMError(
                "llama-cpp-python is not installed. Install it to enable local chat generation."
            ) from exc

        model_path = _ensure_model_downloaded()

        try:
            _llm = Llama(
                model_path=str(model_path),
                n_ctx=CONTEXT_SIZE,
                n_threads=os.cpu_count() or 4,
                chat_format="chatml",
                verbose=False,
            )
        except Exception as exc:  # pragma: no cover - depends on runtime environment
            raise LocalLLMError(f"Failed to load local LLM: {exc}") from exc

    return _llm


def generate_reply(
    prompt: str, system_prompt: str, max_tokens: int = 400
) -> tuple[str, dict[str, int]]:
    """Generate a chat reply from the local model for a fully-built prompt.

    Returns (reply, usage) where usage has "prompt_tokens" and
    "completion_tokens" (0 if the model didn't report them).
    """
    llm = _get_llm()

    with _llm_lock:
        try:
            response = llm.create_chat_completion(
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.0,
                max_tokens=max_tokens,
            )
        except Exception as exc:  # pragma: no cover - depends on runtime environment
            logger.error("Local LLM generation failed: %s", exc)
            raise LocalLLMError(f"Local LLM generation failed: {exc}") from exc

    choices = response.get("choices") if isinstance(response, dict) else None
    if not choices:
        raise LocalLLMError("Local LLM returned an empty response.")

    content = choices[0].get("message", {}).get("content", "")
    reply = content.strip() if isinstance(content, str) else ""
    if not reply:
        raise LocalLLMError("Local LLM returned an empty response.")

    usage = response.get("usage", {}) if isinstance(response, dict) else {}
    token_usage = {
        "prompt_tokens": int(usage.get("prompt_tokens", 0) or 0),
        "completion_tokens": int(usage.get("completion_tokens", 0) or 0),
    }

    return reply, token_usage
