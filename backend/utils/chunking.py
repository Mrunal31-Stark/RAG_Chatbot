"""Utilities for splitting long text into overlapping chunks."""

from __future__ import annotations

import re


# The embedding model reads at most 256 tokens, so longer chunks are only partly searchable.
CHUNK_SIZE = 80
CHUNK_OVERLAP = 20
MAX_HEADING_WORDS = 6


_SENTENCE_END = re.compile(
    r"(?<=[.!?])(?<!\bRs\.)(?<!\bDr\.)(?<!\bMr\.)(?<!\bMs\.)(?<!\bMrs\.)(?<!\bNo\.)\s+",
    re.IGNORECASE,
)


def split_sentences(text: str) -> list[str]:
    """Split text after sentence ends, but not after abbreviations such as "Rs."."""
    return _SENTENCE_END.split(text)


def _split_words(text: str, max_words: int) -> list[list[str]]:
    """Split text into sentences as word lists, cutting any longer than max_words."""
    pieces: list[list[str]] = []
    for sentence in split_sentences(text):
        words = sentence.split()
        pieces += [words[i : i + max_words] for i in range(0, len(words), max_words)]
    return pieces


def chunk_text(
    text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP
) -> list[str]:
    """Split text into chunks of whole sentences.

    Cutting mid-sentence makes the LLM join the loose end to whatever chunk comes next.

    Args:
        text: Input text to split.
        chunk_size: Maximum words per chunk.
        overlap: Maximum words of trailing sentences repeated in the next chunk.

    Raises:
        ValueError: If chunk sizing arguments are invalid.
        TypeError: If text is not a string.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0")
    if overlap < 0:
        raise ValueError("overlap must be greater than or equal to 0")
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    chunks: list[str] = []
    current: list[list[str]] = []

    for sentence in _split_words(text, chunk_size):
        if current and sum(map(len, current)) + len(sentence) > chunk_size:
            limit = min(overlap, chunk_size - len(sentence))
            # A heading such as "Exit policy." belongs with the text after it.
            has_heading = len(current) > 1 and len(current[-1]) <= min(MAX_HEADING_WORDS, limit)
            complete = current[:-1] if has_heading else current
            chunks.append(" ".join(word for part in complete for word in part))
            while current and sum(map(len, current)) > limit:
                current.pop(0)
        current.append(sentence)

    if current:
        chunks.append(" ".join(word for part in current for word in part))
    return chunks
