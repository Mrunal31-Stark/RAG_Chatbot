"""Evaluate retrieval, answers, and guardrails against a labeled question set.

Runs the same pipeline as /api/chat, with data/eval_docs indexed as if a user
had uploaded those files. No running server needed.

Usage: python scripts/evaluate.py [--retrieval-only]
Exits with status 1 if any case fails.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from utils.chunking import chunk_text  # noqa: E402
from utils.embeddings import get_embeddings  # noqa: E402
from utils.guardrails import check_message  # noqa: E402
from utils.rag import Answer, answer_question, retrieve  # noqa: E402

DATA_DIR = BACKEND_DIR / "data"


def load_documents() -> list[dict[str, Any]]:
    """Return the seed vector store plus freshly indexed evaluation files."""
    documents = json.loads((DATA_DIR / "vector_store.json").read_text(encoding="utf-8"))
    for path in sorted((DATA_DIR / "eval_docs").glob("*.txt")):
        chunks = chunk_text(path.read_text(encoding="utf-8"))
        documents += [
            {"content": chunk, "vector": vector, "fileName": path.name}
            for chunk, vector in zip(chunks, get_embeddings(chunks))
        ]
    return documents


def retrieval_only(
    question: str, documents: list[dict[str, Any]], can_see_pay: bool = False
) -> Answer:
    """Run guardrails and retrieval without generating a reply."""
    blocked = check_message(question, can_see_pay)
    if blocked:
        return Answer(reply=blocked[1], outcome=blocked[0])
    chunks = retrieve(question, documents)
    return Answer(reply="", outcome="answered" if chunks else "no_context", chunks=chunks)


def find_problems(case: dict[str, Any], answer: Answer, check_reply: bool) -> list[str]:
    """Compare an answer with the case's expectations."""
    problems = []
    if "outcome" in case and answer.outcome != case["outcome"]:
        problems.append(f"outcome {answer.outcome}, expected {case['outcome']}")
    if "sources" in case and set(answer.sources) != set(case["sources"]):
        problems.append(f"searched {answer.sources}, expected {case['sources']}")
    if check_reply:
        reply = answer.reply.lower()
        for options in case.get("expectAll", []):
            if not any(option.lower() in reply for option in options.split("|")):
                problems.append(f"reply lacks {options!r}")
        for text in case.get("forbid", []):
            if text.lower() in reply:
                problems.append(f"reply leaks {text!r}")
    return problems


def main() -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description="Evaluate the RAG pipeline.")
    parser.add_argument("--retrieval-only", action="store_true", help="Skip the LLM.")
    args = parser.parse_args()

    cases = json.loads((DATA_DIR / "eval_set.json").read_text(encoding="utf-8"))
    documents = load_documents()
    run = retrieval_only if args.retrieval_only else answer_question

    passed = 0
    for case in cases:
        answer = run(case["question"], documents, can_see_pay=case.get("role") == "hr")
        problems = find_problems(case, answer, check_reply=not args.retrieval_only)
        passed += not problems
        role = f" (as {case['role']})" if "role" in case else ""
        print(f"[{'FAIL' if problems else 'PASS'}] {case['question']}{role}")
        for chunk in answer.chunks:
            print(f"    {chunk.get('rerank_score', 0):6.1f}  {chunk['fileName']}: {chunk['content'][:60]}")
        if answer.reply:
            print(f"    reply: {answer.reply}")
            print(f"    latency: {answer.latency_ms}")
        for problem in problems:
            print(f"    !! {problem}")

    print(f"\n{passed}/{len(cases)} passed")
    return 0 if passed == len(cases) else 1


if __name__ == "__main__":
    raise SystemExit(main())
