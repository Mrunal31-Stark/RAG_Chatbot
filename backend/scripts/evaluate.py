"""Evaluate retrieval + answer quality against a labeled question set.

Runs the same retrieval/rerank/generation pipeline as /api/chat (by
importing it directly, no running server needed) and reports hit rate,
keyword grounding, and latency.

Usage: python backend/scripts/evaluate.py [--eval-set path/to/eval_set.json]
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
BACKEND_DIR = SCRIPT_DIR.parent

if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from routes.chat import (  # noqa: E402
    NO_CONTEXT_FALLBACK,
    RETRIEVAL_CANDIDATE_POOL,
    RETRIEVAL_TOP_K,
    SIMILARITY_THRESHOLD,
    _build_prompt,
    _load_vector_store,
)
from utils.embeddings import get_query_embedding  # noqa: E402
from utils.local_llm import LocalLLMError, generate_reply  # noqa: E402
from utils.reranking import rerank  # noqa: E402
from utils.similarity import retrieve_top_k  # noqa: E402

logging.basicConfig(level=logging.WARNING, format="%(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

DEFAULT_EVAL_SET_PATH = BACKEND_DIR / "data" / "eval_set.json"


def load_eval_set(path: Path) -> list[dict[str, Any]]:
    """Load labeled evaluation cases."""
    with path.open("r", encoding="utf-8") as file:
        cases = json.load(file)
    if not isinstance(cases, list):
        raise ValueError("Eval set must be a JSON list.")
    return cases


def run_case(case: dict[str, Any], documents: list[dict[str, Any]]) -> dict[str, Any]:
    """Run one question through the pipeline and score it against expectations."""
    question = case["question"]
    expect_keywords = [kw.lower() for kw in case.get("expectKeywords", [])]

    started = time.perf_counter()

    query_vector = get_query_embedding(question)
    candidates = retrieve_top_k(
        query_vector=query_vector,
        documents=documents,
        k=RETRIEVAL_CANDIDATE_POOL,
        threshold=SIMILARITY_THRESHOLD,
    )
    retrieved = rerank(query=question, candidates=candidates, top_k=RETRIEVAL_TOP_K)

    if not retrieved:
        answer = NO_CONTEXT_FALLBACK
    else:
        prompt = _build_prompt(question=question, retrieved_chunks=retrieved, history=[])
        try:
            answer, _usage = generate_reply(prompt)
        except LocalLLMError as exc:
            answer = f"<error: {exc}>"

    latency_ms = round((time.perf_counter() - started) * 1000, 1)
    answer_lower = answer.lower()
    keyword_hit = any(kw.lower() in answer_lower for kw in expect_keywords) if expect_keywords else None

    return {
        "question": question,
        "answer": answer,
        "retrievedCount": len(retrieved),
        "topSimilarity": retrieved[0]["similarity"] if retrieved else None,
        "latencyMs": latency_ms,
        "keywordHit": keyword_hit,
    }


def main() -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description="Evaluate RAG answer quality and latency.")
    parser.add_argument("--eval-set", type=Path, default=DEFAULT_EVAL_SET_PATH)
    args = parser.parse_args()

    cases = load_eval_set(args.eval_set)
    documents = _load_vector_store()

    results = [run_case(case, documents) for case in cases]

    scored = [r for r in results if r["keywordHit"] is not None]
    hits = sum(1 for r in scored if r["keywordHit"])
    avg_latency = sum(r["latencyMs"] for r in results) / len(results) if results else 0.0

    for result in results:
        status = "PASS" if result["keywordHit"] else ("FAIL" if result["keywordHit"] is False else "N/A")
        print(f"[{status}] {result['question']}")
        print(f"    answer: {result['answer'][:150]}")
        print(f"    retrieved={result['retrievedCount']} topSim={result['topSimilarity']} latency={result['latencyMs']}ms")

    print("\n--- summary ---")
    print(f"keyword grounding: {hits}/{len(scored)} passed")
    print(f"avg latency: {avg_latency:.1f} ms")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
