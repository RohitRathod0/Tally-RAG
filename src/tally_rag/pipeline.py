"""answer(query) -> {answer, citations, chunks, latency_ms, refused}."""
import time
from dataclasses import asdict
from typing import Callable

from tally_rag.config import REFUSAL_MESSAGE, settings
from tally_rag.generate import generate, openai_complete


def answer(query: str, retriever=None, complete: Callable[[str], str] = openai_complete) -> dict:
    if retriever is None:
        from tally_rag.retrieve import get_retriever

        retriever = get_retriever()
    t0 = time.perf_counter()
    chunks = retriever.retrieve(query)
    if not chunks or chunks[0].scores["rerank"] < settings.refusal_threshold:
        out = {"answer": REFUSAL_MESSAGE, "citations": [], "refused": True}
    else:
        out = generate(query, chunks, complete)
    out["chunks"] = [asdict(c) for c in chunks]
    out["latency_ms"] = round((time.perf_counter() - t0) * 1000)
    return out
