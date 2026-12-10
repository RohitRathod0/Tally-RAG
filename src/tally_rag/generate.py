"""Grounded prompt, LLM call (OpenAI-compatible) and citation parsing."""
import re
from typing import Callable

from tally_rag.config import REFUSAL_MESSAGE, settings
from tally_rag.retrieve import Chunk

PROMPT = """You are a TallyPrime assistant. Answer ONLY using the numbered context passages below.

Rules:
- Every factual sentence must end with a citation like [1] or [2][3].
- If the context does not contain the answer, reply exactly:
  "I couldn't find this in the TallyPrime knowledge base."
- For step-by-step procedures, use a numbered list and keep menu paths exact
  (e.g. Gateway of Tally > Create > Ledger).
- If passages describe Tally.ERP 9 and TallyPrime differently, prefer TallyPrime
  and briefly note the difference.
- Do not use outside knowledge. Do not invent shortcut keys.

Context:
{numbered_chunks}

Question: {question}"""

_MULTI = re.compile(r"\[(\d+(?:\s*,\s*\d+)+)\]")  # [1, 2] -> [1][2]
_FANCY = re.compile(r"【(\d+)[^】]*】")  # gpt-oss style 【1†p.35】 -> [1]
_MARKER = re.compile(r"\[(\d+)\]")


def _pages(c: Chunk) -> str:
    return f"p.{c.page_start}" if c.page_start == c.page_end else f"p.{c.page_start}-{c.page_end}"


def format_context(chunks: list[Chunk]) -> str:
    return "\n\n".join(
        f"[{i}] {c.title} ({_pages(c)}, {c.product_version})\n{c.text}"
        for i, c in enumerate(chunks, start=1)
    )


def build_prompt(question: str, chunks: list[Chunk]) -> str:
    return PROMPT.format(numbered_chunks=format_context(chunks), question=question)


def parse_citations(answer: str, chunks: list[Chunk]) -> tuple[str, list[dict]]:
    """Map [n] markers to sources; strip markers that point at chunks we didn't provide."""
    answer = _FANCY.sub(r"[\1]", answer)
    answer = _MULTI.sub(lambda m: "".join(f"[{n.strip()}]" for n in m.group(1).split(",")), answer)
    citations, seen = [], set()

    def keep(m: re.Match) -> str:
        n = int(m.group(1))
        if not 1 <= n <= len(chunks):
            return ""
        if n not in seen:
            seen.add(n)
            c = chunks[n - 1]
            citations.append({"n": n, "chunk_id": c.chunk_id, "doc_id": c.doc_id, "title": c.title,
                              "page_start": c.page_start, "page_end": c.page_end})
        return m.group(0)

    cleaned = _MARKER.sub(keep, answer)
    cleaned = re.sub(r"[ \t]+([.,;:])", r"\1", cleaned)  # tidy space left by a removed marker
    return cleaned.strip(), citations


def openai_complete(prompt: str) -> str:
    from openai import OpenAI

    if not settings.llm_api_key and "localhost" not in settings.llm_base_url:
        raise RuntimeError("LLM_API_KEY is not set. Copy .env.example to .env and fill it in.")
    client = OpenAI(base_url=settings.llm_base_url, api_key=settings.llm_api_key or "ollama")
    resp = client.chat.completions.create(
        model=settings.llm_model, temperature=settings.temperature, max_tokens=settings.max_tokens,
        messages=[{"role": "user", "content": prompt}],
    )
    return resp.choices[0].message.content or ""


def generate(question: str, chunks: list[Chunk],
             complete: Callable[[str], str] = openai_complete) -> dict:
    raw = complete(build_prompt(question, chunks)).strip()
    if REFUSAL_MESSAGE.lower().rstrip(".") in raw.lower():
        return {"answer": REFUSAL_MESSAGE, "citations": [], "refused": True}
    answer, citations = parse_citations(raw, chunks)
    return {"answer": answer, "citations": citations, "refused": False}
