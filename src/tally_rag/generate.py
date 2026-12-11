"""Grounded prompt, LLM call (OpenAI-compatible) and citation parsing."""
import logging
import re
from typing import Callable

from tally_rag.config import REFUSAL_MESSAGE, settings
from tally_rag.retrieve import Chunk

log = logging.getLogger("generate")

PROMPT = """You are a TallyPrime assistant. Answer ONLY using the numbered context passages below.

Rules:
- Every factual sentence must end with a citation like [1] or [2][3].
- If the context does not contain the answer to any part of the question, reply exactly:
  "I couldn't find this in the TallyPrime knowledge base."
- If the context answers only part of the question, answer that part and say in one
  sentence which part the knowledge base does not cover.
- If the question is about software other than Tally/TallyPrime (e.g. Busy, QuickBooks,
  SAP), reply exactly with the sentence above, even if the context has a TallyPrime equivalent.
- For step-by-step procedures, use a numbered list and keep menu paths exact
  (e.g. Gateway of Tally > Create > Ledger). Include every step, shortcut key and
  alternative path the passages give for it.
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


def chat_completion(prompt: str, model: str | None = None, max_tokens: int | None = None) -> tuple[str, str]:
    """One chat call. Returns (content, finish_reason). Retries rate limits with backoff."""
    from openai import OpenAI

    if not settings.llm_api_key and "localhost" not in settings.llm_base_url:
        raise RuntimeError("LLM_API_KEY is not set. Copy .env.example to .env and fill it in.")
    client = OpenAI(base_url=settings.llm_base_url, api_key=settings.llm_api_key or "ollama", max_retries=5)
    model = model or settings.llm_model
    extra = {"reasoning_effort": settings.reasoning_effort} if settings.reasoning_effort and "gpt-oss" in model else {}
    resp = client.chat.completions.create(
        model=model, temperature=settings.temperature, max_tokens=max_tokens or settings.max_tokens,
        messages=[{"role": "user", "content": prompt}], **extra,
    )
    choice = resp.choices[0]
    if choice.finish_reason == "length":
        log.warning("LLM output truncated at max_tokens=%s", max_tokens or settings.max_tokens)
    return choice.message.content or "", choice.finish_reason


def openai_complete(prompt: str) -> str:
    return chat_completion(prompt)[0]


def generate(question: str, chunks: list[Chunk],
             complete: Callable[[str], str] = openai_complete) -> dict:
    raw = complete(build_prompt(question, chunks)).strip()
    if is_refusal(raw):
        return {"answer": REFUSAL_MESSAGE, "citations": [], "refused": True}
    answer, citations = parse_citations(raw, chunks)
    return {"answer": answer, "citations": citations, "refused": False}


def is_refusal(raw: str) -> bool:
    """True only when the reply is essentially just the refusal sentence. A multi-part answer that
    says 'couldn't find' for one part but answers another must not be discarded."""
    text = raw.lower()
    if REFUSAL_MESSAGE.lower().rstrip(".") not in text:
        return False
    rest = re.sub(r"\[\d+\]|【[^】]*】", "", text.replace(REFUSAL_MESSAGE.lower().rstrip("."), ""))
    return len(re.sub(r"[\W_]+", "", rest)) < 40
