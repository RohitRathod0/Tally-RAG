"""Heading-aware recursive chunking: pages.jsonl -> chunks.jsonl.

Run: python -m tally_rag.chunk
"""
import hashlib
import json
import random
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path

import tiktoken

from tally_rag.config import CHUNKS_PATH, PAGES_PATH

ENC = tiktoken.get_encoding("cl100k_base")
TARGET, OVERLAP, MIN_TOKENS, MIN_SECTION_TOKENS = 500, 80, 40, 40
_NUMBERED = re.compile(r"^(\d+\.\d+(\.\d+)*\.?|chapter\s+\d+[:.]?)\s+\S", re.I)
_SENTENCE = re.compile(r"(?<=[.!?])\s+")


def ntok(text: str) -> int:
    return len(ENC.encode(text))


def is_heading(line: str, next_line: str = "") -> bool:
    s = line.strip()
    if not s or len(s) > 80 or re.search(r"\.{4,}|…", s):  # TOC leader lines are not headings
        return False
    if _NUMBERED.match(s):
        return True
    letters = [c for c in s if c.isalpha()]
    # ALL-CAPS, mostly letters (so codes like "GSTIN: 19AADCB2230M1ZQ" don't qualify).
    if (len(letters) >= 4 and s.isupper() and len(s.split()) <= 10
            and len(letters) >= 0.7 * len(s.replace(" ", ""))):
        return True
    # Short title-like line followed by a longer body line.
    return (len(s.split()) <= 6 and s[0].isupper() and s[-1] not in ".,:;?!-"
            and len(next_line.strip()) > 60)


def split_sections(pages: list[dict]) -> list[dict]:
    """Group a doc's lines into sections: {section, units: [(line, page)]}."""
    sections = [{"section": pages[0]["title"], "units": []}]
    for p in pages:
        lines = p["text"].splitlines()
        for i, line in enumerate(lines):
            nxt = lines[i + 1] if i + 1 < len(lines) else ""
            if is_heading(line, nxt):
                sections.append({"section": line.strip(), "units": []})
            sections[-1]["units"].append((line, p["page"]))
    # Fold tiny (heading-only) sections into the following one so their text is kept.
    merged, carry = [], []
    for s in sections:
        s["units"] = carry + s["units"]
        if ntok("\n".join(u for u, _ in s["units"])) < MIN_SECTION_TOKENS:
            carry = s["units"]
            continue
        carry = []
        merged.append(s)
    if carry and merged:
        merged[-1]["units"] += carry
    return merged


def split_piece(text: str, seps=("\n\n", "\n", "sentence")) -> list[str]:
    """Recursively split text until every piece is <= TARGET tokens (paragraph > line > sentence > hard cut)."""
    if ntok(text) <= TARGET:
        return [text]
    if not seps:
        ids = ENC.encode(text)
        return [ENC.decode(ids[i:i + TARGET]) for i in range(0, len(ids), TARGET)]
    parts = _SENTENCE.split(text) if seps[0] == "sentence" else text.split(seps[0])
    if len(parts) == 1:
        return split_piece(text, seps[1:])
    return [q for p in parts if p.strip() for q in split_piece(p, seps[1:])]


def _pieces(units: list[tuple[str, int]]) -> list[tuple[str, int]]:
    """Turn (line, page) units into (piece, page) with each piece <= TARGET tokens; pieces never cross pages."""
    out = []
    for page, group in _group_by_page(units):
        out += [(p, page) for p in split_piece("\n".join(group)) if p.strip()]
    return out


def _group_by_page(units):
    groups = []
    for line, page in units:
        if not groups or groups[-1][0] != page:
            groups.append((page, []))
        groups[-1][1].append(line)
    return groups


def _overlap_tail(buf: list[tuple[str, int]]) -> list[tuple[str, int]]:
    tail, total = [], 0
    for text, page in reversed(buf):
        t = ntok(text)
        if total + t > OVERLAP:
            if not tail:  # last piece alone is too long: keep its final OVERLAP tokens
                tail = [(ENC.decode(ENC.encode(text)[-OVERLAP:]), page)]
            break
        tail.insert(0, (text, page))
        total += t
    return tail


def pack(pieces: list[tuple[str, int]]) -> list[tuple[str, int, int]]:
    """Greedy-pack pieces into ~TARGET-token chunks with ~OVERLAP-token overlap. Returns (text, p_start, p_end)."""
    chunks, buf, fresh = [], [], 0  # fresh = pieces in buf that aren't overlap
    for piece in pieces:
        if fresh and ntok("\n".join(t for t, _ in buf + [piece])) > TARGET:
            chunks.append(buf)
            buf, fresh = _overlap_tail(buf), 0
        buf.append(piece)
        fresh += 1
    if fresh:
        chunks.append(buf)
    return [("\n".join(t for t, _ in c), min(p for _, p in c), max(p for _, p in c)) for c in chunks]


def norm_hash(text: str) -> str:
    return hashlib.sha1(re.sub(r"[^a-z0-9]+", "", text.lower()).encode()).hexdigest()


def chunk_pages(pages: list[dict]) -> list[dict]:
    by_doc = defaultdict(list)
    for p in pages:
        by_doc[p["doc_id"]].append(p)
    out, seen = [], set()
    for doc_id, doc_pages in by_doc.items():
        doc_pages.sort(key=lambda p: p["page"])
        meta = doc_pages[0]
        n = 0
        for sec in split_sections(doc_pages):
            for text, ps, pe in pack(_pieces(sec["units"])):
                text = re.sub(r"\.{4,}", " ... ", text).strip()  # squash TOC dot leaders
                tokens = ntok(text)
                h = norm_hash(text)
                if tokens < MIN_TOKENS or h in seen:
                    continue
                seen.add(h)
                out.append({
                    "chunk_id": f"{doc_id}:{n:04d}", "doc_id": doc_id, "title": meta["title"],
                    "product_version": meta["product_version"], "page_start": ps, "page_end": pe,
                    "section": sec["section"], "text": text, "n_tokens": tokens,
                    "embed_text": f"{meta['title']} > {sec['section']}\n{text}",
                })
                n += 1
    return out


def run(pages_path: Path = PAGES_PATH, out_path: Path = CHUNKS_PATH) -> list[dict]:
    pages = [json.loads(l) for l in pages_path.read_text(encoding="utf-8").splitlines()]
    chunks = chunk_pages(pages)
    with open(out_path, "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    return chunks


if __name__ == "__main__":
    chunks = run()
    print("Chunks per doc:")
    for doc, c in Counter(c["doc_id"] for c in chunks).items():
        print(f"  {doc:<26}{c:>5}")
    lens = [c["n_tokens"] for c in chunks]
    print(f"  {'TOTAL':<26}{len(chunks):>5}")
    print(f"\nTokens: min={min(lens)} median={statistics.median(lens):.0f} max={max(lens)}")
    for lo, hi in [(40, 100), (100, 200), (200, 300), (300, 400), (400, 500), (500, 601)]:
        k = sum(lo <= x < hi for x in lens)
        print(f"  {lo:>3}-{hi - 1:<3} {k:>5} {'#' * (k * 60 // len(lens))}")
    random.seed(7)
    for c in random.sample(chunks, 3):
        print(f"\n--- {c['chunk_id']}  p.{c['page_start']}-{c['page_end']}  [{c['section']}]  "
              f"{c['n_tokens']} tok\n{c['text'][:700]}")
