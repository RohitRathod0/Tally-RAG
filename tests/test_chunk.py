from tally_rag import chunk


def _sentences(prefix: str, n: int) -> str:
    return " ".join(f"{prefix} sentence number {i} explains a ledger detail clearly." for i in range(n))


def _page(page: int, text: str, doc="d") -> dict:
    return {"doc_id": doc, "page": page, "text": text, "title": "Doc", "product_version": "tallyprime"}


def test_no_chunk_exceeds_600_tokens_and_overlap_present():
    pages = [_page(i, _sentences(f"p{i}", 120)) for i in range(1, 5)]
    chunks = chunk.chunk_pages(pages)
    assert len(chunks) > 2
    assert all(c["n_tokens"] <= 600 for c in chunks)
    for a, b in zip(chunks, chunks[1:]):
        tail = a["text"].split()[-5:]
        assert " ".join(tail) in b["text"], "consecutive chunks should overlap"


def test_page_range_for_chunk_spanning_two_pages():
    pages = [_page(1, _sentences("alpha", 6)), _page(2, _sentences("beta", 6))]
    chunks = chunk.chunk_pages(pages)
    assert len(chunks) == 1
    assert (chunks[0]["page_start"], chunks[0]["page_end"]) == (1, 2)


def test_duplicates_removed_across_docs():
    text = _sentences("dup", 10)
    pages = [_page(1, text, doc="a"), _page(1, text.upper() + "  ", doc="b")]
    chunks = chunk.chunk_pages(pages)
    assert len(chunks) == 1


def test_heading_detection_and_embed_prefix():
    body = _sentences("gst", 8)
    pages = [_page(1, f"LEDGER CREATION\n{body}\n2.1 Voucher Entry\n{body.replace('gst', 'vch')}")]
    chunks = chunk.chunk_pages(pages)
    assert [c["section"] for c in chunks] == ["LEDGER CREATION", "2.1 Voucher Entry"]
    assert chunks[0]["embed_text"].startswith("Doc > LEDGER CREATION\n")
    assert not chunk.is_heading("1. Press Alt+G to open Go To", "x" * 80)


def test_short_chunks_dropped():
    assert chunk.chunk_pages([_page(1, "Too short to keep, only a few words here.")]) == []
