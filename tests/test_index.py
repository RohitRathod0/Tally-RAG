import hashlib

from tally_rag import index


def fake_embed(texts):
    """Deterministic 16-d vectors so the test needs no model download."""
    out = []
    for t in texts:
        h = hashlib.sha256(t.encode()).digest()
        v = [b / 255 for b in h[:16]]
        n = sum(x * x for x in v) ** 0.5
        out.append([x / n for x in v])
    return out


CHUNKS = [
    {"chunk_id": f"d:{i:04d}", "doc_id": "d", "title": "Doc", "page_start": i, "page_end": i,
     "section": "S", "product_version": "tallyprime", "text": t, "embed_text": f"Doc > S\n{t}"}
    for i, t in enumerate([
        "Create a ledger from Gateway of Tally > Create > Ledger.",
        "Press Alt+K to open the Company menu and alter the company.",
        "The trial balance report shows closing balances of all ledgers.",
        "Godowns are storage locations for stock items.",
    ])
]


def test_dense_count_matches_chunks_and_rebuild_is_idempotent(tmp_path):
    index.build(CHUNKS, index_dir=tmp_path, embed=fake_embed)
    index.build(CHUNKS, index_dir=tmp_path, embed=fake_embed)
    assert index.DenseIndex.load(tmp_path / "dense.npz").count() == len(CHUNKS)


def test_dense_search_returns_nearest_by_cosine(tmp_path):
    index.build(CHUNKS, index_dir=tmp_path, embed=fake_embed)
    dense = index.DenseIndex.load(tmp_path / "dense.npz")
    query = fake_embed([CHUNKS[2]["embed_text"]])[0]
    (top_id, sim), *_ = dense.search(query, 2)
    assert top_id == "d:0002" and abs(sim - 1.0) < 1e-5


def test_bm25_exact_term_query(tmp_path):
    index.build(CHUNKS, index_dir=tmp_path, embed=fake_embed)
    data = index.load_bm25(tmp_path / "bm25.pkl")
    scores = data["bm25"].get_scores(index.tokenize("godowns storage"))
    assert data["chunk_ids"][max(range(len(scores)), key=scores.__getitem__)] == "d:0003"
    scores = data["bm25"].get_scores(index.tokenize("Alt + K"))
    assert data["chunk_ids"][max(range(len(scores)), key=scores.__getitem__)] == "d:0001"


def test_tokenize_shortcuts():
    assert index.tokenize("Press Ctrl + A") == ["press", "ctrl+a", "ctrl", "a"]
