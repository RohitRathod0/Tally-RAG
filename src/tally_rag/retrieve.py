"""Hybrid retrieval: BM25 + dense -> RRF fusion -> cross-encoder rerank -> version boost.

Run: python -m tally_rag.retrieve "how to create a ledger"
"""
import sys
from dataclasses import dataclass, field
from functools import lru_cache

from tally_rag import index
from tally_rag.config import MODELS_DIR, runtime_path, settings

RRF_K = 60
FUSED_TOP = 30
PRIME_BOOST = 0.1


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    title: str
    page_start: int
    page_end: int
    section: str
    text: str
    product_version: str
    scores: dict = field(default_factory=dict)

    @property
    def score(self) -> float:
        return self.scores.get("final", 0.0)


def rrf(rankings: list[list[str]], k: int = RRF_K) -> list[tuple[str, float]]:
    """Reciprocal Rank Fusion: score(d) = sum over rankings of 1 / (k + rank), rank from 1."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, cid in enumerate(ranking, start=1):
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda kv: kv[1], reverse=True)


def apply_boost(chunks: list[Chunk]) -> list[Chunk]:
    """final = rerank (+0.1 if TallyPrime); stable sort so ties keep their prior order otherwise."""
    for c in chunks:
        c.scores["final"] = c.scores["rerank"] + (PRIME_BOOST if c.product_version == "tallyprime" else 0.0)
    return sorted(chunks, key=lambda c: c.scores["final"], reverse=True)


class Retriever:
    """Loads chunks, BM25, the dense index and the cross-encoder once."""

    def __init__(self):
        self.chunks = {c["chunk_id"]: c for c in index.load_chunks()}
        bm = index.load_bm25()
        self.bm25, self.bm25_ids = bm["bm25"], bm["chunk_ids"]
        self.dense = index.DenseIndex.load()
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        # ms-marco-MiniLM-L-6-v2 via ONNX Runtime: same logits as the PyTorch CrossEncoder.
        self.reranker = TextCrossEncoder(settings.rerank_model, cache_dir=str(runtime_path(MODELS_DIR)))
        index.get_embedder()  # warm up

    def _chunk(self, cid: str, **scores) -> Chunk:
        c = self.chunks[cid]
        return Chunk(cid, c["doc_id"], c["title"], c["page_start"], c["page_end"], c["section"],
                     c["text"], c["product_version"], dict(scores))

    def bm25_search(self, query: str, k: int) -> list[str]:
        scores = self.bm25.get_scores(index.tokenize(query))
        top = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)[:k]
        return [self.bm25_ids[i] for i in top if scores[i] > 0]

    def dense_search(self, query: str, k: int) -> list[str]:
        return [cid for cid, _ in self.dense.search(index.embed_query(query), k)]

    def retrieve(self, query: str, mode: str = "hybrid", top_k: int | None = None) -> list[Chunk]:
        """mode: 'hybrid' (full pipeline), 'dense' or 'bm25' (single retriever, no rerank; for eval)."""
        top_k = top_k or settings.top_k_final
        if mode == "dense":
            return [self._chunk(c, dense_rank=r) for r, c in
                    enumerate(self.dense_search(query, top_k), 1)]
        if mode == "bm25":
            return [self._chunk(c, bm25_rank=r) for r, c in
                    enumerate(self.bm25_search(query, top_k), 1)]

        sparse = self.bm25_search(query, settings.top_k_sparse)
        dense = self.dense_search(query, settings.top_k_dense)
        fused = rrf([sparse, dense])[:FUSED_TOP]
        cands = [
            self._chunk(cid, rrf=s,
                        bm25_rank=sparse.index(cid) + 1 if cid in sparse else None,
                        dense_rank=dense.index(cid) + 1 if cid in dense else None)
            for cid, s in fused
        ]
        logits = list(self.reranker.rerank(query, [self.chunks[c.chunk_id]["embed_text"] for c in cands],
                                           batch_size=8))
        for c, s in zip(cands, logits):
            c.scores["rerank"] = float(s)
        return apply_boost(cands)[:top_k]


@lru_cache(maxsize=1)
def get_retriever() -> Retriever:
    return Retriever()


def retrieve(query: str) -> list[Chunk]:
    return get_retriever().retrieve(query)


if __name__ == "__main__":
    queries = sys.argv[1:] or [
        "How do I create a ledger?",
        "How to record a GST sales voucher?",
        "What is the shortcut key to change the company?",
        "How to view the trial balance report?",
        "How do I create a company in TallyPrime?",
    ]
    for q in queries:
        print(f"\n=== {q}")
        for c in retrieve(q):
            s = c.scores
            print(f"  {c.doc_id:<26} p.{c.page_start}-{c.page_end:<4} final={s['final']:+.2f} "
                  f"rerank={s['rerank']:+.2f} rrf={s['rrf']:.4f}  [{c.section[:40]}]")
