"""Build the dense (bge-small vectors, exact NumPy search) and sparse (BM25) indexes from chunks.jsonl.

Run: python -m tally_rag.index --rebuild

Dense index: ChromaDB was replaced by a plain NumPy matrix so the deployment fits Vercel's 500 MB
function limit (Chroma pulled ~165 MB of unused packages). With ~700 normalised vectors an exact
dot-product search takes well under a millisecond and returns the same neighbours as Chroma's
cosine search.
"""
import argparse
import json
import pickle
import re
import time
from functools import lru_cache
from pathlib import Path
from typing import Callable

import numpy as np
from rank_bm25 import BM25Okapi

from tally_rag.config import BM25_PATH, CHUNKS_PATH, DENSE_PATH, INDEX_DIR, MODELS_DIR, QUERY_PREFIX, runtime_path, settings

_TOKEN = re.compile(r"[a-z0-9]+(?:\+[a-z0-9]+)*")


def tokenize(text: str) -> list[str]:
    """Lowercase word tokens. Shortcuts like 'Alt + K' become 'alt+k' plus the parts 'alt', 'k'."""
    text = re.sub(r"\s*\+\s*", "+", text.lower())
    out = []
    for tok in _TOKEN.findall(text):
        out.append(tok)
        if "+" in tok:
            out.extend(tok.split("+"))
    return out


@lru_cache(maxsize=1)
def get_embedder():
    """bge-small via ONNX Runtime (fastembed). Same weights as the sentence-transformers model,
    without PyTorch, so it fits a serverless bundle. Output vectors are L2-normalised."""
    from fastembed import TextEmbedding

    return TextEmbedding(settings.embed_model, cache_dir=str(runtime_path(MODELS_DIR)))


def embed_docs(texts: list[str]) -> list[list[float]]:
    return [v.tolist() for v in get_embedder().embed(texts, batch_size=32)]


def embed_query(query: str) -> list[float]:
    return next(iter(get_embedder().embed([QUERY_PREFIX + query]))).tolist()


class DenseIndex:
    """Exact cosine search over L2-normalised vectors."""

    def __init__(self, vectors: np.ndarray, ids: list[str]):
        self.vectors = np.asarray(vectors, dtype=np.float32)
        self.ids = list(ids)

    def count(self) -> int:
        return len(self.ids)

    def search(self, query_vec, k: int) -> list[tuple[str, float]]:
        sims = self.vectors @ np.asarray(query_vec, dtype=np.float32)
        top = np.argsort(-sims)[:k]
        return [(self.ids[i], float(sims[i])) for i in top]

    def save(self, path: Path) -> None:
        np.savez(path, vectors=self.vectors, ids=np.array(self.ids))

    @classmethod
    def load(cls, path: Path = DENSE_PATH) -> "DenseIndex":
        data = np.load(path)
        return cls(data["vectors"], [str(i) for i in data["ids"]])


def load_chunks(path: Path = CHUNKS_PATH) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines()]


def build(chunks: list[dict], index_dir: Path = INDEX_DIR,
          embed: Callable[[list[str]], list[list[float]]] = embed_docs):
    """Rebuild both indexes from scratch (overwrites the files). Returns (dense, bm25)."""
    index_dir.mkdir(parents=True, exist_ok=True)
    dense = DenseIndex(np.array(embed([c["embed_text"] for c in chunks])), [c["chunk_id"] for c in chunks])
    dense.save(index_dir / DENSE_PATH.name)
    bm25 = BM25Okapi([tokenize(c["embed_text"]) for c in chunks])
    with open(index_dir / BM25_PATH.name, "wb") as f:
        pickle.dump({"bm25": bm25, "chunk_ids": [c["chunk_id"] for c in chunks]}, f)
    return dense, bm25


def load_bm25(path: Path = BM25_PATH) -> dict:
    with open(path, "rb") as f:
        return pickle.load(f)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebuild", action="store_true", help="drop and rebuild both indexes")
    args = ap.parse_args()
    chunks = load_chunks()
    if args.rebuild:
        t0 = time.perf_counter()
        dense, _ = build(chunks)
        print(f"Built index in {time.perf_counter() - t0:.1f}s: {dense.count()} vectors, "
              f"BM25 over {len(chunks)} chunks")
    by_id = {c["chunk_id"]: c for c in chunks}
    q = "how to create a ledger"
    print(f"\nTop-3 dense hits for {q!r}:")
    for cid, sim in DenseIndex.load().search(embed_query(q), 3):
        c = by_id[cid]
        print(f"  {cid:<32} p.{c['page_start']}-{c['page_end']}  sim={sim:.3f}  "
              f"[{c['section']}]  {c['text'][:90]!r}")
