"""Build the dense (Chroma + bge-small) and sparse (BM25) indexes from chunks.jsonl.

Run: python -m tally_rag.index --rebuild
"""
import argparse
import json
import pickle
import re
import time
from functools import lru_cache
from pathlib import Path
from typing import Callable

import chromadb
from rank_bm25 import BM25Okapi

from tally_rag.config import BM25_PATH, CHUNKS_PATH, COLLECTION, INDEX_DIR, QUERY_PREFIX, settings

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
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(settings.embed_model)


def embed_docs(texts: list[str]) -> list[list[float]]:
    return get_embedder().encode(texts, normalize_embeddings=True, batch_size=32,
                                 show_progress_bar=False).tolist()


def embed_query(query: str) -> list[float]:
    return get_embedder().encode(QUERY_PREFIX + query, normalize_embeddings=True).tolist()


def chroma_client(index_dir: Path = INDEX_DIR):
    return chromadb.PersistentClient(path=str(index_dir / "chroma"))


def load_chunks(path: Path = CHUNKS_PATH) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines()]


def build(chunks: list[dict], index_dir: Path = INDEX_DIR,
          embed: Callable[[list[str]], list[list[float]]] = embed_docs):
    """Drop and recreate both indexes. Returns (collection, bm25)."""
    index_dir.mkdir(parents=True, exist_ok=True)
    client = chroma_client(index_dir)
    if COLLECTION in [c.name for c in client.list_collections()]:
        client.delete_collection(COLLECTION)
    col = client.create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})
    vectors = embed([c["embed_text"] for c in chunks])
    meta_keys = ("doc_id", "title", "page_start", "page_end", "section", "product_version")
    for i in range(0, len(chunks), 500):
        batch = chunks[i:i + 500]
        col.add(ids=[c["chunk_id"] for c in batch], embeddings=vectors[i:i + 500],
                documents=[c["text"] for c in batch],
                metadatas=[{k: c[k] for k in meta_keys} for c in batch])

    bm25 = BM25Okapi([tokenize(c["embed_text"]) for c in chunks])
    with open(index_dir / BM25_PATH.name, "wb") as f:
        pickle.dump({"bm25": bm25, "chunk_ids": [c["chunk_id"] for c in chunks]}, f)
    return col, bm25


def load_bm25(path: Path = BM25_PATH) -> dict:
    with open(path, "rb") as f:
        return pickle.load(f)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebuild", action="store_true", help="drop and rebuild both indexes")
    args = ap.parse_args()
    if args.rebuild:
        chunks = load_chunks()
        t0 = time.perf_counter()
        col, _ = build(chunks)
        print(f"Built index in {time.perf_counter() - t0:.1f}s: {col.count()} vectors, "
              f"BM25 over {len(chunks)} chunks")
    col = chroma_client().get_collection(COLLECTION)
    q = "how to create a ledger"
    res = col.query(query_embeddings=[embed_query(q)], n_results=3)
    print(f"\nTop-3 dense hits for {q!r}:")
    for cid, dist, meta, doc in zip(res["ids"][0], res["distances"][0], res["metadatas"][0],
                                    res["documents"][0]):
        print(f"  {cid:<32} p.{meta['page_start']}-{meta['page_end']}  sim={1 - dist:.3f}  "
              f"[{meta['section']}]  {doc[:90]!r}")
