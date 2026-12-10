"""Loads .env and exposes project-wide settings and paths."""
import os
from dataclasses import dataclass, asdict
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")

DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
INDEX_DIR = DATA_DIR / "index"
PAGES_PATH = PROCESSED_DIR / "pages.jsonl"
CHUNKS_PATH = PROCESSED_DIR / "chunks.jsonl"
BM25_PATH = INDEX_DIR / "bm25.pkl"
SOURCES_PATH = ROOT / "sources.yaml"
COLLECTION = "tally_kb"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
REFUSAL_MESSAGE = "I couldn't find this in the TallyPrime knowledge base."


@dataclass(frozen=True)
class Settings:
    llm_base_url: str = os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1")
    llm_api_key: str = os.getenv("LLM_API_KEY", "")
    llm_model: str = os.getenv("LLM_MODEL", "llama-3.3-70b-versatile")
    embed_model: str = os.getenv("EMBED_MODEL", "BAAI/bge-small-en-v1.5")
    rerank_model: str = os.getenv("RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
    top_k_sparse: int = int(os.getenv("TOP_K_SPARSE", "20"))
    top_k_dense: int = int(os.getenv("TOP_K_DENSE", "20"))
    top_k_final: int = int(os.getenv("TOP_K_FINAL", "5"))
    # Rerank logit below which we refuse without calling the LLM (tuned in Phase 7).
    refusal_threshold: float = float(os.getenv("REFUSAL_THRESHOLD", "0.25"))
    temperature: float = 0.1
    max_tokens: int = 600

    def __repr__(self) -> str:
        d = asdict(self)
        d["llm_api_key"] = "***" if self.llm_api_key else "<unset>"
        return f"Settings({d})"


settings = Settings()
