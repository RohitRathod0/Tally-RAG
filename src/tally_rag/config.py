"""Loads .env and exposes project-wide settings and paths."""
import os
import shutil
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
MODELS_DIR = ROOT / "models"  # ONNX model cache, shipped with the deployment


def runtime_path(path: Path) -> Path:
    """On read-only serverless filesystems (Vercel), copy `path` to /tmp once and use the copy."""
    if not os.getenv("VERCEL"):
        return path
    dest = Path("/tmp") / path.name
    if path.exists() and not dest.exists():
        shutil.copytree(path, dest)
    return dest  # if `path` wasn't shipped (e.g. models in a Git deploy), it is downloaded into /tmp
DENSE_PATH = INDEX_DIR / "dense.npz"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
REFUSAL_MESSAGE = "I couldn't find this in the TallyPrime knowledge base."


@dataclass(frozen=True)
class Settings:
    llm_base_url: str = os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1")
    llm_api_key: str = os.getenv("LLM_API_KEY", "")
    llm_model: str = os.getenv("LLM_MODEL", "openai/gpt-oss-120b")
    embed_model: str = os.getenv("EMBED_MODEL", "BAAI/bge-small-en-v1.5")
    rerank_model: str = os.getenv("RERANK_MODEL", "Xenova/ms-marco-MiniLM-L-6-v2")
    top_k_sparse: int = int(os.getenv("TOP_K_SPARSE", "20"))
    top_k_dense: int = int(os.getenv("TOP_K_DENSE", "20"))
    top_k_final: int = int(os.getenv("TOP_K_FINAL", "5"))
    # Rerank logit below which we refuse without calling the LLM. Tuned on the 69-question golden set:
    # it only screens clearly off-topic queries; TallyPrime-adjacent unanswerable ones score high and
    # are refused by the LLM instead.
    refusal_threshold: float = float(os.getenv("REFUSAL_THRESHOLD", "-1.9"))
    temperature: float = 0.1
    # The PRD's 600 assumed a non-reasoning model. Reasoning models (gpt-oss) spend part of this
    # budget on hidden reasoning tokens, which truncated long procedures; 1500 + low effort fixes it.
    max_tokens: int = int(os.getenv("LLM_MAX_TOKENS", "1500"))
    # Sent only for reasoning models that accept it (low | medium | high); empty = not sent.
    reasoning_effort: str = os.getenv(
        "LLM_REASONING_EFFORT", "low" if "gpt-oss" in os.getenv("LLM_MODEL", "openai/gpt-oss-120b") else "")

    def __repr__(self) -> str:
        d = asdict(self)
        d["llm_api_key"] = "***" if self.llm_api_key else "<unset>"
        return f"Settings({d})"


settings = Settings()
