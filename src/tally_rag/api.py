"""FastAPI service. Run: uvicorn tally_rag.api:app --port 8000"""
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, StringConstraints

from tally_rag.pipeline import answer


@asynccontextmanager
async def lifespan(app: FastAPI):
    from tally_rag.retrieve import get_retriever

    get_retriever()  # load embedder, reranker, indexes once at startup
    yield


app = FastAPI(title="TallyPrime RAG", lifespan=lifespan)


class QueryIn(BaseModel):
    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1000)]


class Citation(BaseModel):
    n: int
    chunk_id: str
    doc_id: str
    title: str
    page_start: int
    page_end: int


class QueryOut(BaseModel):
    answer: str
    citations: list[Citation]
    latency_ms: int


@app.get("/", response_class=HTMLResponse)
def home() -> str:
    """Minimal chat page (Streamlit can't run on serverless hosts)."""
    return (Path(__file__).parent / "static" / "index.html").read_text(encoding="utf-8")


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/query", response_model=QueryOut)
def query(body: QueryIn) -> QueryOut:
    try:
        res = answer(body.question)
    except RuntimeError as e:  # e.g. missing LLM key
        raise HTTPException(status_code=503, detail=str(e))
    return QueryOut(answer=res["answer"], citations=res["citations"], latency_ms=res["latency_ms"])
