# PRD: TallyPrime RAG Query System

> **Instructions for Claude Code. Read these first.**
> - Do the work **one phase at a time**, in order. At the end of each phase, run that phase's tests, show the output, and **stop**. Wait for me to say "next" before you start the next phase.
> - **Strict scope.** Build only what this PRD lists. Don't write speculative code, don't add "future-proofing" abstractions, and don't pull in extra frameworks (no LangChain, no LlamaIndex).
> - **Every module must be testable on its own**, either with a `pytest` file or a `python -m` entrypoint that prints something you can check.
> - If a step fails (a download is blocked, a PDF has no text, an API key is missing), stop and tell me what failed and what you need. Don't swap in a workaround without asking.
> - Keep secrets in `.env` only. Never commit `.env` or downloaded PDFs.

---

## 1. Context

This is a take-home assignment: build a RAG-based query system whose knowledge base is a set of TallyPrime study guides and manuals (links in §3). A user asks a TallyPrime question in natural language, such as "How do I create a GST sales voucher?" or "What is the shortcut to change the company?". The system answers **only from those documents**, cites the source document and page, and says plainly when the answer isn't in the knowledge base.

**What the reviewer will judge:** retrieval quality, how well answers stay grounded in the sources, clean code, a working demo, and a clear README.

## 2. Scope

**In scope**
- Ingest 6 sources (PDFs plus one HTML page) into one normalized text corpus with page-level metadata
- Chunking, embeddings, and a persistent vector index
- Hybrid retrieval (BM25 + dense) followed by a cross-encoder rerank
- Answer generation through an LLM, with inline citations and refusal when the KB has no answer
- A CLI, a FastAPI `/query` endpoint, and a minimal Streamlit chat UI
- A small eval set with metrics, and a README

**Out of scope:** user auth, multi-tenancy, conversation memory across sessions, uploading docs from the UI, fine-tuning, Docker/K8s deployment, agents/tool-calling.

## 3. Knowledge-base sources

| id | Source | Type | How to acquire |
|---|---|---|---|
| `scribd_study_guide` | https://www.scribd.com/document/696054070/TALLY-PRIME-STUDY-GUIDE | Scribd | **Manual.** Scribd blocks scripted downloads. I'll download it and put it at `data/raw/scribd_study_guide.pdf`. |
| `tp6_advanced_sample` | https://tallyprimebook.com/wp-content/uploads/2025/04/SAMPLE-COPY-TallyPrime-6-Advanced-Usage-e-Book-PDF.pdf | PDF | Script download |
| `mcw_tally_manual` | https://mcw-madurai.ac.in/wp-content/uploads/2024/06/tally-manual.pdf | PDF | Script download |
| `stp_notes` | https://www.stpcomputereducation.com/notes/tally-prime | HTML | Script fetch, extract main text (one "page" per H2 section) |
| `uiit_course` | https://uiit.net/study/Tally%20Prime%20Course%20UIIT.pdf | PDF | Script download |
| `scribd_manual_accounting` | https://www.scribd.com/document/986910449/Manual-Accounting-With-Tally-Prime | Scribd | **Manual.** I'll put it at `data/raw/scribd_manual_accounting.pdf`. |

The source list lives in `sources.yaml` (id, url, type, local_path, title). If a manual file is missing, ingestion logs a clear warning and continues with the other sources. It must not crash.

**Known data issue: version mixing.** Some of these docs may describe **Tally.ERP 9** rather than TallyPrime, and menus and shortcuts differ between the two (for example, the Gateway of Tally layout and `Alt+F3` vs `Alt+K`/`F3`). Each document gets a `product_version` tag (`tallyprime` / `erp9` / `mixed`), set manually in `sources.yaml` after Phase 1 inspection. When answering, prefer TallyPrime chunks, and if sources disagree, say so.

## 4. Architecture

```
sources.yaml
   │
   ▼
[ingest] download/fetch ──► extract text per page (PyMuPDF; OCR fallback if page text < 50 chars)
   │                         └─► data/processed/pages.jsonl   {doc_id, page, text, title, product_version}
   ▼
[chunk] heading-aware recursive split, ~500 tokens, 80 overlap
   │                         └─► data/processed/chunks.jsonl  {chunk_id, doc_id, page_start, page_end, section, text}
   ▼
[index] dense: bge-small-en-v1.5 ──► ChromaDB (persistent, data/index/)
        sparse: BM25 (rank_bm25) ──► data/index/bm25.pkl
   │
   ▼
[retrieve] query ─► BM25 top-20 + dense top-20 ─► RRF fusion ─► cross-encoder rerank ─► top-5
   │
   ▼
[generate] grounded prompt + top-5 chunks ─► LLM ─► answer with [doc_id p.X] citations / refusal
   │
   ▼
[serve] CLI · FastAPI POST /query · Streamlit UI
```

## 5. Tech stack (fixed, don't substitute)

- Python 3.11, `uv` or `pip` + `requirements.txt`
- Extraction: `pymupdf`; OCR fallback: `pytesseract` (only if Phase 1 finds scanned pages); HTML: `httpx` + `trafilatura`
- Chunking: custom (≈80 lines), token counting via `tiktoken` (`cl100k_base`)
- Embeddings: `sentence-transformers` → `BAAI/bge-small-en-v1.5` (local, free)
- Vector DB: `chromadb` (persistent client)
- Sparse: `rank_bm25`
- Reranker: `cross-encoder/ms-marco-MiniLM-L-6-v2`
- LLM: one client via the `openai` SDK with a configurable `base_url`, so the same code runs with OpenAI, Groq, or local Ollama. Values come from `.env`.
- API: `fastapi` + `uvicorn`; UI: `streamlit`
- Tests: `pytest`

## 6. Repo layout

```
tally-rag/
├── README.md
├── PRD.md
├── requirements.txt
├── .env.example
├── .gitignore              # .env, data/raw, data/index, __pycache__
├── sources.yaml
├── src/tally_rag/
│   ├── config.py           # loads .env + constants
│   ├── ingest.py           # download + extract → pages.jsonl
│   ├── chunk.py            # pages.jsonl → chunks.jsonl
│   ├── index.py            # chunks.jsonl → chroma + bm25
│   ├── retrieve.py         # hybrid + RRF + rerank
│   ├── generate.py         # prompt + LLM call + citation parse
│   ├── pipeline.py         # answer(query) -> {answer, citations, chunks}
│   ├── cli.py              # python -m tally_rag.cli "question"
│   ├── api.py              # FastAPI
│   └── ui.py               # Streamlit
├── eval/
│   ├── questions.jsonl     # ~25 Q with expected doc_id/page + reference answer
│   └── run_eval.py
├── data/{raw,processed,index}/
└── tests/
    ├── test_ingest.py
    ├── test_chunk.py
    ├── test_index.py
    ├── test_retrieve.py
    ├── test_generate.py
    └── test_api.py
```

---

## 7. Phases

### Phase 0: Scaffold
**Tasks:** create the repo layout, `requirements.txt`, `.env.example`, `.gitignore`, `config.py`, and `sources.yaml` with all 6 entries. Run `git init`.
**`.env.example`:**
```
LLM_BASE_URL=https://api.groq.com/openai/v1
LLM_API_KEY=
LLM_MODEL=llama-3.3-70b-versatile
EMBED_MODEL=BAAI/bge-small-en-v1.5
RERANK_MODEL=cross-encoder/ms-marco-MiniLM-L-6-v2
TOP_K_SPARSE=20
TOP_K_DENSE=20
TOP_K_FINAL=5
```
**Gate:** `pip install -r requirements.txt` succeeds, and `python -c "from tally_rag import config; print(config.settings)"` prints the settings.

### Phase 1: Ingestion
**Tasks**
- `ingest.py`: for each source in `sources.yaml`:
  - `pdf`: download to `data/raw/{id}.pdf` if it's not already there (timeout 60s, browser User-Agent), then extract the text of each page with PyMuPDF.
  - `scribd`: don't download. Use the local file if it exists, otherwise log `MISSING: place file at <path>` and skip.
  - `html`: fetch the page, extract the main content with trafilatura, and split it into pseudo-pages by heading.
  - If a page has fewer than 50 characters of text, flag it as `needs_ocr`. Run OCR only if `pytesseract` is installed; otherwise just count those pages.
  - Clean the text: remove repeated headers and footers (lines that appear on more than 50% of a doc's pages), collapse whitespace, and fix hyphenated line breaks.
- Write `data/processed/pages.jsonl`.
- Print a summary table: doc_id, pages, chars, needs_ocr count, status.
**Tests (`test_ingest.py`):** header/footer removal on a synthetic 3-page sample; a missing scribd file gives a skip, not an exception; every output row has the required keys.
**Gate:** I see the summary table. Then **stop and show me 2 sample pages from each doc**, so I can set `product_version` in `sources.yaml` and decide whether OCR is needed.

### Phase 2: Chunking
**Tasks**
- `chunk.py`: work out section headings using simple heuristics (ALL-CAPS lines, numbered headings like `1.2`, or short lines followed by body text). Split recursively within sections: paragraph, then sentence, then hard cut. Target 500 tokens with 80 tokens of overlap.
- Keep `page_start`/`page_end` accurate when a chunk crosses a page boundary.
- Prefix each chunk's embedded text with `"{title} > {section}\n"`, which helps retrieval. Store the raw text separately for display.
- Drop chunks under 40 tokens. Deduplicate exact and near-duplicate chunks across docs (normalized-text hash).
**Tests:** no chunk exceeds 600 tokens; overlap is present; page ranges are correct for a chunk that spans 2 pages; duplicates are removed.
**Gate:** print chunk count per doc, the token-length histogram (min/median/max), and 3 random chunks.

### Phase 3: Indexing
**Tasks**
- `index.py`: embed with bge-small. Docs use no prefix; queries use the `"Represent this sentence for searching relevant passages: "` prefix. Normalize embeddings, upsert into the Chroma collection `tally_kb` with metadata, then build BM25 over lowercased tokenized text and pickle it.
- Make it idempotent: rebuilding drops and recreates both indexes.
- Add a CLI: `python -m tally_rag.index --rebuild`.
**Tests:** the collection count equals the number of chunks; BM25 returns the right chunk for an exact-term query on a fixture.
**Gate:** index build time, the count, and the top-3 dense hits for "how to create a ledger".

### Phase 4: Retrieval
**Tasks**
- `retrieve.py`: `retrieve(query) -> list[Chunk]`:
  1. BM25 top-20 and dense top-20
  2. Reciprocal Rank Fusion (k=60)
  3. Cross-encoder rerank of the fused top-30, keeping the top-5
  4. A light boost (+0.1 to the rerank score) for chunks with `product_version == tallyprime`
- Return each chunk's scores, so the UI can show them.
**Tests:** RRF on hand-made rankings gives the expected order; the boost changes the order when scores tie.
**Gate:** for 5 sample queries (ledger creation, GST voucher, a shortcut key, the trial balance report, company creation), print the top-5 with doc_id, page, and score.

### Phase 5: Generation
**Tasks**
- `generate.py` with the system prompt in §8. Number the context chunks `[1]..[5]`, each with a doc title and page.
- Parse `[n]` markers in the answer and map them to `{doc_id, title, page_start, page_end}`. Remove any marker that refers to a chunk that wasn't provided.
- **Refusal:** if the top rerank score is below a threshold (tune it in Phase 7; start at 0.0 logit), skip the LLM and return the fixed "not found in the knowledge base" message.
- `pipeline.py`: `answer(query) -> {answer, citations, chunks, latency_ms}`.
- `cli.py`: `python -m tally_rag.cli "How do I create a group?"`
**Tests:** citation parsing (valid, invalid, and repeated markers); the refusal path is triggered by a mocked low score; the LLM call is mocked, so tests need no API key.
**Gate:** CLI answers for the 5 Phase 4 queries, plus 2 off-topic queries ("What is the capital of France?", "How do I use SAP FICO?"), which must be refused.

### Phase 6: Serving
**Tasks**
- `api.py`: `POST /query {question: str}` returns `{answer, citations[], latency_ms}`; `GET /health`. Load the models once at startup.
- `ui.py`: Streamlit chat. Show the answer with clickable-looking citations, plus an expander "Sources" that lists the retrieved chunks (doc title, page, score, text snippet).
**Tests:** `test_api.py` uses FastAPI's TestClient with a mocked pipeline: 200 on a valid request, 422 on an empty question.
**Gate:** `uvicorn tally_rag.api:app` plus one curl call, and `streamlit run src/tally_rag/ui.py` launches. Give me the commands; I'll take the screenshots.

### Phase 7: Evaluation
**Tasks**
- `eval/questions.jsonl`: 25 questions **written from the actual corpus**. Open chunks and write questions whose answers sit on a known doc/page. The mix:
  - 10 how-to (masters, vouchers)
  - 5 shortcut/navigation
  - 5 GST/tax/reports
  - 3 multi-hop (the answer needs 2 chunks)
  - 2 out-of-KB, where the expected result is a refusal
- `run_eval.py` reports:
  - **Retrieval:** Hit@5 and MRR, comparing expected doc_id + page against retrieved page ranges, for three configs: dense-only, BM25-only, and hybrid+rerank
  - **Generation:** refusal accuracy, citation validity (each cited chunk was actually retrieved), and an LLM-as-judge faithfulness score (1–5) against the retrieved context
- Tune the refusal threshold from the score distribution and write the chosen value to config.
- Write the results to `eval/results.md` as a table.
**Gate:** the results table. Hybrid+rerank should beat both single retrievers on Hit@5. If it doesn't, stop and show me the failures before changing anything.

### Phase 8: README and polish
**README sections:** problem; architecture diagram (copy from §4); setup (the 4 commands: install → place Scribd PDFs → ingest/chunk/index → run); design decisions and why (hybrid search, rerank, citations, refusal threshold, version tagging); eval results table; known limitations (Scribd needs a manual download, the sample e-book is partial, ERP 9 vs Prime mixing, OCR quality); what I'd do next (3 bullets max).
**Gate:** a fresh clone, following the README exactly, works end to end.

---

## 8. Generation prompt

```
You are a TallyPrime assistant. Answer ONLY using the numbered context passages below.

Rules:
- Every factual sentence must end with a citation like [1] or [2][3].
- If the context does not contain the answer, reply exactly:
  "I couldn't find this in the TallyPrime knowledge base."
- For step-by-step procedures, use a numbered list and keep menu paths exact
  (e.g. Gateway of Tally > Create > Ledger).
- If passages describe Tally.ERP 9 and TallyPrime differently, prefer TallyPrime
  and briefly note the difference.
- Do not use outside knowledge. Do not invent shortcut keys.

Context:
{numbered_chunks}

Question: {question}
```
Settings: temperature 0.1, max_tokens 600.

## 9. Definition of done
- [ ] All 6 sources are ingested (or clearly reported missing), and the corpus stats are in the README
- [ ] `pytest` passes with no network calls and no API key
- [ ] CLI, API, and UI all answer with citations to doc + page
- [ ] Off-topic questions are refused
- [ ] `eval/results.md` has a 3-config retrieval comparison and generation metrics
- [ ] A fresh-clone README run works
- [ ] No secrets or PDFs are committed

## 10. Open questions for the reviewer (I ask these; Claude Code doesn't block on them)
1. Is there a preferred LLM or embedding provider, or are open-source/local models fine?
2. Expected interface: CLI/API is enough, or is a UI required?
3. Should the demo be hosted, or is running it locally plus a screen recording OK?
4. Deadline?
