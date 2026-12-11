# TallyPrime RAG Query System

Ask TallyPrime questions in plain English ("How do I create a GST sales voucher?", "What is the shortcut to change the company?") and get answers drawn **only** from a fixed set of TallyPrime study guides and manuals, with a citation to the source document and page for every claim. When the knowledge base doesn't cover a question, the system says so instead of guessing.

## Architecture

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
[index] dense: bge-small-en-v1.5 (ONNX) ──► exact NumPy search (data/index/dense.npz)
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

Code lives in `src/tally_rag/`, with one module per stage: `ingest`, `chunk`, `index`, `retrieve`, `generate`, `pipeline`, `cli`, `api` and `ui`. Every stage can be run on its own with `python -m tally_rag.<module>`.

## Setup

Requires Python 3.11.

```bash
# 1. Install (inside a virtualenv)
pip install -r requirements-dev.txt   # requirements.txt alone = slim runtime deps for the API
cp .env.example .env          # then set LLM_API_KEY (Groq, model openai/gpt-oss-120b; any OpenAI-compatible endpoint works)

# 2. Place the manually downloaded PDFs (their sites block scripted downloads)
#    data/raw/scribd_study_guide.pdf        <- https://www.scribd.com/document/696054070/TALLY-PRIME-STUDY-GUIDE
#    data/raw/scribd_manual_accounting.pdf  <- https://www.scribd.com/document/986910449/Manual-Accounting-With-Tally-Prime
#    data/raw/stp_notes.pdf                 <- "Download PDF Notes" on https://www.stpcomputereducation.com/notes/tally-prime

# 3. Build the knowledge base (the three other PDFs download automatically)
python -m tally_rag.ingest && python -m tally_rag.chunk && python -m tally_rag.index --rebuild

# 4. Run it
python -m tally_rag.cli "How do I create a ledger?"
uvicorn tally_rag.api:app --port 8000          # POST /query {"question": "..."}, GET /health
streamlit run src/tally_rag/ui.py              # or open http://localhost:8000/ for the built-in chat page
```

To query the API:

```bash
curl -X POST localhost:8000/query -H "Content-Type: application/json" -d '{"question":"How do I create a godown?"}'
```

Tests run offline, with no API key and no model downloads: `pytest`. Evaluation: `python eval/run_eval.py` (generation metrics need `LLM_API_KEY`).

## Deploying to Vercel

**Live demo: https://tally-rag.vercel.app**: chat page at `/`, `POST /query`, `GET /health`.

Measured on the live deployment: about 8–10 s per answer. Retrieval and rerank take about 6–7 s on Vercel's CPU and the LLM 1–3 s. Off-topic questions are refused in about 7 s with no LLM call. A GPU host for the reranker would cut this to roughly the LLM time.

The API and a small chat page (served at `/`) deploy as one Vercel Python function (`api/index.py`). Streamlit can't run on Vercel, so the deployed UI is the built-in page.

```bash
vercel login                                   # once, opens a browser
vercel env add LLM_API_KEY production          # paste your key; never commit .env
vercel deploy --prod
```

If `models/` is missing from the upload (it is git-ignored), the function downloads the two ONNX models into `/tmp` on a cold start.

`.vercelignore` keeps `.env`, raw PDFs, tests and eval files out of the upload. The ONNX model files (`models/`, ~150 MB, downloaded automatically on first local run) and `data/index/` are uploaded with the function, so build the index locally first. Vercel has no GPUs: answers run on CPU, and a cold start loads the models.

### Changes from the PRD's fixed stack (made to fit Vercel's 500 MB limit)

- **sentence-transformers/PyTorch → fastembed (ONNX Runtime)**, for the same two models: `BAAI/bge-small-en-v1.5` and `Xenova/ms-marco-MiniLM-L-6-v2` (an ONNX export of `cross-encoder/ms-marco-MiniLM-L-6-v2`). The outputs were verified identical: embedding cosine 1.0, and the reranker logits differ by 0.0. PyTorch alone was 520 MB.
- **ChromaDB → a NumPy matrix with exact cosine search.** With 675 vectors the search takes under a millisecond and returns the same neighbours. Chroma pulled in about 165 MB of packages this app never uses.

To use a local model through Ollama, set `LLM_BASE_URL=http://localhost:11434/v1` and `LLM_MODEL=llama3.1`.

## Corpus

| doc_id | Source | Pages with text | Characters | Chunks |
|---|---|---|---|---|
| scribd_study_guide | TallyPrime Study Guide (Scribd) | 282 | 286,611 | 328 |
| tp6_advanced_sample | TallyPrime 6 Advanced Usage, sample | 41 | 85,006 | 84 |
| mcw_tally_manual | MCW Tally Manual (scanned, OCR) | 43 | 63,660 | 50 |
| stp_notes | STP Computer Education notes | 87 | 27,582 | 28 |
| uiit_course | UIIT Tally Prime Course | 86 | 56,644 | 83 |
| scribd_manual_accounting | Manual Accounting with Tally Prime (Scribd) | 56 | 58,719 | 102 |
| **Total** | | **595** | **578,222** | **675** |

47 pages were OCR'd with Tesseract: all 43 MCW pages plus 4 image-only pages in other documents.

Chunk length: minimum 40, median 168, maximum 579 tokens.

## Design decisions

- **Hybrid search (BM25 plus dense).** TallyPrime questions often hinge on exact tokens such as `Alt+F3`, `F11`, `GSTR-3B` or `Ctrl+A`. Dense embeddings blur these, while BM25 matches them exactly. The BM25 tokenizer keeps shortcuts intact, so `Alt + K` becomes the token `alt+k` plus its parts. Dense retrieval handles paraphrases such as "make a new account head" for "ledger creation". Reciprocal Rank Fusion (k=60) merges the two lists without needing their scores to be on the same scale.
- **Cross-encoder rerank.** The fused top 30 are re-scored by `ms-marco-MiniLM-L-6-v2`, which reads the query and the passage together. This mainly improves ordering: MRR rises from 0.906 (dense alone) to 0.949. It also yields a calibrated relevance logit, which the refusal gate uses.
- **Heading-aware chunks with a title and section prefix.** Sections are detected from ALL-CAPS lines, numbered headings such as `3.2.1` and short title lines. Chunks stay within a section and track `page_start` and `page_end` across page breaks, so citations point to real pages. The embedded text is prefixed with `"{title} > {section}"`, while the raw text is kept separately for display.
- **Citations.** Context passages are numbered `[1]` to `[5]`. The model must end every factual sentence with a marker. Markers are parsed and mapped back to doc and page, and markers that point to passages that weren't supplied are removed.
- **Refusal in two layers.** First, if the top rerank logit is below the threshold, the LLM is never called. This is cheap, deterministic and immune to hallucination. Second, the prompt tells the model to reply with a fixed refusal sentence when the passages don't contain the answer. The threshold, **-1.9**, was tuned on the 69-question golden set. The gate only screens out clearly off-topic queries: questions that sound like TallyPrime but aren't covered (e.g. "install on macOS") score high, so the LLM's refusal is the real safeguard for those (see [`eval/production_readiness.md`](eval/production_readiness.md)). You can override the threshold with `REFUSAL_THRESHOLD` in `.env`.
- **Reasoning-model budget.** gpt-oss spends part of `max_tokens` on hidden reasoning, and the PRD's 600 truncated long procedures. The defaults are now `LLM_MAX_TOKENS=1500` and `LLM_REASONING_EFFORT=low`, and truncations are logged.
- **Version tagging.** Every source carries a `product_version` tag in `sources.yaml`. Retrieval adds +0.1 to the rerank score for `tallyprime` chunks, and the prompt tells the model to prefer TallyPrime and to flag disagreements. After inspection, all six sources turned out to be TallyPrime material: ERP 9 appears only in history and migration notes. So the boost is currently uniform and is kept for when ERP 9 sources are added.

## Evaluation

The eval set is in `eval/questions.jsonl`: 25 questions written from the corpus, each with the expected doc and page and a reference answer. It contains 10 how-to, 5 shortcut, 5 GST/tax/report, 3 multi-hop and 2 out-of-KB questions. Full results are in [`eval/results.md`](eval/results.md).

**Golden set** (`eval/golden.jsonl`): 69 questions across all 6 documents. 62 must be answered and 7 must be refused, 5 of which are TallyPrime-adjacent. The full analysis of whether failures come from retrieval or the LLM is in [`eval/production_readiness.md`](eval/production_readiness.md).

| Retriever (62 answerable) | Hit@5 | MRR@5 |
|---|---|---|
| Dense only (bge-small) | 0.887 | 0.762 |
| BM25 only | 0.823 | 0.658 |
| Hybrid (RRF) + rerank | **0.919** | **0.770** |

Hybrid plus rerank beats both single retrievers. Three of its five misses still retrieved another document covering the same topic.

End-to-end answer accuracy on the golden set (generator `openai/gpt-oss-120b`; judge `qwen/qwen3.8-27b`, a different model family to avoid self-grading):

| Metric | Value |
|---|---|
| Answer correct vs reference | 48/62 (77%) |
| Correct or partially correct | 58/62 (94%) |
| Retrieved context contained the answer | 59/62 |
| Must-refuse questions refused | 6/7 |
| Truncated answers | 0 |

Failure attribution: 11 LLM (9 incomplete answers, 2 needless refusals), 3 retrieval, 1 refusal-gate leak. After a prompt fix (answer partial questions, refuse other software, list every step), a re-run of the failed questions, the must-refuse questions and a regression sample raised this to **50/62 correct (81%), 59/62 correct or partial, and 7/7 refusals**. Retrieval is not the bottleneck; the next gains come from the prompt. Details are in [`eval/production_readiness.md`](eval/production_readiness.md).

**First 25-question set** (`eval/questions.jsonl`, before OCR): hybrid and dense both reached Hit@5 1.000; MRR was 0.949 vs 0.906. Generation on that set (LLM `openai/gpt-oss-120b` on Groq, also used as the judge):

| Metric | Value |
|---|---|
| Refusal accuracy (all 25 questions) | 1.000 |
| Citation validity (every cited chunk was retrieved) | 1.000 |
| Answers carrying at least one citation | 0.957 (22/23) |
| Faithfulness, LLM-as-judge (1–5) | 4.70 |

One answer failed: q21, a multi-hop question about CGST in purchase vouchers. The cause was traced to two bugs, both now fixed: output truncation, and refusal detection discarding a partially answered reply. Using the same model as the judge is a known bias: it likely inflates the faithfulness score.

## Known limitations

- **Scribd and STP need manual downloads.** Scribd blocks scripted downloads, and the STP notes page only links to its PDF through JavaScript. Ingestion logs `MISSING: place file at …` and continues without them.
- **The MCW manual is entirely scanned.** All 43 pages are images, so it needs the Tesseract binary (on Windows: `winget install UB-Mannheim.TesseractOCR`); without it, the document contributes nothing. Prose OCRs cleanly. Screenshots and tables are noisy, and its letterhead isn't fully removed as a header. Common shortcut misreads (`AIt+F5`, `CtrI+A`) are normalised during cleaning.
- **LLM quota.** The Groq free tier (200k tokens per day for gpt-oss-120b) supports about 80 questions a day. Production needs a paid tier.
- **The TallyPrime 6 e-book is a sample**, mostly a table of contents plus the first chapters, so many topics it lists have no body text.
- **ERP 9 vs Prime.** All current sources are TallyPrime, but older material still uses ERP 9 menu wording. The prompt rule and the version boost only help if sources are tagged correctly.
- **PDF layout loss.** Arrow glyphs in menu paths are dropped by some PDFs. For example, "Gateway of Tally Create Ledger" loses its ">" separators. Tables are flattened into one cell per line.

## What I'd do next

- Finish the golden-set answer audit, and add an LLM-side answerability check for questions that sound like TallyPrime but aren't covered (see `eval/production_readiness.md`).
- Restore menu-path separators during extraction, using glyph-aware parsing.
- Add short conversation context so follow-up questions work ("and how do I delete it?").
