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

Code lives in `src/tally_rag/`, with one module per stage: `ingest`, `chunk`, `index`, `retrieve`, `generate`, `pipeline`, `cli`, `api` and `ui`. Every stage can be run on its own with `python -m tally_rag.<module>`.

## Setup

Requires Python 3.11.

```bash
# 1. Install (inside a virtualenv)
pip install -r requirements.txt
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
streamlit run src/tally_rag/ui.py
```

To query the API:

```bash
curl -X POST localhost:8000/query -H "Content-Type: application/json" -d '{"question":"How do I create a godown?"}'
```

Tests run offline, with no API key and no model downloads: `pytest`. Evaluation: `python eval/run_eval.py` (generation metrics need `LLM_API_KEY`).

To use a local model through Ollama, set `LLM_BASE_URL=http://localhost:11434/v1` and `LLM_MODEL=llama3.1`.

## Corpus

| doc_id | Source | Pages with text | Characters | Chunks |
|---|---|---|---|---|
| scribd_study_guide | TallyPrime Study Guide (Scribd) | 279 | 285,214 | 325 |
| tp6_advanced_sample | TallyPrime 6 Advanced Usage, sample | 41 | 85,008 | 84 |
| mcw_tally_manual | MCW Tally Manual | 0 of 43 (scanned) | 0 | 0 |
| stp_notes | STP Computer Education notes | 87 | 27,582 | 28 |
| uiit_course | UIIT Tally Prime Course | 85 | 55,653 | 83 |
| scribd_manual_accounting | Manual Accounting with Tally Prime (Scribd) | 56 | 58,723 | 102 |
| **Total** | | **548** | **512,180** | **622** |

Chunk length: minimum 40, median 156, maximum 558 tokens.

## Design decisions

- **Hybrid search (BM25 plus dense).** TallyPrime questions often hinge on exact tokens such as `Alt+F3`, `F11`, `GSTR-3B` or `Ctrl+A`. Dense embeddings blur these, while BM25 matches them exactly. The BM25 tokenizer keeps shortcuts intact, so `Alt + K` becomes the token `alt+k` plus its parts. Dense retrieval handles paraphrases such as "make a new account head" for "ledger creation". Reciprocal Rank Fusion (k=60) merges the two lists without needing their scores to be on the same scale.
- **Cross-encoder rerank.** The fused top 30 are re-scored by `ms-marco-MiniLM-L-6-v2`, which reads the query and the passage together. This mainly improves ordering: MRR rises from 0.906 (dense alone) to 0.949. It also yields a calibrated relevance logit, which the refusal gate uses.
- **Heading-aware chunks with a title and section prefix.** Sections are detected from ALL-CAPS lines, numbered headings such as `3.2.1` and short title lines. Chunks stay within a section and track `page_start` and `page_end` across page breaks, so citations point to real pages. The embedded text is prefixed with `"{title} > {section}"`, while the raw text is kept separately for display.
- **Citations.** Context passages are numbered `[1]` to `[5]`. The model must end every factual sentence with a marker. Markers are parsed and mapped back to doc and page, and markers that point to passages that weren't supplied are removed.
- **Refusal in two layers.** First, if the top rerank logit is below the threshold, the LLM is never called. This is cheap, deterministic and immune to hallucination. Second, the prompt tells the model to reply with a fixed refusal sentence when the passages don't contain the answer. The threshold, **0.25**, was tuned in `eval/run_eval.py`: answerable questions score at least +2.99 and off-topic queries at most -2.50, so it sits in the middle of a wide gap. You can override it with `REFUSAL_THRESHOLD` in `.env`.
- **Version tagging.** Every source carries a `product_version` tag in `sources.yaml`. Retrieval adds +0.1 to the rerank score for `tallyprime` chunks, and the prompt tells the model to prefer TallyPrime and to flag disagreements. After inspection, all six sources turned out to be TallyPrime material: ERP 9 appears only in history and migration notes. So the boost is currently uniform and is kept for when ERP 9 sources are added.

## Evaluation

The eval set is in `eval/questions.jsonl`: 25 questions written from the corpus, each with the expected doc and page and a reference answer. It contains 10 how-to, 5 shortcut, 5 GST/tax/report, 3 multi-hop and 2 out-of-KB questions. Full results are in [`eval/results.md`](eval/results.md).

| Retriever | Hit@5 | MRR@5 |
|---|---|---|
| Dense only (bge-small) | 1.000 | 0.906 |
| BM25 only | 0.870 | 0.761 |
| Hybrid (RRF) + rerank | **1.000** | **0.949** |

Hybrid plus rerank clearly beats BM25. It ties dense on Hit@5, since both reach the ceiling of this 23-question set, and wins on ranking quality (MRR). A larger or harder question set would be needed to separate them on Hit@5.

Generation (LLM `openai/gpt-oss-120b` on Groq, also used as the judge):

| Metric | Value |
|---|---|
| Refusal accuracy (all 25 questions) | 1.000 |
| Citation validity (every cited chunk was retrieved) | 1.000 |
| Answers carrying at least one citation | 0.957 (22/23) |
| Faithfulness, LLM-as-judge (1–5) | 4.70 |

One answer failed: q21, a multi-hop question about CGST in purchase vouchers. It had no citations and a faithfulness score of 1. Using the same model as the judge is a known bias: it likely inflates the faithfulness score.

## Known limitations

- **Scribd and STP need manual downloads.** Scribd blocks scripted downloads, and the STP notes page only links to its PDF through JavaScript. Ingestion logs `MISSING: place file at …` and continues without them.
- **The MCW manual is entirely scanned.** All 43 pages are images. OCR via `pytesseract` runs automatically when the Tesseract binary is installed (on Windows: `winget install UB-Mannheim.TesseractOCR`). Without it, that document contributes nothing. OCR quality on its screenshots and tables has not been measured.
- **The TallyPrime 6 e-book is a sample**, mostly a table of contents plus the first chapters, so many topics it lists have no body text.
- **ERP 9 vs Prime.** All current sources are TallyPrime, but older material still uses ERP 9 menu wording. The prompt rule and the version boost only help if sources are tagged correctly.
- **PDF layout loss.** Arrow glyphs in menu paths are dropped by some PDFs. For example, "Gateway of Tally Create Ledger" loses its ">" separators. Tables are flattened into one cell per line.

## What I'd do next

- Add OCR for the MCW manual and a harder eval set (paraphrased questions and questions with conflicting sources) to separate hybrid from dense on Hit@5.
- Restore menu-path separators during extraction, using glyph-aware parsing.
- Add short conversation context so follow-up questions work ("and how do I delete it?").
