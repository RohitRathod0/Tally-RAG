# Production readiness: is retrieval or the LLM failing?

**Short answer: retrieval is mostly fine. The failures came from the generation layer and two
code bugs, both now fixed, plus a refusal design that can't screen out TallyPrime-adjacent questions.
Two operational issues (LLM quota, CPU latency) block production use as configured.**

## How this was measured

- **Golden set** (`eval/golden.jsonl`): 69 questions.
  - 25 hand-written from the corpus.
  - 39 drafted by an LLM from sampled chunks (`eval/build_golden.py`), then reviewed against their source text; 6 of 45 drafts were rejected.
  - 5 TallyPrime-adjacent questions that the corpus can't answer.
  - 62 must be answered, 7 must be refused. All 6 documents are covered, including 8 questions from the OCR'd MCW manual.
- **Retrieval audit** (all 69, no LLM): Hit@5 and MRR of the gold page, plus where the score gate would block.
- **Answer audit** (`eval/diagnose.py`): the production path (retrieve, gate, generate), then one judge
  call that asks two separate questions:
  1. Did the retrieved context contain the reference facts?
  2. Does the answer match the reference?

  If the context lacked the facts, the failure is blamed on retrieval. If the context had them and the answer was still wrong, it is blamed on the LLM.

## Findings

### 1. Retrieval: healthy (not the bottleneck)

| Retriever (62 answerable) | Hit@5 | MRR@5 |
|---|---|---|
| Dense only | 0.887 | 0.762 |
| BM25 only | 0.823 | 0.658 |
| **Hybrid + rerank** | **0.919** | **0.770** |

Of the 5 hybrid misses, 3 retrieved a *different* document that covers the same topic (g25, g27, g30); the gold label was too narrow. Two are real misses:
- **g14 "create a new company"**: a chunk titled "Addition of New Member Company" outranks the company-creation pages. It is a "magnet" chunk: it also shows up at the top for g25.
- **g31 "purchase with IGST"**: it returns interstate *sales* pages instead of purchase pages.

In the answer audit, the judge rated the retrieved context sufficient for 21 of the 22 questions it graded.

### 2. LLM / generation: the actual failure source, mostly fixed

The first answer audit run (22 answerable questions) found 0 wrong answers and 6 partial ones:

| Cause | Questions | Status |
|---|---|---|
| **Truncation bug**: gpt-oss is a reasoning model, and its hidden reasoning tokens count against `max_tokens=600`, so long procedures were cut mid-sentence | q16, q21 | **Fixed**: `LLM_MAX_TOKENS=1500` plus `reasoning_effort=low`. q16 is now judged *correct*. |
| **Refusal-detection bug**: any reply containing "I couldn't find this…" was treated as a full refusal. A two-part answer that said "not found" for one part lost the part it did answer | q21 (on re-run) | **Fixed**: `is_refusal()` now only matches a reply that is essentially just the refusal sentence. A test covers it. |
| Minor omissions (left out a cheque-number step or a challan form name) | q07, q17 | Acceptable; tightening the prompt would help |
| Judge stricter than the question asked (e.g. q15 asked only for the key combination) | q02, q15 | Not a system fault |

### 3. Refusal: the score gate can't screen out TallyPrime-adjacent questions

The rerank-score gate cleanly separates clearly off-topic questions ("capital of France": -10.45).
TallyPrime-adjacent questions still score high and pass the gate:

| Question | Top rerank logit |
|---|---|
| How do I generate an e-invoice IRN from Python using the TallyPrime API? | +5.69 |
| How do I install TallyPrime on macOS? | +5.18 |
| How do I sync TallyPrime with my Shopify store? | +2.69 |
| What is the price of a TallyPrime Gold license? | +0.86 |

So for these questions the **LLM's own refusal is the real safeguard**. It worked on the Shopify question (correctly refused). The other four could not be verified before the Groq daily quota ran out.

The gate also wrongly refused one real question (g06, EPS slab, -1.47). The threshold moved from 0.25 to **-1.9**, midway between g06 at -1.47 and the hardest off-topic question at -2.31. On this set that fixes g06 without letting any must-refuse question through, but the margin is thin.

### 4. Ingestion: OCR now covers the sixth source

- **Before:** the MCW manual is fully scanned, so it contributed 0 chunks.
- **With Tesseract:** 43 pages and 50 chunks. Prose OCRs cleanly; screenshots and tables are noisy.
- **Bug found and fixed:** Tesseract misread shortcut keys (`AIt+F5`, `Alt#G`, `CtrI+A`). That breaks exactly the tokens users search for. They are now normalised during cleaning, with a test.

### 5. Operational blockers

- **LLM quota.** The Groq free tier allows 200k tokens per day for gpt-oss-120b. A question costs about 2.5k tokens, so that is **about 80 questions per day** for the whole system. A paid tier or another provider is needed. It also stopped this audit at 23 of 69 questions.
- **Latency.** Answers take about 5–6 s on this CPU before the LLM is even called, mostly from cross-encoder reranking of 30 candidates, plus about 3–5 s for the LLM. The fixes are a GPU, an ONNX/quantised reranker, or reranking 15 instead of 30.

## Before going to production

1. **Must:** move the LLM to a paid tier, or run a self-hosted model, and set rate-limit alerts.
2. **Must:** finish the answer audit for the 39 corpus questions and the 4 unverified refusal questions (commands below). Pass bar: correct + partial of at least 90%, and every must-refuse question refused.
3. **Must:** run retrieval on a GPU, or cut rerank candidates, to get p95 latency under 3 s.
4. **Should:** add an LLM-side "answerability" check, or refusal few-shot examples, for TallyPrime-adjacent questions instead of relying on the score gate.
5. **Should:** fix the magnet chunk (g14) by down-weighting very short or list-like chunks, or by adding section-title matching.
6. **Should:** log every query, the retrieved chunk ids, scores and `finish_reason` in production, so these audits can run on real traffic.

## Reproduce / finish the audit

```bash
python eval/diagnose.py --only q21,n02,n03,n04,n05     # re-check the fixes
python eval/diagnose.py --resume                       # run the remaining questions (resumable)
# A separate judge model reduces self-grading bias and saves generator quota:
JUDGE_MODEL=qwen/qwen3.8-27b python eval/diagnose.py --resume
```
