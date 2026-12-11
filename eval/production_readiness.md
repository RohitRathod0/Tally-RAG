# Production readiness: is retrieval or the LLM failing?

**Short answer: mostly the LLM, not retrieval.** On a 69-question golden set:
- **Retrieval:** the context contained the needed facts for 59 of 62 answerable questions, and the gold page was in the top 5 for 92%.
- **Answers:** 48 of 62 (77%) are fully correct, and 58 of 62 (94%) are correct or partially correct.
- **Failure attribution:** 11 failures trace to the LLM (9 incomplete answers, 2 needless refusals), 3 to retrieval and 1 to the refusal gate.
- **Bugs fixed during the audit:** two (output truncation and refusal detection). Both are verified fixed.

Full per-question results: [`diagnosis.md`](diagnosis.md) and `diagnosis.jsonl`.


## Update: prompt fix (after this audit)

The §8 prompt was extended in three ways:
- answer the part of a question the context covers and name the part that isn't covered;
- refuse questions about other software (Busy, QuickBooks, SAP);
- include every step, shortcut and alternative path the passages give.

The 15 failed questions, all 7 must-refuse questions and 10 previously passing questions were re-run:

| | Before | After |
|---|---|---|
| Answer correct | 48/62 (77%) | **50/62 (81%)** |
| Correct or partially correct | 58/62 | **59/62 (95%)** |
| Must-refuse questions refused | 6/7 | **7/7** |

Fixed: q21 (the needless refusal of a two-part question), g07 (the missing Ctrl+F9) and n04 (the question about Busy is now refused). Nothing that previously passed got worse in the re-run sample. The other 38 passing questions were not re-run because of the daily LLM quota; a full re-run is `python eval/diagnose.py`. The pre-fix results are kept in `diagnosis_baseline.md`.

## How this was measured

- **Golden set** (`golden.jsonl`): 69 questions.
  - 25 hand-written from the corpus.
  - 39 drafted by an LLM from sampled chunks (`build_golden.py`), then reviewed against their source text; 6 of 45 drafts were rejected.
  - 5 TallyPrime-adjacent questions the corpus can't answer.
  - 62 must be answered, 7 must be refused. All 6 documents are covered, including 8 questions from the OCR'd MCW manual.
- **Answer audit** (`diagnose.py`): the production path (retrieve, gate, generate with `openai/gpt-oss-120b`), then a judge from a *different* model family (`qwen/qwen3.8-27b`). The judge answers two separate questions:
  1. Did the retrieved context contain the reference facts?
  2. Does the answer match the reference?

  If the context lacked the facts, the failure is blamed on retrieval. If the context had them and the answer was still wrong, it is blamed on the LLM.

## Results

| Metric | Value |
|---|---|
| Answer correct (judge vs reference) | **48/62 (77%)** |
| Correct or partially correct | **58/62 (94%)** |
| Retrieved context sufficient | 59/62 yes, 1 partial, 2 no |
| Gold page in top 5 (Hit@5) | 92% |
| Must-refuse questions refused | 6/7 |
| Answers truncated | 0 |

| Failure source | Count | Questions |
|---|---|---|
| LLM: incomplete answer (context had the facts) | 9 | q03, q07, q11, q15, q17, g07, g15, g16, g33 |
| LLM: refused although the context had the answer | 2 | q21, g30 |
| Retrieval: key facts missing from the top 5 | 3 | g14, g31, g21 (partial) |
| Gate leak: out-of-KB question answered | 1 | n04 |

### Retrieval: healthy

| Retriever (62 answerable) | Hit@5 | MRR@5 |
|---|---|---|
| Dense only | 0.887 | 0.762 |
| BM25 only | 0.823 | 0.658 |
| **Hybrid + rerank** | **0.919** | **0.770** |

Two real misses:
- **g14 "create a new company":** a chunk titled "Addition of New Member Company" outranks the company-creation pages.
- **g31 "purchase with IGST":** it returns interstate *sales* pages instead of purchase pages.

### LLM: the main source of failures

- **Incomplete answers (9):** each answer is right on the core fact but drops a secondary detail from the reference, such as a second shortcut, the cheque-number step or the PMT-06 challan. Some of these reflect a strict judge (q11 asked for one key and got the right key) more than a real error.
- **Needless refusals (2):** the §8 prompt is all-or-nothing ("if the context does not contain the answer, reply exactly…").
  - q21 is two-part. The CGST definition wasn't retrieved, so the model refused the whole question instead of answering the purchase-voucher part it had.
  - g30 asked about "purchase invoices", and the context describes the discount column for invoices generally.
- **Answering the wrong product (n04):** asked for a shortcut in *Busy* (a different accounting product), the model answered with a TallyPrime shortcut instead of refusing.

### Bugs found and fixed during the audit

| Bug | Effect | Fix | Verified |
|---|---|---|---|
| Reasoning tokens counted against `max_tokens=600` | Long procedures cut mid-sentence | `LLM_MAX_TOKENS=1500` plus `reasoning_effort=low` | 0 truncations in 69 |
| Any reply containing "I couldn't find this…" treated as a full refusal | Partially answered replies thrown away | `is_refusal()` only matches a reply that is essentially just the refusal sentence | unit test |
| Tesseract misread shortcuts (`AIt+F5`, `CtrI+A`) | Broke the tokens users search for | Normalised during cleaning | unit test, 0 left in corpus |

### Refusal gate

The rerank-score gate (threshold -1.9) blocks clearly off-topic questions ("capital of France": -10.45). TallyPrime-adjacent questions score high (+0.8 to +5.7) and pass, so for those the LLM's refusal is the safeguard. It held for 4 of the 5 adjacent questions; n04 is the exception.

## Operational

- **LLM quota:** the Groq free tier allows 200k tokens per day per model, about 80 questions per day. A paid tier is needed for real traffic.
- **Latency:** about 6 s per answer locally (about 2 s retrieval and rerank on CPU, the rest LLM). Vercel functions run on CPU only, so expect similar warm latency there, plus a cold start that loads the models.

## Recommended next fixes (in order)

1. **Prompt:** allow partial answers ("answer what the context covers and say which part isn't covered"), and refuse when the question is about a product other than TallyPrime. This targets q21, g30 and n04.
2. **Prompt:** ask for all steps, shortcuts and alternatives present in the cited passages, to reduce incomplete answers.
3. **Retrieval:** down-weight the "magnet" chunk (g14), and add query expansion such as "purchase" to "inward supply" for GST questions (g31).
4. **Ops:** a paid LLM tier, a warm instance or GPU for the reranker, and query logging (chunk ids, scores, `finish_reason`) for continuous evaluation.

## Reproduce

```bash
JUDGE_MODEL=qwen/qwen3.8-27b python eval/diagnose.py          # full run, writes diagnosis.md/.jsonl
JUDGE_MODEL=qwen/qwen3.8-27b python eval/diagnose.py --resume # continue after a quota stop
```
