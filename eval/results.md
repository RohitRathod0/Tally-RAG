# Evaluation results

25 questions (23 answerable, 2 out-of-KB). Retrieval scored on answerable questions: a hit means a top-5 chunk's page range contains an expected (doc_id, page).

## Retrieval

| Config | Hit@5 | MRR@5 | Misses |
|---|---|---|---|
| Dense only (bge-small) | 1.000 | 0.906 | - |
| BM25 only | 0.870 | 0.761 | q02, q11, q18 |
| Hybrid (BM25+dense, RRF) + rerank | 1.000 | 0.949 | - |

## Refusal threshold

Top rerank logit, answerable questions: min +2.99, median +7.98. Off-topic (9 = 2 eval + 7 probes): max -2.50, median -10.45.

Chosen threshold: **0.25**

## Generation

LLM: `openai/gpt-oss-120b` via `https://api.groq.com/openai/v1`. Judge: same model.

| Metric | Value |
|---|---|
| Refusal accuracy (all 25 questions) | 1.000 |
| Citation validity (cited chunk was retrieved) | 1.000 |
| Answers carrying at least one citation | 0.957 |
| Faithfulness, LLM-as-judge (1-5) | 4.696 |

| id | expect refusal | refused | citations (valid/total) | faithfulness |
|---|---|---|---|---|
| q01 | False | False | 2/2 | 5 |
| q02 | False | False | 3/3 | 5 |
| q03 | False | False | 2/2 | 5 |
| q04 | False | False | 1/1 | 5 |
| q05 | False | False | 2/2 | 5 |
| q06 | False | False | 2/2 | 5 |
| q07 | False | False | 2/2 | 4 |
| q08 | False | False | 1/1 | 5 |
| q09 | False | False | 1/1 | 5 |
| q10 | False | False | 1/1 | 5 |
| q11 | False | False | 1/1 | 5 |
| q12 | False | False | 1/1 | 5 |
| q13 | False | False | 1/1 | 5 |
| q14 | False | False | 2/2 | 5 |
| q15 | False | False | 1/1 | 5 |
| q16 | False | False | 3/3 | 5 |
| q17 | False | False | 2/2 | 5 |
| q18 | False | False | 4/4 | 5 |
| q19 | False | False | 2/2 | 5 |
| q20 | False | False | 2/2 | 5 |
| q21 | False | False | 0/0 | 1 |
| q22 | False | False | 2/2 | 5 |
| q23 | False | False | 2/2 | 3 |
| q24 | True | True | 0/0 | n/a |
| q25 | True | True | 0/0 | n/a |
