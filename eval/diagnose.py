"""Answer-accuracy eval with failure attribution (retrieval vs refusal gate vs LLM).

For every golden question: retrieve -> generate (same path as production) -> one judge call that
compares the RAG answer to the reference answer AND checks whether the retrieved context contained
the reference facts. Failures are attributed from those two signals.

Run: python eval/diagnose.py [--limit N]   -> eval/diagnosis.md, eval/diagnosis.jsonl
"""
import argparse
import json
import os
import re
import statistics
import time
from collections import Counter
from pathlib import Path

from tally_rag.config import REFUSAL_MESSAGE, settings
from tally_rag.generate import build_prompt, chat_completion, format_context, is_refusal, parse_citations
from tally_rag.retrieve import get_retriever

EVAL_DIR = Path(__file__).parent
JUDGE_MODEL = os.getenv("JUDGE_MODEL", settings.llm_model)
JUDGE_PROMPT = """You are grading a TallyPrime question-answering system.

QUESTION: {question}

REFERENCE ANSWER (ground truth written from the source documents):
{reference}

RETRIEVED CONTEXT given to the system:
{context}

SYSTEM ANSWER:
{answer}

Grade two things independently:
1. context_sufficient: does the RETRIEVED CONTEXT contain the facts needed for the reference answer?
   "yes" (all key facts), "partial" (some key facts missing), "no" (key facts absent).
2. answer_verdict: compare the SYSTEM ANSWER to the REFERENCE ANSWER on the key facts (menu paths,
   keys, steps, definitions). Extra correct detail is fine. "correct", "partial" (some key facts
   missing or slightly wrong), "incorrect" (wrong or missing the point), or "refused" (system said it
   could not find the answer).
Reply with JSON only:
{{"context_sufficient": "...", "answer_verdict": "...", "reason": "<one short sentence>"}}"""


def chat(prompt: str, model: str, max_tokens: int) -> tuple[str, str]:
    return chat_completion(prompt, model=model, max_tokens=max_tokens)


def first_hit_rank(chunks, expected):
    for rank, c in enumerate(chunks, start=1):
        if any(e["doc_id"] == c.doc_id and c.page_start <= e["page"] <= c.page_end for e in expected):
            return rank
    return None


def attribute(q: dict, row: dict) -> str:
    if q["expect_refusal"]:
        return "ok" if row["refused"] else ("gate_leak" if row["gate"] == "pass" else "llm_hallucination")
    v, ctx = row["answer_verdict"], row["context_sufficient"]
    if v == "correct":
        return "ok"
    if row["finish_reason"] == "length":
        return "llm_truncated"
    if row["gate"] == "refused":
        return "gate_false_refusal" if ctx == "yes" else "retrieval_miss"
    if ctx in ("no", "partial"):
        return "retrieval_miss" if ctx == "no" else "retrieval_partial"
    return "llm_over_refusal" if v == "refused" else "llm_error"


def run_one(r, q: dict) -> dict:
    chunks = r.retrieve(q["question"])
    top = chunks[0].scores["rerank"]
    row = {"id": q["id"], "category": q["category"], "question": q["question"],
           "gold_rank": first_hit_rank(chunks, q["expected"]) if q["expected"] else None,
           "top_rerank": round(top, 2), "finish_reason": None,
           "retrieved": [f"{c.doc_id} p.{c.page_start}-{c.page_end}" for c in chunks]}
    if top < settings.refusal_threshold:
        row.update(gate="refused", answer=REFUSAL_MESSAGE, refused=True, citations=0)
    else:
        raw, row["finish_reason"] = chat(build_prompt(q["question"], chunks), settings.llm_model,
                                         settings.max_tokens)
        refused = is_refusal(raw)
        answer, cits = parse_citations(raw, chunks)
        row.update(gate="pass", answer=REFUSAL_MESSAGE if refused else answer, refused=refused,
                   citations=len(cits))
    if q["expect_refusal"]:
        row.update(context_sufficient=None, answer_verdict=None, reason="")
    else:
        out, _ = chat(JUDGE_PROMPT.format(question=q["question"], reference=q["reference_answer"],
                                          context=format_context(chunks), answer=row["answer"]),
                      JUDGE_MODEL, 2000)
        m = re.search(r"\{.*\}", out, re.S)
        j = json.loads(m.group()) if m else {}
        row.update(context_sufficient=j.get("context_sufficient", "?"),
                   answer_verdict=j.get("answer_verdict", "?"), reason=j.get("reason", out[:200]))
    row["attribution"] = attribute(q, row)
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int)
    ap.add_argument("--file", default="golden.jsonl")
    ap.add_argument("--resume", action="store_true", help="keep rows already in diagnosis.jsonl")
    ap.add_argument("--only", help="comma-separated ids to (re)run, e.g. q16,q21")
    args = ap.parse_args()
    qs = [json.loads(l) for l in (EVAL_DIR / args.file).read_text(encoding="utf-8").splitlines()]
    qs = qs[: args.limit] if args.limit else qs
    out_path = EVAL_DIR / "diagnosis.jsonl"
    done = {}
    if (args.resume or args.only) and out_path.exists():
        done = {d["id"]: d for d in map(json.loads, out_path.read_text(encoding="utf-8").splitlines())}
    only = set(args.only.split(",")) if args.only else None
    r = get_retriever()
    rows = []
    with open(out_path, "w", encoding="utf-8") as f:
        for q in qs:
            if q["id"] in done and (only is None or q["id"] not in only):
                rows.append(done[q["id"]])
                f.write(json.dumps(done[q["id"]], ensure_ascii=False) + "\n")
                continue
            if only is not None and q["id"] not in only and q["id"] not in done:
                continue
            t0 = time.perf_counter()
            row = run_one(r, q)
            row["seconds"] = round(time.perf_counter() - t0, 1)
            rows.append(row)
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            print(f"{row['id']:<5} {row['attribution']:<20} gold@{row['gold_rank']}  {q['question'][:70]}")
    ids = {r["id"] for r in rows}
    write_report([q for q in qs if q["id"] in ids], rows)


def write_report(qs, rows) -> None:
    ans = [r for r, q in zip(rows, qs) if not q["expect_refusal"]]
    neg = [r for r, q in zip(rows, qs) if q["expect_refusal"]]
    attr = Counter(r["attribution"] for r in rows)
    verdict = Counter(r["answer_verdict"] for r in ans)
    ctx = Counter(r["context_sufficient"] for r in ans)
    hit = sum(r["gold_rank"] is not None for r in ans) / len(ans)
    lines = [
        "# Answer accuracy and failure attribution", "",
        f"{len(qs)} golden questions ({len(ans)} answerable, {len(neg)} must-refuse). "
        f"Generator `{settings.llm_model}`, judge `{JUDGE_MODEL}`, refusal threshold {settings.refusal_threshold}.", "",
        "## Headline", "", "| Metric | Value |", "|---|---|",
        f"| Answer correct (judge vs reference) | {verdict['correct']}/{len(ans)} ({verdict['correct'] / len(ans):.0%}) |",
        f"| Correct or partially correct | {verdict['correct'] + verdict['partial']}/{len(ans)} |",
        f"| Retrieved context sufficient (judge) | {ctx['yes']}/{len(ans)} yes, {ctx['partial']} partial, {ctx['no']} no |",
        f"| Gold page in top-5 (Hit@5) | {hit:.0%} |",
        f"| Must-refuse questions refused | {sum(r['refused'] for r in neg)}/{len(neg)} |",
        f"| Answers truncated by max_tokens | {sum(r['finish_reason'] == 'length' for r in rows)} |",
        f"| Median latency per question (s, incl. judge) | {statistics.median(r['seconds'] for r in rows)} |", "",
        "## Where failures come from", "", "| Attribution | Count | Meaning |", "|---|---|---|",
    ]
    meaning = {
        "ok": "answer correct / correctly refused",
        "retrieval_miss": "key facts not in the top-5 context",
        "retrieval_partial": "top-5 context had only part of the answer",
        "gate_false_refusal": "context was sufficient but the score gate refused",
        "gate_leak": "out-of-KB question passed the score gate and was answered",
        "llm_error": "context was sufficient but the LLM answer was wrong/incomplete",
        "llm_over_refusal": "context was sufficient but the LLM said not found",
        "llm_truncated": "LLM output cut off by max_tokens",
        "llm_hallucination": "LLM answered an out-of-KB question",
    }
    for k, v in attr.most_common():
        lines.append(f"| {k} | {v} | {meaning.get(k, '')} |")
    lines += ["", "## Failures", "", "| id | attribution | gold@ | ctx | verdict | judge reason |", "|---|---|---|---|---|---|"]
    for r in rows:
        if r["attribution"] != "ok":
            lines.append(f"| {r['id']} | {r['attribution']} | {r['gold_rank']} | {r['context_sufficient']} | "
                         f"{r['answer_verdict']} | {str(r['reason']).replace('|', '/')} |")
    (EVAL_DIR / "diagnosis.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
