"""Evaluate retrieval (3 configs) and generation; tune the refusal threshold; write eval/results.md.

Run: python eval/run_eval.py [--write-threshold] [--skip-generation]
"""
import argparse
import json
import re
import statistics
import sys
from pathlib import Path

from tally_rag.config import REFUSAL_MESSAGE, ROOT, settings
from tally_rag.generate import format_context, generate, openai_complete
from tally_rag.retrieve import get_retriever

EVAL_DIR = Path(__file__).parent
K = 5
# Extra off-topic probes used ONLY to pick the refusal threshold (not scored as questions).
OFF_TOPIC_PROBES = [
    "How do I use SAP FICO?", "What is the boiling point of water?", "Who won the 2011 cricket world cup?",
    "How do I configure a Kubernetes ingress?", "Write a poem about the sea.",
    "How do I create a pivot table in Excel?", "What is the GDP of Japan?",
]
JUDGE_PROMPT = """Rate how faithful the ANSWER is to the CONTEXT on a 1-5 scale.
5 = every claim is supported by the context; 3 = mostly supported with some unsupported details;
1 = largely unsupported or contradicts the context. Reply with a single digit only.

CONTEXT:
{context}

QUESTION: {question}

ANSWER:
{answer}"""


def load_questions() -> list[dict]:
    return [json.loads(l) for l in (EVAL_DIR / "questions.jsonl").read_text(encoding="utf-8").splitlines()]


def first_hit_rank(chunks, expected) -> int | None:
    for rank, c in enumerate(chunks, start=1):
        if any(e["doc_id"] == c.doc_id and c.page_start <= e["page"] <= c.page_end for e in expected):
            return rank
    return None


def retrieval_eval(r, questions) -> tuple[dict, dict]:
    in_kb = [q for q in questions if not q["expect_refusal"]]
    results, failures = {}, {}
    for mode in ("dense", "bm25", "hybrid"):
        ranks = [first_hit_rank(r.retrieve(q["question"], mode=mode, top_k=K), q["expected"]) for q in in_kb]
        results[mode] = {
            "hit@5": sum(x is not None for x in ranks) / len(ranks),
            "mrr": sum(1 / x for x in ranks if x) / len(ranks),
        }
        failures[mode] = [q["id"] for q, x in zip(in_kb, ranks) if x is None]
    return results, failures


def tune_threshold(r, questions) -> tuple[float, list[float], list[float]]:
    top = lambda q: r.retrieve(q)[0].scores["rerank"]
    pos = [top(q["question"]) for q in questions if not q["expect_refusal"]]
    neg = [top(q["question"]) for q in questions if q["expect_refusal"]] + [top(q) for q in OFF_TOPIC_PROBES]
    # Midpoint of the gap between the hardest negative and the weakest positive (if they separate);
    # otherwise the value maximising accuracy over candidate cut points.
    if max(neg) < min(pos):
        thr = (max(neg) + min(pos)) / 2
    else:
        cands = sorted(pos + neg)
        thr = max(cands, key=lambda t: sum(p >= t for p in pos) + sum(n < t for n in neg))
    return round(thr, 2), pos, neg


def judge(question, chunks, answer) -> int | None:
    out = openai_complete(JUDGE_PROMPT.format(context=format_context(chunks), question=question, answer=answer))
    m = re.search(r"[1-5]", out)
    return int(m.group()) if m else None


def generation_eval(r, questions, threshold) -> tuple[dict, list[dict]]:
    rows = []
    for q in questions:
        chunks = r.retrieve(q["question"])
        if chunks[0].scores["rerank"] < threshold:
            res = {"answer": REFUSAL_MESSAGE, "citations": [], "refused": True}
        else:
            res = generate(q["question"], chunks)
        retrieved = {c.chunk_id for c in chunks}
        valid = [c["chunk_id"] in retrieved for c in res["citations"]]
        score = None if res["refused"] else judge(q["question"], chunks, res["answer"])
        rows.append({"id": q["id"], "expect_refusal": q["expect_refusal"], "refused": res["refused"],
                     "n_citations": len(valid), "valid_citations": sum(valid), "faithfulness": score,
                     "answer": res["answer"]})
    answered = [x for x in rows if not x["refused"]]
    judged = [x["faithfulness"] for x in answered if x["faithfulness"]]
    total_c = sum(x["n_citations"] for x in rows)
    metrics = {
        "refusal_accuracy": sum(x["refused"] == x["expect_refusal"] for x in rows) / len(rows),
        "citation_validity": (sum(x["valid_citations"] for x in rows) / total_c) if total_c else None,
        "answers_with_citations": (sum(x["n_citations"] > 0 for x in answered) / len(answered)) if answered else None,
        "faithfulness_mean": statistics.mean(judged) if judged else None,
    }
    return metrics, rows


def write_threshold(value: float) -> None:
    path = ROOT / "src" / "tally_rag" / "config.py"
    src = path.read_text(encoding="utf-8")
    src = re.sub(r'(os\.getenv\("REFUSAL_THRESHOLD", ")[^"]*(")', rf"\g<1>{value}\g<2>", src)
    path.write_text(src, encoding="utf-8")


def fmt(x):
    return "n/a" if x is None else f"{x:.3f}" if isinstance(x, float) else str(x)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write-threshold", action="store_true", help="write tuned threshold into config.py")
    ap.add_argument("--skip-generation", action="store_true")
    args = ap.parse_args()

    questions = load_questions()
    r = get_retriever()
    ret, failures = retrieval_eval(r, questions)
    thr, pos, neg = tune_threshold(r, questions)
    if args.write_threshold:
        write_threshold(thr)

    gen, rows, gen_note = None, [], ""
    if args.skip_generation:
        gen_note = "skipped (--skip-generation)"
    elif not settings.llm_api_key and "localhost" not in settings.llm_base_url:
        gen_note = "skipped: LLM_API_KEY not set"
    else:
        gen, rows = generation_eval(r, questions, thr)

    n_in = sum(not q["expect_refusal"] for q in questions)
    lines = [
        "# Evaluation results", "",
        f"{len(questions)} questions ({n_in} answerable, {len(questions) - n_in} out-of-KB). "
        f"Retrieval scored on answerable questions: a hit means a top-{K} chunk's page range contains an "
        "expected (doc_id, page).", "",
        "## Retrieval", "",
        "| Config | Hit@5 | MRR@5 | Misses |", "|---|---|---|---|",
    ]
    names = {"dense": "Dense only (bge-small)", "bm25": "BM25 only", "hybrid": "Hybrid (BM25+dense, RRF) + rerank"}
    for mode, m in ret.items():
        lines.append(f"| {names[mode]} | {m['hit@5']:.3f} | {m['mrr']:.3f} | {', '.join(failures[mode]) or '-'} |")
    lines += [
        "", "## Refusal threshold", "",
        f"Top rerank logit, answerable questions: min {min(pos):+.2f}, median {statistics.median(pos):+.2f}. "
        f"Off-topic ({len(neg)} = 2 eval + {len(OFF_TOPIC_PROBES)} probes): max {max(neg):+.2f}, "
        f"median {statistics.median(neg):+.2f}.", "",
        f"Chosen threshold: **{thr}**" + (" (written to config)" if args.write_threshold else ""), "",
        "## Generation", "",
    ]
    if gen:
        lines += [f"LLM: `{settings.llm_model}` via `{settings.llm_base_url}`. Judge: same model.", "",
                  "| Metric | Value |", "|---|---|",
                  f"| Refusal accuracy (all {len(rows)} questions) | {fmt(gen['refusal_accuracy'])} |",
                  f"| Citation validity (cited chunk was retrieved) | {fmt(gen['citation_validity'])} |",
                  f"| Answers carrying at least one citation | {fmt(gen['answers_with_citations'])} |",
                  f"| Faithfulness, LLM-as-judge (1-5) | {fmt(gen['faithfulness_mean'])} |", "",
                  "| id | expect refusal | refused | citations (valid/total) | faithfulness |",
                  "|---|---|---|---|---|"]
        lines += [f"| {x['id']} | {x['expect_refusal']} | {x['refused']} | {x['valid_citations']}/{x['n_citations']} "
                  f"| {fmt(x['faithfulness'])} |" for x in rows]
    else:
        lines.append(f"_{gen_note}_")
    (EVAL_DIR / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))

    if ret["hybrid"]["hit@5"] <= max(ret["dense"]["hit@5"], ret["bm25"]["hit@5"]):
        print("\nWARNING: hybrid+rerank does not beat both single retrievers on Hit@5.", file=sys.stderr)


if __name__ == "__main__":
    main()
