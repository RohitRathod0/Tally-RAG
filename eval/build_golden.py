"""Draft golden QA candidates from corpus chunks (LLM-assisted, then reviewed by hand).

Run: python eval/build_golden.py --per-doc 8  -> eval/golden_candidates.jsonl
Each candidate's gold location is the chunk it was written from. Candidates are reviewed and
the accepted ones are merged into eval/golden.jsonl.
"""
import argparse
import json
import random
import re
from collections import defaultdict
from pathlib import Path

from tally_rag.generate import openai_complete
from tally_rag.index import load_chunks

EVAL_DIR = Path(__file__).parent
PROMPT = """You are writing an evaluation set for a TallyPrime help assistant.
Read the PASSAGE and write ONE question a TallyPrime user might realistically ask whose full answer
is contained in the passage.
- Paraphrase: do not copy the passage heading or exact phrasing into the question.
- Prefer procedures (menu paths, steps), shortcut keys, configuration options or precise facts.
- The reference answer must use ONLY facts from the passage, be complete but concise (1-5 sentences
  or a short numbered list), and keep menu paths and keys exact.
- If the passage is a table of contents, an index, a cover page, an exercise with only data, or too
  noisy to support a clear question, set "usable" to false.
Reply with JSON only: {{"usable": true|false, "question": "...", "answer": "..."}}

PASSAGE ({title}, p.{page_start}-{page_end}, section "{section}"):
{text}"""


def good_chunk(c: dict) -> bool:
    t = c["text"]
    return (c["n_tokens"] >= 80 and t.count(" ... ") < 3 and not re.search(r"(?i)contents|index", c["section"])
            and sum(ch.isalpha() for ch in t) > 0.6 * len(t.replace(" ", "")))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-doc", type=int, default=8)
    ap.add_argument("--seed", type=int, default=11)
    args = ap.parse_args()
    by_doc = defaultdict(list)
    for c in load_chunks():
        if good_chunk(c):
            by_doc[c["doc_id"]].append(c)
    rng = random.Random(args.seed)
    out = EVAL_DIR / "golden_candidates.jsonl"
    with open(out, "w", encoding="utf-8") as f:
        for doc, chunks in by_doc.items():
            for c in rng.sample(chunks, min(args.per_doc, len(chunks))):
                raw = openai_complete(PROMPT.format(**c))
                m = re.search(r"\{.*\}", raw, re.S)
                try:
                    item = json.loads(m.group()) if m else {"usable": False}
                except json.JSONDecodeError:
                    item = {"usable": False}
                if not item.get("usable"):
                    continue
                f.write(json.dumps({
                    "question": item["question"], "reference_answer": item["answer"],
                    "expected": [{"doc_id": doc, "page": p} for p in range(c["page_start"], c["page_end"] + 1)],
                    "source_chunk": c["chunk_id"], "source_text": c["text"],
                }, ensure_ascii=False) + "\n")
                f.flush()
                print(f"{doc:<26} {item['question']}")


if __name__ == "__main__":
    main()
