"""python -m tally_rag.cli "How do I create a group?" [--show-chunks]"""
import argparse

from tally_rag.pipeline import answer


def _pages(d: dict) -> str:
    return f"p.{d['page_start']}" if d["page_start"] == d["page_end"] else f"p.{d['page_start']}-{d['page_end']}"


def main() -> None:
    ap = argparse.ArgumentParser(description="Ask the TallyPrime knowledge base.")
    ap.add_argument("question", nargs="+")
    ap.add_argument("--show-chunks", action="store_true", help="print retrieved chunks and scores")
    args = ap.parse_args()
    res = answer(" ".join(args.question))
    print(res["answer"])
    if res["citations"]:
        print("\nSources:")
        for c in res["citations"]:
            print(f"  [{c['n']}] {c['title']} ({c['doc_id']}, {_pages(c)})")
    if args.show_chunks:
        print("\nRetrieved:")
        for c in res["chunks"]:
            print(f"  {c['doc_id']:<26} {_pages(c):<10} rerank={c['scores']['rerank']:+.2f}  [{c['section'][:40]}]")
    print(f"\n({res['latency_ms']} ms)")


if __name__ == "__main__":
    main()
