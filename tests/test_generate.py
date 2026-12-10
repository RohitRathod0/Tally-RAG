from tally_rag import pipeline
from tally_rag.config import REFUSAL_MESSAGE
from tally_rag.generate import build_prompt, generate, parse_citations
from tally_rag.retrieve import Chunk


def _chunks(n=3, rerank=5.0):
    return [Chunk(f"d:{i}", f"doc{i}", f"Title {i}", i, i + 1, "S", f"text {i}", "tallyprime",
                  {"rerank": rerank, "final": rerank}) for i in range(1, n + 1)]


def test_parse_valid_invalid_and_repeated_markers():
    text, cits = parse_citations("Go to Create [1]. Then save [3][1]. Bogus [7].", _chunks())
    assert text == "Go to Create [1]. Then save [3][1]. Bogus."
    assert [c["n"] for c in cits] == [1, 3]
    assert cits[1] == {"n": 3, "chunk_id": "d:3", "doc_id": "doc3", "title": "Title 3",
                       "page_start": 3, "page_end": 4}


def test_parse_comma_list_markers():
    text, cits = parse_citations("Fact [1, 2].", _chunks())
    assert text == "Fact [1][2]." and [c["n"] for c in cits] == [1, 2]


def test_parse_gpt_oss_style_markers():
    text, cits = parse_citations("Press Alt+G【1†p.35】【3†p.65】.", _chunks())
    assert text == "Press Alt+G[1][3]." and [c["n"] for c in cits] == [1, 3]


def test_prompt_numbers_chunks_with_title_and_page():
    p = build_prompt("Q?", _chunks(2))
    assert "[1] Title 1 (p.1-2, tallyprime)\ntext 1" in p and p.endswith("Question: Q?")


def test_generate_with_mocked_llm():
    out = generate("q", _chunks(), complete=lambda prompt: "Press Ctrl+A to save [2].")
    assert out["citations"][0]["doc_id"] == "doc2" and not out["refused"]


def test_llm_refusal_returns_no_citations():
    out = generate("q", _chunks(), complete=lambda p: f'"{REFUSAL_MESSAGE}" [1]')
    assert out == {"answer": REFUSAL_MESSAGE, "citations": [], "refused": True}


def test_partial_not_found_keeps_the_answered_part():
    raw = ("CGST is the central tax on intrastate supplies [1]. To enter it, open Purchase (F9) and select "
           f"the CGST and SGST ledgers [2]. {REFUSAL_MESSAGE[:-1]} for the exact rate table.")
    out = generate("q", _chunks(), complete=lambda p: raw)
    assert not out["refused"] and [c["n"] for c in out["citations"]] == [1, 2]


class FakeRetriever:
    def __init__(self, rerank):
        self.rerank = rerank

    def retrieve(self, q):
        return _chunks(rerank=self.rerank)


def test_low_score_refuses_without_calling_llm():
    def boom(prompt):
        raise AssertionError("LLM must not be called")

    out = pipeline.answer("capital of France?", retriever=FakeRetriever(-8.0), complete=boom)
    assert out["refused"] and out["answer"] == REFUSAL_MESSAGE and out["citations"] == []
    assert len(out["chunks"]) == 3 and "latency_ms" in out


def test_high_score_calls_llm():
    out = pipeline.answer("ledger?", retriever=FakeRetriever(6.0), complete=lambda p: "Yes [1].")
    assert out["answer"] == "Yes [1]." and out["citations"][0]["n"] == 1
