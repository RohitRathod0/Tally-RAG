from fastapi.testclient import TestClient

from tally_rag import api


def fake_answer(q):
    return {"answer": "Use Gateway of Tally > Create > Group [1].", "latency_ms": 12, "refused": False,
            "chunks": [], "citations": [{"n": 1, "chunk_id": "d:1", "doc_id": "d", "title": "Doc",
                                         "page_start": 3, "page_end": 3}]}


# No `with` block, so the lifespan (model loading) does not run.
client = TestClient(api.app)


def test_query_ok(monkeypatch):
    monkeypatch.setattr(api, "answer", fake_answer)
    r = client.post("/query", json={"question": "How do I create a group?"})
    assert r.status_code == 200
    body = r.json()
    assert body["citations"][0]["doc_id"] == "d" and body["latency_ms"] == 12
    assert set(body) == {"answer", "citations", "latency_ms"}


def test_empty_question_is_422(monkeypatch):
    monkeypatch.setattr(api, "answer", fake_answer)
    assert client.post("/query", json={"question": ""}).status_code == 422
    assert client.post("/query", json={"question": "   "}).status_code == 422
    assert client.post("/query", json={}).status_code == 422


def test_missing_key_is_503(monkeypatch):
    def no_key(q):
        raise RuntimeError("LLM_API_KEY is not set.")

    monkeypatch.setattr(api, "answer", no_key)
    assert client.post("/query", json={"question": "x"}).status_code == 503


def test_home_serves_chat_page():
    r = client.get("/")
    assert r.status_code == 200 and "TallyPrime Assistant" in r.text


def test_health():
    assert client.get("/health").json() == {"status": "ok"}
