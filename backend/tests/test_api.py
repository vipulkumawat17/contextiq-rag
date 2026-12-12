"""Phase 5 + 6: the HTTP API, called the way the web page calls it.

FastAPI's TestClient sends real HTTP requests to the app without starting
a server. We swap get_services() for one that returns the fakes from
conftest.py, so no request reaches Gemini, Cohere or Qdrant Cloud.
"""
import pytest
from fastapi.testclient import TestClient

from app import main
from app.llm import NO_ANSWER
from app.rerank import Reranker
from app.vectorstore import VectorStore

from .conftest import FakeEmbedder, FakeGenerator, make_settings

PETS = {"title": "Pets", "text": "# Pets\nWell-behaved dogs are welcome in the office on Fridays."}


@pytest.fixture
def client(monkeypatch):
    s = make_settings(max_upload_mb=1)
    store = VectorStore(s)
    store.ensure_collection()
    svc = main.Services(s, store, FakeEmbedder(), Reranker(s), FakeGenerator())
    monkeypatch.setattr(main, "get_services", lambda: svc)
    monkeypatch.setattr(main.settings, "app_password", None)  # ignore APP_PASSWORD in your .env
    monkeypatch.setattr(main, "query_limiter", main.RateLimiter(0))  # no limit, unless a test sets one
    return TestClient(main.app)


def test_health_needs_no_keys(client):
    h = client.get("/api/health").json()
    assert h["status"] == "ok" and h["password_required"] is False


def test_paste_list_ask_delete(client):
    r = client.post("/api/ingest/text", json=PETS)
    assert r.status_code == 200 and r.json()["source"] == "pasted-pets"

    sources = client.get("/api/sources").json()
    assert sources["sources"] == [{"source": "pasted-pets", "chunks": 1}]

    a = client.post("/api/query", json={"question": "Can I bring my dog on Friday?"}).json()
    assert a["grounded"] and a["citations"] == [1]
    assert a["sources"][0]["source"] == "pasted-pets"

    r = client.delete("/api/sources/pasted-pets")
    assert r.json() == {"deleted": "pasted-pets", "chunks_removed": 1}
    assert client.get("/api/sources").json()["total_chunks"] == 0


def test_pasting_the_same_title_replaces_it(client):
    client.post("/api/ingest/text", json=PETS)
    client.post("/api/ingest/text", json={**PETS, "text": "Cats are not allowed."})
    assert client.get("/api/sources").json()["sources"] == [{"source": "pasted-pets", "chunks": 1}]


def test_upload_a_markdown_file(client):
    files = {"file": ("refunds.md", b"# Refunds\nCard refunds take 5 to 10 working days.", "text/markdown")}
    r = client.post("/api/ingest/file", files=files)
    assert r.status_code == 200 and r.json()["chunks"] == 1


def test_not_in_the_documents_gives_cannot_answer(client):
    client.post("/api/ingest/text", json=PETS)
    a = client.post("/api/query", json={"question": "What is the capital of France?"}).json()
    assert a["answer"] == NO_ANSWER and a["grounded"] is False and a["citations"] == []


@pytest.mark.parametrize(
    "call, code",
    [
        (lambda c: c.post("/api/ingest/file", files={"file": ("photo.png", b"x")}), 415),
        (lambda c: c.post("/api/ingest/file", files={"file": ("big.txt", b"a" * (1024 * 1024 + 1))}), 413),
        (lambda c: c.post("/api/ingest/file", files={"file": ("empty.txt", b"  ")}), 400),
        (lambda c: c.post("/api/query", json={"question": ""}), 422),
        (lambda c: c.post("/api/query", json={}), 422),
        (lambda c: c.delete("/api/sources/does-not-exist.md"), 404),
    ],
    ids=["wrong-type", "too-big", "empty-file", "empty-question", "no-question", "unknown-delete"],
)
def test_errors_are_clear_status_codes(client, call, code):
    assert call(client).status_code == code


def test_rate_limit_answers_429_with_retry_after(client, monkeypatch):
    monkeypatch.setattr(main, "query_limiter", main.RateLimiter(2))
    client.post("/api/ingest/text", json=PETS)
    codes = [client.post("/api/query", json={"question": "dogs?"}).status_code for _ in range(3)]
    assert codes == [200, 200, 429]
    r = client.post("/api/query", json={"question": "dogs?"})
    assert int(r.headers["Retry-After"]) > 0


def test_password_protects_everything_but_health(client, monkeypatch):
    monkeypatch.setattr(main.settings, "app_password", "open-sesame")
    assert client.get("/api/health").json()["password_required"] is True
    assert client.get("/api/sources").status_code == 401
    assert client.get("/api/sources", headers={"X-App-Password": "wrong"}).status_code == 401
    assert client.post("/api/query", json={"question": "dogs?"}).status_code == 401
    assert client.delete("/api/sources/x").status_code == 401
    ok = client.get("/api/sources", headers={"X-App-Password": "open-sesame"})
    assert ok.status_code == 200


def test_wrong_password_does_not_use_up_the_rate_limit(client, monkeypatch):
    monkeypatch.setattr(main.settings, "app_password", "open-sesame")
    monkeypatch.setattr(main, "query_limiter", main.RateLimiter(1))
    for _ in range(3):
        client.post("/api/query", json={"question": "dogs?"})  # all 401
    good = client.post("/api/query", json={"question": "dogs?"}, headers={"X-App-Password": "open-sesame"})
    assert good.status_code == 200


def test_home_serves_the_web_page(client):
    r = client.get("/")
    assert r.status_code == 200
    if main.FRONTEND.exists():
        assert "Mini RAG" in r.text
