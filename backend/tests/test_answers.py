"""Phase 4 logic: citations, the "cannot answer" fallback, loaders, the query pipeline."""
import io

import pytest

from app.ingest import ingest_document
from app.llm import NO_ANSWER, build_context, extract_citations, is_no_answer, strip_invalid_citations
from app.loaders import load_bytes
from app.query import answer_question
from app.rerank import Reranker
from app.vectorstore import VectorStore

from .conftest import FakeEmbedder, FakeGenerator


# ---------------------------------------------------------------- citations
def test_extract_citations_keeps_only_real_passages():
    assert extract_citations("A [1]. B [3][1]. C [7].", n_passages=4) == [1, 3]


def test_strip_invalid_citations():
    assert strip_invalid_citations("Five days [1]. Ten days [9].", 4) == "Five days [1]. Ten days."


def test_is_no_answer_with_or_without_dot():
    assert is_no_answer(NO_ANSWER)
    assert is_no_answer("i cannot answer this based on the provided text")
    assert not is_no_answer("Refunds take 5 days [1].")


def test_build_context_numbers_passages():
    ctx = build_context([
        {"title": "Policy", "section": "Refunds", "text": "Five days."},
        {"source": "notes.txt", "text": "Ten days."},
    ])
    assert ctx.startswith("[1] (source: Policy > Refunds)\nFive days.")
    assert "[2] (source: notes.txt)\nTen days." in ctx


# ---------------------------------------------------------------- loaders
def test_markdown_title_and_bom():
    doc = load_bytes("policy.md", "﻿# Refund Policy\n\nText.\r\n".encode("utf-8"))
    assert doc.title == "Refund Policy" and doc.source == "policy.md"
    assert "\r" not in doc.text and not doc.text.startswith("﻿")


def test_unsupported_and_empty_files():
    with pytest.raises(ValueError, match="unsupported"):
        load_bytes("photo.png", b"x")
    with pytest.raises(ValueError, match="empty"):
        load_bytes("blank.txt", b"   \n")


def test_scanned_pdf_gives_a_clear_error():
    from pypdf import PdfWriter

    buf = io.BytesIO()
    w = PdfWriter()
    w.add_blank_page(width=200, height=200)  # a page with no text, like a scan
    w.write(buf)
    with pytest.raises(ValueError, match="no text found"):
        load_bytes("scan.pdf", buf.getvalue())


# ---------------------------------------------------------------- pipeline
@pytest.fixture
def stack(settings):
    store = VectorStore(settings)
    store.ensure_collection()
    return store, FakeEmbedder(), Reranker(settings), FakeGenerator(), settings


def test_reingest_replaces_instead_of_duplicating(stack):
    store, emb, _, _, s = stack
    long_doc = load_bytes("a.md", ("# A\n" + "Dogs are welcome on Fridays. " * 80).encode())
    n = ingest_document(long_doc, store, emb, s)["chunks"]
    assert n > 1
    ingest_document(long_doc, store, emb, s)
    assert store.count() == n  # same file twice = same chunks, no copies
    report = ingest_document(load_bytes("a.md", b"# A\nShort now."), store, emb, s)
    assert store.count() == 1 and report["stale_removed"] == n - 1


def test_answer_has_valid_citations_and_metrics(stack):
    store, emb, rr, gen, s = stack
    ingest_document(load_bytes("pets.md", b"# Pets\nDogs are welcome on Fridays."), store, emb, s)
    r = answer_question("Are dogs welcome?", store, emb, rr, gen, s)
    assert r["grounded"] is True
    assert r["citations"] == [1]
    assert "[9]" not in r["answer"]  # the made-up citation was removed
    assert r["sources"][0]["source"] == "pets.md" and r["sources"][0]["cited"] is True
    assert {"embed_ms", "retrieve_ms", "rerank_ms", "generate_ms", "total_ms"} <= set(r["timings"])
    assert r["tokens"]["prompt"] == 500


def test_no_relevant_chunk_skips_the_llm(settings):
    s = settings.model_copy(update={"rerank_min_score": 0.99})
    store = VectorStore(s)
    store.ensure_collection()
    emb, gen = FakeEmbedder(), FakeGenerator()
    ingest_document(load_bytes("pets.md", b"Dogs are welcome on Fridays."), store, emb, s)
    r = answer_question("What is the price of gold?", store, emb, Reranker(s), gen, s)
    assert r["answer"] == NO_ANSWER and r["grounded"] is False and r["citations"] == []
    assert gen.calls == 0  # filtered out before the LLM: faster and free


def test_empty_question_is_refused(stack):
    store, emb, rr, gen, s = stack
    with pytest.raises(ValueError):
        answer_question("   ", store, emb, rr, gen, s)
