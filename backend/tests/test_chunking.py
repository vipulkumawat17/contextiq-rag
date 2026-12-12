"""Phase 3 logic: token counting, chunk sizes, overlap, sections and ids."""
import pytest

from app.chunking import build_chunks, chunk_id, chunk_text, split_sections
from app.tokens import count_tokens

DOC = (
    "# Intro\n" + "Qdrant is a vector database written in Rust. " * 60
    + "\n\n# Pricing\n" + "The free tier includes one gigabyte of storage. " * 60
)


def test_count_tokens_basics():
    assert count_tokens("") == 0
    assert 0 < count_tokens("hello world") < 5


def test_chunks_stay_under_the_size():
    chunks = chunk_text(DOC, size=100, overlap=15)
    assert len(chunks) > 3
    assert all(count_tokens(c) <= 100 + 5 for c in chunks)  # +5: joining can add a token or two


def test_consecutive_chunks_overlap():
    text = " ".join(f"Sentence {i} is here." for i in range(200))
    chunks = chunk_text(text, size=80, overlap=20)
    # The last words of a chunk show up again at the start of the next one.
    for a, b in zip(chunks, chunks[1:]):
        assert a.split()[-1] in b


def test_overlap_must_be_smaller_than_size():
    with pytest.raises(ValueError):
        chunk_text("some text", size=50, overlap=50)


def test_split_sections_on_headings():
    assert [title for title, _ in split_sections(DOC)] == ["Intro", "Pricing"]
    assert split_sections("no headings here") == [("", "no headings here")]


def test_build_chunks_metadata():
    chunks = build_chunks(DOC, source="doc.md", title="Doc", size=100, overlap=15)
    assert [c.metadata["chunk_index"] for c in chunks] == list(range(len(chunks)))
    last = chunks[-1].metadata
    assert last["source"] == "doc.md" and last["title"] == "Doc" and last["section"] == "Pricing"
    assert last["text"] == chunks[-1].text
    # A chunk never mixes the two sections.
    assert not any("Rust" in c.text and "gigabyte" in c.text for c in chunks)


def test_ids_are_stable_and_unique():
    a = build_chunks(DOC, "doc.md", size=100, overlap=15)
    b = build_chunks(DOC, "doc.md", size=100, overlap=15)
    assert [c.id for c in a] == [c.id for c in b]  # same file again = same ids (upsert overwrites)
    assert len({c.id for c in a}) == len(a)
    assert chunk_id("a.md", 0) != chunk_id("b.md", 0)
