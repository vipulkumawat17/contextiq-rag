"""Ingestion = load -> chunk -> embed -> store. One function per step, glued together here.

Re-uploading the same file is clean because of two things:
1. Chunk ids come from (source, chunk_index), so the new chunk 0 overwrites
   the old chunk 0, and so on (upsert).
2. If the new version has FEWER chunks, the leftover old ones (say 5, 6, 7
   when there are now only 5) would still be in Qdrant. delete_from() removes
   every chunk of this source whose chunk_index is >= the new count.
"""
import time

from .chunking import build_chunks
from .config import Settings
from .loaders import Document
from .vectorstore import VectorStore


def ingest_document(
    doc: Document,
    store: VectorStore,
    embedder,
    s: Settings,
    size: int | None = None,
    overlap: int | None = None,
) -> dict:
    """Chunk, embed and store one document. Returns a small report."""
    t0 = time.perf_counter()
    chunks = build_chunks(
        doc.text,
        source=doc.source,
        title=doc.title,
        sections=doc.sections,
        size=size or s.chunk_size_tokens,
        overlap=overlap if overlap is not None else s.chunk_overlap_tokens,
    )
    if not chunks:
        raise ValueError(f"{doc.source}: nothing to ingest")

    vectors = embedder.embed_documents([c.text for c in chunks])
    store.upsert([c.id for c in chunks], vectors, [c.metadata for c in chunks])
    removed = store.delete_from(doc.source, first_index=len(chunks))

    return {
        "source": doc.source,
        "title": doc.title,
        "chunks": len(chunks),
        "tokens": sum(c.metadata["token_count"] for c in chunks),
        "stale_removed": removed,
        "seconds": round(time.perf_counter() - t0, 2),
    }