"""Phase 3: ingestion and chunking, step by step.

Run it from the backend folder, with the virtual env active:
    python scripts/phase3_demo.py                      # use the 2 sample files
    python scripts/phase3_demo.py "C:/path/to/my.pdf"  # also ingest your own files
    python scripts/phase3_demo.py --cleanup            # remove the sample files' chunks

What it does:
  1. Writes 2 sample files into backend/sample_docs (only if they are missing)
  2. Counts tokens, so you see what "1000 tokens" means
  3. Chunks one file with a tiny size (100 tokens) so you can SEE the overlap
  4. Loads and chunks every file for real (1000 tokens, 150 overlap)
  5. Ingests them into your real collection (embed + upsert)
  6. Ingests them again: the point count does not change (no duplicates)
  7. Re-uploads a file that got shorter: its leftover old chunks are deleted
  8. Searches the ingested chunks and shows where each hit came from
"""
import sys
from pathlib import Path

# Let this script import the "app" package from the backend folder.
BACKEND = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND))

from app.chunking import build_chunks  # noqa: E402
from app.config import get_settings  # noqa: E402
from app.embeddings import make_embedder  # noqa: E402
from app.ingest import ingest_document  # noqa: E402
from app.loaders import Document, load_file  # noqa: E402
from app.tokens import count_tokens, tokenizer_name  # noqa: E402
from app.vectorstore import VectorStore  # noqa: E402

SAMPLE_DIR = BACKEND / "sample_docs"

SAMPLES = {
    "refund-policy.md": """# Northwind Software Refund Policy

This policy explains when and how customers of Northwind Software can get
their money back. It applies to all plans bought on our website.

## Eligibility

You can ask for a full refund within 30 days of your first payment on any
plan. After 30 days, monthly plans are not refunded, but you can cancel at
any time and you will not be charged again. Annual plans bought more than
30 days ago can get a partial refund for the full months that are left.

Refunds are not available for accounts closed for breaking our terms of
service, or for add-ons such as extra storage that were already used.

## How to request a refund

Email billing@northwind.example with your account email and the reason for
the refund. You can also open a ticket from Settings, then Billing, then
Request refund. Our billing team answers within 2 working days.

## Processing time

Once a refund is approved, the money goes back to the original payment
method. Card refunds take 5 to 10 working days to appear on your statement.
Bank transfers can take up to 14 working days. We cannot refund to a
different card or account.

## Currency and fees

Refunds are paid in the currency you were charged in. Northwind does not
charge a fee for refunds, but your bank may charge a currency conversion
fee, which we cannot cover.
""",
    "office-handbook.txt": """Northwind Office Handbook

Opening hours. The office is open from 8 am to 8 pm, Monday to Friday.
Staff badges work at any time, including weekends. Visitors must sign in at
reception and wear a visitor badge.

Pets. Well-behaved dogs are welcome on Fridays. Keep them on a lead in shared
areas and out of the kitchen. Other pets are not allowed.

Remote work. Everyone can work from home up to three days a week. Tell your
team lead which days by Monday morning. Core hours, when everyone must be
reachable online, are 10 am to 4 pm.

Equipment. New staff get a laptop, a monitor and a headset. For a second
monitor or a standing desk, ask the IT desk on the second floor. Lost or
broken equipment must be reported within 24 hours.

Expenses. Travel and meals on business trips are paid back through the
expenses app. Submit receipts within 30 days. Meals are covered up to 40
dollars a day.
""",
}

QUESTIONS = [
    "How long until I see my money back on my card?",
    "Can I bring my dog to work?",
]


def line(title: str) -> None:
    print(f"\n=== {title} " + "=" * max(0, 60 - len(title)))


def short(text: str, n: int = 70) -> str:
    text = " ".join(text.split())
    return text if len(text) <= n else text[: n - 3] + "..."


def write_samples() -> list[Path]:
    SAMPLE_DIR.mkdir(exist_ok=True)
    paths = []
    for name, content in SAMPLES.items():
        path = SAMPLE_DIR / name
        if not path.exists():
            path.write_text(content, encoding="utf-8")
            print(f"Wrote {path}")
        else:
            print(f"Found {path}")
        paths.append(path)
    return paths


def main() -> int:
    s = get_settings()
    store = VectorStore(s)
    store.ensure_collection()

    if "--cleanup" in sys.argv:
        for name in [*SAMPLES, "shrink-test.txt"]:
            print(f"{name}: deleted {store.delete_from(name)} chunks")
        print(f"'{store.collection}' now has {store.count()} points.")
        return 0

    # ---- 1. sample files
    line("1. Sample files")
    paths = write_samples()
    for arg in sys.argv[1:]:
        p = Path(arg)
        if not p.is_file():
            print(f"Skipping {arg}: file not found")
            continue
        paths.append(p)
        print(f"Added your file {p}")

    # ---- 2. tokens
    line("2. What is a token?")
    sentence = "Chunking splits long documents into smaller pieces."
    print(f"Tokenizer: {tokenizer_name()}")
    print(f'"{sentence}"')
    print(f"-> {len(sentence.split())} words, {count_tokens(sentence)} tokens")
    print("1000 tokens is roughly 750 English words, about 1.5 pages.")

    # ---- 3. see the overlap with tiny chunks
    line("3. Tiny chunks (100 tokens, 30 overlap) to SEE the overlap")
    demo_doc = load_file(SAMPLE_DIR / "office-handbook.txt")
    tiny = build_chunks(demo_doc.text, source=demo_doc.source, title=demo_doc.title, size=100, overlap=30)
    for c in tiny:
        print(f"  #{c.metadata['chunk_index']}  {c.metadata['token_count']:>3} tokens  {short(c.text, 55)}")
    if len(tiny) > 1:
        a, b = tiny[0].text, tiny[1].text
        k = len(b)
        while k and b[:k] not in a:  # longest start of chunk #1 that also sits in chunk #0
            k -= 1
        print("\n  Chunk #1 starts with text that is also the end of chunk #0:")
        print(f"  \"{short(b[:k], 100)}\"  ({count_tokens(b[:k])} tokens shared)")

    # ---- 4. real chunking
    line(f"4. Real chunking ({s.chunk_size_tokens} tokens, {s.chunk_overlap_tokens} overlap)")
    docs = []
    for p in paths:
        try:
            doc = load_file(p)
        except ValueError as e:
            print(f"  Skipping: {e}")
            continue
        docs.append(doc)
        chunks = build_chunks(doc.text, doc.source, doc.title, doc.sections,
                              s.chunk_size_tokens, s.chunk_overlap_tokens)
        print(f"  {doc.source}: title={doc.title!r}, {count_tokens(doc.text)} tokens -> {len(chunks)} chunk(s)")
    first = build_chunks(docs[0].text, docs[0].source, docs[0].title, docs[0].sections,
                         s.chunk_size_tokens, s.chunk_overlap_tokens)[0]
    print("\n  Metadata stored with each chunk (payload), for example:")
    for key, value in first.metadata.items():
        print(f"    {key:<12} {short(str(value), 60)!r}" if key == "text" else f"    {key:<12} {value!r}")
    print(f"    id           {first.id!r}  (from source + chunk_index)")

    # ---- 5. ingest
    embedder = make_embedder(s)
    line(f"5. Ingest into '{store.collection}'")
    for doc in docs:
        r = ingest_document(doc, store, embedder, s)
        print(f"  {r['source']}: {r['chunks']} chunk(s), {r['tokens']} tokens, "
              f"{r['stale_removed']} stale removed, {r['seconds']}s")
    before = store.count()
    print(f"  Points in collection: {before}")

    # ---- 6. ingest again
    line("6. Ingest the same files again")
    for doc in docs:
        ingest_document(doc, store, embedder, s)
    print(f"  Points in collection: {store.count()}  (was {before}: same ids -> overwritten)")

    # ---- 7. a file that gets shorter
    line("7. Re-upload a file that got shorter")
    long_text = SAMPLES["office-handbook.txt"]
    short_text = long_text.split("\n\n")[0] + "\n\n" + long_text.split("\n\n")[1]
    # Tiny chunks here, so the shorter version clearly has fewer chunks.
    v1 = ingest_document(Document("shrink-test.txt", "Shrink test", long_text), store, embedder, s, 100, 30)
    print(f"  Version 1: {v1['chunks']} chunks stored")
    v2 = ingest_document(Document("shrink-test.txt", "Shrink test", short_text), store, embedder, s, 100, 30)
    print(f"  Version 2: {v2['chunks']} chunks stored, {v2['stale_removed']} old chunks deleted")
    print(f"  Chunks for shrink-test.txt in Qdrant now: {store.count(source='shrink-test.txt')}")
    store.delete_from("shrink-test.txt")
    print("  (deleted shrink-test.txt again, it was only for this test)")

    # ---- 8. search
    line("8. Search the ingested chunks (top 3)")
    for q in QUESTIONS:
        print(f'\nQ: "{q}"')
        for rank, hit in enumerate(store.search(embedder.embed_query(q), top_k=3), start=1):
            where = hit["source"] + (f" > {hit['section']}" if hit.get("section") else "")
            print(f"  {rank}. {hit['score']:.3f}  [{where}] #{hit['chunk_index']}  {short(hit['text'], 50)}")

    line("Documents in the collection")
    for src, n in sorted(store.list_sources().items()):
        print(f"  {src}: {n} chunk(s)")

    print("\nPhase 3 demo done. Phase 4 will rerank these hits and write an answer with citations.")
    return 0


if __name__ == "__main__":
    sys.exit(main())