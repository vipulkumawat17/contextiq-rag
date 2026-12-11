"""Phase 2: vector DB basics, step by step.

Run it from the backend folder, with the virtual env active:
    python scripts/phase2_demo.py             # run the demo
    python scripts/phase2_demo.py --cleanup   # delete the playground collection

What it does:
  1. Creates the real collection (QDRANT_COLLECTION, 768 dims, cosine), left empty for Phase 3
  2. Creates a separate playground collection for this demo
  3. Embeds 8 short sentences and shows what a vector looks like
  4. Upserts them (twice, to show that the same id overwrites instead of duplicating)
  5. Searches with questions that share almost no words with the answers
  6. Searches again, filtered to one source
  7. Checks by hand that Qdrant's score really is the cosine similarity
"""
import sys
import uuid
from pathlib import Path

# Let this script import the "app" package from the backend folder.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import get_settings  # noqa: E402
from app.embeddings import make_embedder  # noqa: E402
from app.vectorstore import VectorStore  # noqa: E402

# Each sentence pretends to come from a small file ("source").
SENTENCES = [
    ("pets.txt", "Dogs are loyal animals that love to play fetch in the park."),
    ("pets.txt", "Cats sleep for up to sixteen hours a day."),
    ("pets.txt", "A goldfish needs clean water and a filter in its tank."),
    ("space.txt", "The Moon orbits the Earth roughly once every 27 days."),
    ("space.txt", "Mars is called the Red Planet because of iron oxide dust."),
    ("space.txt", "Astronauts on the International Space Station see 16 sunrises a day."),
    ("cooking.txt", "Boil pasta in salted water until it is al dente."),
    ("cooking.txt", "Bread dough rises because yeast produces carbon dioxide."),
]

# Notice: almost no word overlap with the sentences. Meaning, not keywords.
QUESTIONS = [
    "Which pet naps the most?",
    "Why does the fourth planet look rusty?",
    "How do I make spaghetti?",
]

# A fixed "namespace" so the same text always gets the same id.
ID_NAMESPACE = uuid.UUID("6f1c5b3e-0d5a-4a57-9a43-3c2b8f0e9d11")


def point_id(source: str, text: str) -> str:
    """Same source + text -> same UUID every run. That's what makes upsert overwrite."""
    return str(uuid.uuid5(ID_NAMESPACE, f"{source}|{text}"))


def line(title: str) -> None:
    print(f"\n=== {title} " + "=" * max(0, 60 - len(title)))


def main() -> int:
    s = get_settings()
    playground = f"{s.qdrant_collection}_playground"
    demo = VectorStore(s, collection=playground)

    if "--cleanup" in sys.argv:
        if demo.client.collection_exists(playground):
            demo.drop()
            print(f"Deleted collection '{playground}'. Your real collection '{s.qdrant_collection}' is untouched.")
        else:
            print(f"Nothing to delete: '{playground}' does not exist.")
        return 0

    # ---- 1. the real collection, used from Phase 3 on
    line("1. Real collection")
    real = VectorStore(s)
    created = real.ensure_collection()
    print(f"'{real.collection}': {'created now' if created else 'already existed'}, "
          f"{s.embedding_dim} dims, cosine, {real.count()} points")

    # ---- 2. the playground collection for this demo
    line("2. Playground collection")
    created = demo.ensure_collection()
    print(f"'{playground}': {'created now' if created else 'already existed'}")

    # ---- 3. embed
    line("3. Embed 8 sentences")
    embedder = make_embedder(s)
    texts = [t for _, t in SENTENCES]
    vectors = embedder.embed_documents(texts)
    v0 = vectors[0]
    length = sum(x * x for x in v0) ** 0.5
    print(f"Model: {s.embedding_model}")
    print(f"Got {len(vectors)} vectors, each with {len(v0)} numbers")
    print(f"First 5 numbers of sentence 1: {[round(x, 4) for x in v0[:5]]}")
    print(f"Length of the vector: {length:.4f}  (1.0 because we normalised it)")

    # ---- 4. upsert, twice
    line("4. Upsert")
    ids = [point_id(src, t) for src, t in SENTENCES]
    payloads = [{"source": src, "text": t, "chunk_index": i} for i, (src, t) in enumerate(SENTENCES)]
    demo.upsert(ids, vectors, payloads)
    print(f"After 1st upsert: {demo.count()} points")
    demo.upsert(ids, vectors, payloads)
    print(f"After 2nd upsert: {demo.count()} points  (same ids -> overwritten, no duplicates)")
    print(f"Example point id: {ids[0]}")

    # ---- 5. search
    line("5. Search (top 3)")
    query_vectors = {}
    for q in QUESTIONS:
        qv = embedder.embed_query(q)
        query_vectors[q] = qv
        print(f'\nQ: "{q}"')
        for rank, hit in enumerate(demo.search(qv, top_k=3), start=1):
            print(f"  {rank}. {hit['score']:.3f}  [{hit['source']}] {hit['text']}")

    # ---- 6. filtered search
    line("6. Same question, only from space.txt")
    q = QUESTIONS[0]
    print(f'Q: "{q}"  (the answer is in pets.txt, so these are just the least-bad space matches)')
    for rank, hit in enumerate(demo.search(query_vectors[q], top_k=3, source="space.txt"), start=1):
        print(f"  {rank}. {hit['score']:.3f}  [{hit['source']}] {hit['text']}")

    # ---- 7. check the score by hand
    line("7. Is the score really cosine similarity?")
    q = QUESTIONS[0]
    top = demo.search(query_vectors[q], top_k=1)[0]
    top_vec = vectors[ids.index(top["id"])]
    by_hand = sum(a * b for a, b in zip(query_vectors[q], top_vec))  # dot product of length-1 vectors
    print(f"Qdrant score:          {top['score']:.4f}")
    print(f"Dot product by hand:   {by_hand:.4f}")
    print("Match!" if abs(by_hand - top["score"]) < 1e-3 else "Different (unexpected)")

    print("\nPhase 2 demo done. Open the Qdrant Cloud dashboard to see the points.")
    print("Run with --cleanup to delete the playground collection when you're finished.")
    return 0


if __name__ == "__main__":
    sys.exit(main())