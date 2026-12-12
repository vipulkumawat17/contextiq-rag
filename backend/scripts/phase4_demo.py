"""Phase 4: retrieval, rerank and answers with citations, step by step.

Run it from the backend folder, with the virtual env active:
    python scripts/phase4_demo.py                          # the demo questions
    python scripts/phase4_demo.py "Can I work from home?"  # your own question(s)

It uses the sample files from Phase 3 (backend/sample_docs). If they are not
in Qdrant yet, it ingests them first.

What it does:
  1. Makes sure the sample documents are in the collection
  2. Shows vector search (top 12) next to rerank (top 4) for one question
  3. Answers questions with [n] citations, plus timings, tokens and cost
  4. Asks questions the documents can't answer, to show the fallback
"""
import sys
import textwrap
from pathlib import Path

# Let this script import the "app" package from the backend folder.
BACKEND = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND))

from app.config import get_settings  # noqa: E402
from app.embeddings import make_embedder  # noqa: E402
from app.ingest import ingest_document  # noqa: E402
from app.llm import Generator  # noqa: E402
from app.loaders import load_file  # noqa: E402
from app.query import answer_question  # noqa: E402
from app.rerank import Reranker  # noqa: E402
from app.vectorstore import VectorStore  # noqa: E402

SAMPLE_DIR = BACKEND / "sample_docs"
SAMPLE_FILES = ["refund-policy.md", "office-handbook.txt"]

COMPARE_QUESTION = "How long until I see my money back on my card?"
QUESTIONS = [
    "How long do card refunds take, and how do I ask for one?",
    "Can I bring my dog to the office, and on which days?",
    "How many days a week can I work from home?",
]
UNANSWERABLE = [
    "What is the capital of France?",       # off-topic: the reranker should stop it
    "Who is the CEO of Northwind?",         # on-topic but not in the files
]


def line(title: str) -> None:
    print(f"\n=== {title} " + "=" * max(0, 60 - len(title)))


def short(text: str, n: int = 70) -> str:
    text = " ".join(text.split())
    return text if len(text) <= n else text[: n - 3] + "..."


def where(hit: dict) -> str:
    return hit["source"] + (f" > {hit['section']}" if hit.get("section") else "")


def ensure_samples(store: VectorStore, embedder, s) -> None:
    sources = store.list_sources()
    for name in SAMPLE_FILES:
        path = SAMPLE_DIR / name
        if name in sources:
            print(f"  {name}: already in Qdrant ({sources[name]} chunks)")
        elif path.exists():
            r = ingest_document(load_file(path), store, embedder, s)
            print(f"  {name}: ingested now ({r['chunks']} chunks)")
        else:
            print(f"  {name}: missing. Run  python scripts\\phase3_demo.py  first.")
            sys.exit(1)


def show_answer(r: dict) -> None:
    print(f'\nQ: "{r["question"]}"')
    print("A: " + textwrap.fill(r["answer"], width=88, subsequent_indent="   "))
    if r["sources"]:
        print("   Sources:")
        for src in r["sources"]:
            mark = "*" if src["cited"] else " "
            print(f"   {mark}[{src['n']}] {where(src)}  (rerank {src['rerank_score']:.3f}, "
                  f"vector {src['vector_score']:.3f})")
        if r["citations"]:
            print("   (* = cited in the answer)")
    else:
        d = r["debug"]
        print(f"   Retrieved {d['retrieved']} chunks, none passed RERANK_MIN_SCORE={d['min_score']} "
              f"(best rerank scores: {d['reranked_scores']}). The LLM was not called.")
    tm, tk, c = r["timings"], r["tokens"], r["cost_usd"]
    steps = ", ".join(f"{k[:-3]} {v:.0f}" for k, v in tm.items() if k != "total_ms")
    print(f"   Time:   {tm['total_ms']:.0f} ms  ({steps})")
    print(f"   Tokens: prompt {tk['prompt']}, completion {tk['completion']}, question ~{tk['query_embedding_est']}")
    print(f"   Cost:   ${c['total']:.6f}  (llm {c['llm']:.6f}, rerank {c['rerank']:.6f}, embed {c['embedding']:.6f})")


def main() -> int:
    s = get_settings()
    store = VectorStore(s)
    store.ensure_collection()
    embedder = make_embedder(s)
    reranker = Reranker(s)
    generator = Generator(s)

    def ask(q: str) -> dict:
        return answer_question(q, store, embedder, reranker, generator, s)

    # Your own questions: answer them and stop.
    if len(sys.argv) > 1:
        for q in sys.argv[1:]:
            show_answer(ask(q))
        return 0

    print(f"Collection: {store.collection}")
    print(f"Reranker: {s.reranker_provider} ({s.rerank_model}), LLM: {s.llm_provider} ({s.llm_model})")

    # ---- 1
    line("1. Sample documents")
    ensure_samples(store, embedder, s)

    # ---- 2
    line(f"2. Vector search (top {s.retrieve_top_k}) vs rerank (top {s.rerank_top_n})")
    print(f'Q: "{COMPARE_QUESTION}"\n')
    candidates = store.search(embedder.embed_query(COMPARE_QUESTION), top_k=s.retrieve_top_k)
    print("  Vector search order (cosine score):")
    for rank, h in enumerate(candidates, 1):
        print(f"   {rank:>2}. {h['score']:.3f}  [{where(h)}]  {short(h['text'], 40)}")
    reranked = reranker.rerank(COMPARE_QUESTION, candidates, s.rerank_top_n)
    print(f"\n  After rerank (relevance 0 to 1), only the best {s.rerank_top_n}:")
    for rank, h in enumerate(reranked, 1):
        was = next(i for i, c in enumerate(candidates, 1) if c["id"] == h["id"])
        print(f"   {rank:>2}. {h['rerank_score']:.3f}  [{where(h)}]  (was #{was})")
    print(f"\n  Chunks scoring under RERANK_MIN_SCORE={s.rerank_min_score} are dropped before the LLM.")

    # ---- 3
    line("3. Answers with citations")
    for q in QUESTIONS:
        show_answer(ask(q))

    # ---- 4
    line("4. Questions the documents can't answer")
    for q in UNANSWERABLE:
        show_answer(ask(q))

    print("\nPhase 4 demo done. Phase 5 puts answer_question() behind a FastAPI endpoint.")
    return 0


if __name__ == "__main__":
    sys.exit(main())