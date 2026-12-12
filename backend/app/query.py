"""Answer a question: embed -> search top 12 -> rerank to 4 -> LLM -> cited answer.

The "cannot answer" fallback happens in two places:
1. Before the LLM: if no reranked chunk scores at least RERANK_MIN_SCORE,
   nothing is relevant enough. We return NO_ANSWER and skip the LLM call
   (faster, and free).
2. In the LLM: the prompt tells it to reply NO_ANSWER when the passages
   don't contain the answer.

Every answer also reports timings (ms per step), tokens and an estimated cost.
"""
from .config import Settings
from .llm import NO_ANSWER, extract_citations, is_no_answer, strip_invalid_citations
from .telemetry import Timer
from .tokens import count_tokens
from .vectorstore import VectorStore


def answer_question(
    question: str,
    store: VectorStore,
    embedder,
    reranker,
    generator,
    s: Settings,
    source: str | None = None,
    top_k: int | None = None,
    top_n: int | None = None,
) -> dict:
    """Run the whole query pipeline and return the answer with everything around it."""
    question = question.strip()
    if not question:
        raise ValueError("The question is empty")
    top_k = top_k or s.retrieve_top_k
    top_n = top_n or s.rerank_top_n
    t = Timer()

    # 1. Retrieve: the top_k closest chunks by vector similarity (fast, rough).
    with t.stage("embed_ms"):
        qvec = embedder.embed_query(question)
    with t.stage("retrieve_ms"):
        candidates = store.search(qvec, top_k=top_k, source=source)

    # 2. Rerank: keep the best top_n (slow, precise).
    with t.stage("rerank_ms"):
        reranked = reranker.rerank(question, candidates, top_n)

    # 3. Drop chunks the reranker thinks are off-topic.
    passages = [r for r in reranked if r["rerank_score"] >= s.rerank_min_score]

    # 4. Answer, or fall back without calling the LLM.
    prompt_tokens = completion_tokens = 0
    if not passages:
        answer, grounded = NO_ANSWER, False
    else:
        with t.stage("generate_ms"):
            g = generator.generate(question, passages)
        prompt_tokens, completion_tokens = g["prompt_tokens"], g["completion_tokens"]
        answer = strip_invalid_citations(g["answer"], len(passages)) or NO_ANSWER
        grounded = not is_no_answer(answer)
    cited = extract_citations(answer, len(passages)) if grounded else []

    # 5. Cost estimate in USD. Prices come from .env (0 = free tier).
    embed_tokens = count_tokens(question)
    used_rerank = bool(candidates) and reranker.provider != "none"
    cost = {
        "embedding": embed_tokens * s.embed_price_per_m / 1e6,
        "rerank": s.rerank_price_per_1k_searches / 1000 if used_rerank else 0.0,
        "llm": (prompt_tokens * s.llm_price_in_per_m + completion_tokens * s.llm_price_out_per_m) / 1e6,
    }
    cost["total"] = sum(cost.values())

    return {
        "question": question,
        "answer": answer,
        "grounded": grounded,
        "citations": cited,
        "sources": [
            {
                "n": i,
                "source": p.get("source"),
                "title": p.get("title"),
                "section": p.get("section"),
                "chunk_index": p.get("chunk_index"),
                "text": p.get("text"),
                "vector_score": round(p["score"], 4),
                "rerank_score": round(p["rerank_score"], 4),
                "cited": i in cited,
            }
            for i, p in enumerate(passages, 1)
        ],
        "debug": {
            "retrieved": len(candidates),
            "reranked_scores": [round(r["rerank_score"], 4) for r in reranked],
            "min_score": s.rerank_min_score,
        },
        "timings": {**t.stages, "total_ms": t.total_ms()},
        "tokens": {
            "query_embedding_est": embed_tokens,
            "prompt": prompt_tokens,
            "completion": completion_tokens,
        },
        "cost_usd": {k: round(v, 6) for k, v in cost.items()},
        "models": {"embedding": s.embedding_model, "reranker": s.rerank_model, "llm": s.llm_model},
    }