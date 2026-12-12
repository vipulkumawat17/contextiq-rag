"""Rerank: re-score the search hits with a smarter (but slower) model.

Vector search compares two vectors that were made SEPARATELY (one for the
question, one for each chunk). It is fast, but it can rank a chunk high
just because it uses similar words.

A reranker (Cohere rerank-v3.5) reads the question and each chunk TOGETHER
and gives a relevance score from 0 to 1. It is too slow to run on every
chunk in the DB, so we do it in two steps:
    vector search -> top 12 candidates (fast, rough)
    rerank        -> best 4 of those 12 (slow, precise)

RERANKER_PROVIDER=none skips Cohere and keeps the vector order (handy when
you hit the free-tier limit). The cosine score is then used as rerank_score.
"""
from .config import Settings


class Reranker:
    def __init__(self, s: Settings):
        self.provider = s.reranker_provider
        self.model = s.rerank_model
        if self.provider == "cohere":
            import cohere

            if not s.cohere_api_key:
                raise RuntimeError("COHERE_API_KEY is not set in backend/.env")
            self.client = cohere.ClientV2(api_key=s.cohere_api_key)
        elif self.provider != "none":
            raise ValueError(f"Unknown RERANKER_PROVIDER={self.provider!r}. Use cohere or none.")

    def rerank(self, query: str, candidates: list[dict], top_n: int) -> list[dict]:
        """Return the best top_n candidates, best first, each with a new "rerank_score"."""
        if not candidates:
            return []
        if self.provider == "none":
            return [{**c, "rerank_score": c["score"]} for c in candidates[:top_n]]
        res = self.client.rerank(
            model=self.model,
            query=query,
            documents=[c["text"] for c in candidates],
            top_n=min(top_n, len(candidates)),
        )
        # Cohere answers with (index into our list, relevance_score), best first.
        return [{**candidates[r.index], "rerank_score": r.relevance_score} for r in res.results]