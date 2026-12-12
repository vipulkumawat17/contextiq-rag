"""Shared test helpers. pytest loads this file by itself before the tests.

The tests never call Gemini, Cohere or Qdrant Cloud, so they need no keys,
no internet and cost nothing. Instead they use:
- Qdrant ":memory:"   a real Qdrant, but inside Python and thrown away after
- FakeEmbedder        turns words into a vector with a hash (similar words = similar vectors)
- RERANKER=none       keeps the vector order, no Cohere call
- FakeGenerator       a pretend LLM that cites passage [1]
"""
import hashlib
import math
import re

import pytest

from app.config import Settings
from app.llm import NO_ANSWER

DIM = 64


def make_settings(**overrides) -> Settings:
    """Settings that ignore your real backend/.env, so tests run the same everywhere."""
    base = dict(
        qdrant_url=":memory:",
        qdrant_collection="test",
        embedding_dim=DIM,
        reranker_provider="none",
        rerank_min_score=0.0,
        chunk_size_tokens=120,
        chunk_overlap_tokens=20,
        app_password=None,
        queries_per_minute=0,
    )
    return Settings(_env_file=None, **{**base, **overrides})


class FakeEmbedder:
    """Bag of words: each word adds 1 to one of 64 slots (picked by its hash)."""

    def _vec(self, text: str) -> list[float]:
        v = [0.0] * DIM
        for word in re.findall(r"[a-z0-9]+", text.lower()):
            v[int(hashlib.md5(word.encode()).hexdigest(), 16) % DIM] += 1.0
        length = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / length for x in v]

    def embed_documents(self, texts):
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        return self._vec(text)


class FakeGenerator:
    """Pretend LLM. Says "cannot answer" for France, otherwise cites [1] and a made-up [9]."""

    def __init__(self):
        self.calls = 0

    def generate(self, question, passages):
        self.calls += 1
        if "france" in question.lower():
            answer = NO_ANSWER
        else:
            answer = f"From the context: {passages[0]['text'][:40]} [1]. Also something [9]."
        return {"answer": answer, "prompt_tokens": 500, "completion_tokens": 30}


@pytest.fixture
def settings():
    return make_settings()
