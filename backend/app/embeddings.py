"""Turn text into vectors (lists of numbers) with Google's gemini-embedding-001.

Two kinds of embedding, because Gemini tunes them differently:
- embed_documents(): for the text we STORE (task RETRIEVAL_DOCUMENT)
- embed_query():     for the question we SEARCH with (task RETRIEVAL_QUERY)
"""
import math

from google import genai
from google.genai import types

from .config import Settings


def normalise(v: list[float]) -> list[float]:
    """Scale a vector to length 1.

    Gemini only pre-normalises its full 3072-dim vectors. We ask for 768,
    so we do it ourselves. With length-1 vectors, cosine similarity is
    just the dot product, and scores are easy to compare.
    """
    length = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / length for x in v]


class GeminiEmbedder:
    BATCH = 100  # Gemini accepts up to 100 texts per call

    def __init__(self, s: Settings):
        if not s.gemini_api_key:
            raise RuntimeError("GEMINI_API_KEY is not set in backend/.env")
        self.client = genai.Client(api_key=s.gemini_api_key)
        self.model = s.embedding_model
        self.dim = s.embedding_dim

    def _embed(self, texts: list[str], task: str) -> list[list[float]]:
        out: list[list[float]] = []
        for i in range(0, len(texts), self.BATCH):
            res = self.client.models.embed_content(
                model=self.model,
                contents=texts[i : i + self.BATCH],
                config=types.EmbedContentConfig(task_type=task, output_dimensionality=self.dim),
            )
            out.extend(normalise(list(e.values)) for e in res.embeddings)
        return out

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embed(texts, "RETRIEVAL_DOCUMENT")

    def embed_query(self, text: str) -> list[float]:
        return self._embed([text], "RETRIEVAL_QUERY")[0]


def make_embedder(s: Settings) -> GeminiEmbedder:
    if s.embedding_provider != "gemini":
        raise ValueError(f"Only EMBEDDING_PROVIDER=gemini is supported, got {s.embedding_provider!r}")
    return GeminiEmbedder(s)