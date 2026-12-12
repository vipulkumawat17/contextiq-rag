"""Everything that talks to Qdrant: create a collection, store points, search.

Words you'll see:
- collection: like a table. Every vector in it has the same size (768 here).
- point:      one row = an id + a vector + a payload.
- payload:    plain JSON stored next to the vector (the text, its source, ...).
- cosine:     how we measure "closeness" of two vectors. 1.0 = same direction.
"""
from qdrant_client import QdrantClient, models

from .config import Settings


def _source_filter(source: str | None) -> models.Filter | None:
    """A filter that keeps only one document's points (None = no filter)."""
    if not source:
        return None
    return models.Filter(must=[models.FieldCondition(key="source", match=models.MatchValue(value=source))])


class VectorStore:
    def __init__(self, s: Settings, collection: str | None = None):
        if s.qdrant_url == ":memory:":
            self.client = QdrantClient(":memory:")
        else:
            self.client = QdrantClient(
                url=s.qdrant_url, api_key=s.qdrant_api_key, timeout=30, check_compatibility=False
            )
        self.collection = collection or s.qdrant_collection
        self.dim = s.embedding_dim

    def ensure_collection(self) -> bool:
        """Create the collection if it is missing. Returns True if it was created now.

        Safe to call every time. If the collection already exists with a
        different vector size, stop with a clear error instead of failing later.
        """
        if self.client.collection_exists(self.collection):
            size = self.client.get_collection(self.collection).config.params.vectors.size
            if size != self.dim:
                raise RuntimeError(
                    f"Collection '{self.collection}' stores {size}-dim vectors but "
                    f"EMBEDDING_DIM={self.dim}. Delete it or use another QDRANT_COLLECTION."
                )
            return False
        self.client.create_collection(
            self.collection,
            vectors_config=models.VectorParams(size=self.dim, distance=models.Distance.COSINE),
        )
        # Qdrant Cloud only lets you filter on payload fields that have an index.
        # "source" = which file a chunk came from; "chunk_index" = its position (Phase 3).
        self.client.create_payload_index(self.collection, "source", models.PayloadSchemaType.KEYWORD)
        self.client.create_payload_index(self.collection, "chunk_index", models.PayloadSchemaType.INTEGER)
        return True

    def upsert(self, ids: list[str], vectors: list[list[float]], payloads: list[dict]) -> None:
        """Insert or update points. Same id again = overwrite, never a duplicate.

        Sent in batches of 64, so a big PDF doesn't become one huge request.
        """
        points = [
            models.PointStruct(id=i, vector=v, payload=p) for i, v, p in zip(ids, vectors, payloads)
        ]
        for start in range(0, len(points), 64):
            self.client.upsert(self.collection, points=points[start : start + 64], wait=True)

    def search(self, vector: list[float], top_k: int = 5, source: str | None = None) -> list[dict]:
        """Return the top_k closest points, best first. Optionally only from one source."""
        res = self.client.query_points(
            self.collection, query=vector, limit=top_k, query_filter=_source_filter(source), with_payload=True
        )
        return [{"id": str(p.id), "score": p.score, **(p.payload or {})} for p in res.points]

    def count(self, source: str | None = None) -> int:
        """How many points are stored. With source, only that document's chunks."""
        return self.client.count(self.collection, count_filter=_source_filter(source), exact=True).count

    def delete_from(self, source: str, first_index: int = 0) -> int:
        """Delete this source's chunks with chunk_index >= first_index. Returns how many.

        first_index=0 deletes the whole document.
        """
        flt = models.Filter(
            must=[
                models.FieldCondition(key="source", match=models.MatchValue(value=source)),
                models.FieldCondition(key="chunk_index", range=models.Range(gte=first_index)),
            ]
        )
        n = self.client.count(self.collection, count_filter=flt, exact=True).count
        if n:
            self.client.delete(self.collection, points_selector=models.FilterSelector(filter=flt), wait=True)
        return n

    def list_sources(self) -> dict[str, int]:
        """{source: number of chunks} for every document in the collection."""
        counts: dict[str, int] = {}
        offset = None
        while True:
            points, offset = self.client.scroll(
                self.collection, limit=256, offset=offset, with_payload=["source"], with_vectors=False
            )
            for p in points:
                src = (p.payload or {}).get("source", "?")
                counts[src] = counts.get(src, 0) + 1
            if offset is None:
                return counts

    def drop(self) -> None:
        """Delete the whole collection (used by the demo's --cleanup)."""
        self.client.delete_collection(self.collection)