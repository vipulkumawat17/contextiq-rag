"""Everything that talks to Qdrant: create a collection, store points, search.

Words you'll see:
- collection: like a table. Every vector in it has the same size (768 here).
- point:      one row = an id + a vector + a payload.
- payload:    plain JSON stored next to the vector (the text, its source, ...).
- cosine:     how we measure "closeness" of two vectors. 1.0 = same direction.
"""
from qdrant_client import QdrantClient, models

from .config import Settings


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
        """Insert or update points. Same id again = overwrite, never a duplicate."""
        points = [
            models.PointStruct(id=i, vector=v, payload=p) for i, v, p in zip(ids, vectors, payloads)
        ]
        self.client.upsert(self.collection, points=points, wait=True)

    def search(self, vector: list[float], top_k: int = 5, source: str | None = None) -> list[dict]:
        """Return the top_k closest points, best first. Optionally only from one source."""
        flt = None
        if source:
            flt = models.Filter(
                must=[models.FieldCondition(key="source", match=models.MatchValue(value=source))]
            )
        res = self.client.query_points(
            self.collection, query=vector, limit=top_k, query_filter=flt, with_payload=True
        )
        return [{"id": str(p.id), "score": p.score, **(p.payload or {})} for p in res.points]

    def count(self) -> int:
        return self.client.count(self.collection, exact=True).count

    def drop(self) -> None:
        """Delete the whole collection (used by the demo's --cleanup)."""
        self.client.delete_collection(self.collection)