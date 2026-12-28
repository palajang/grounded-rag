"""Everything that talks to Qdrant."""

import threading
import time
import uuid
from contextlib import nullcontext

from qdrant_client import QdrantClient, models

from app import sparse
from app.chunking import Chunk
from app.config import Settings


def connect(settings: Settings) -> QdrantClient:
    if not settings.qdrant_url:
        settings.qdrant_path.mkdir(parents=True, exist_ok=True)
        return QdrantClient(
            path=str(settings.qdrant_path), force_disable_check_same_thread=True
        )
    client = QdrantClient(url=settings.qdrant_url, timeout=30)
    for attempt in range(30):  # in Docker, Qdrant may still be starting
        try:
            client.get_collections()
            return client
        except Exception:
            if attempt == 29:
                raise
            time.sleep(1)
    return client


def _is_doc(doc: str) -> models.FieldCondition:
    return models.FieldCondition(key="doc", match=models.MatchValue(value=doc))


class Store:
    def __init__(
        self, client: QdrantClient, collection: str, vector_size: int, server: bool = False
    ):
        self.client, self.name = client, collection
        # The Qdrant server handles parallel requests; embedded mode needs a lock.
        self._lock = nullcontext() if server else threading.RLock()
        if client.collection_exists(collection):
            dense = client.get_collection(collection).config.params.vectors["dense"]
            if dense.size == vector_size:
                return
            client.delete_collection(collection)  # the embedding model was changed
        client.create_collection(
            collection,
            vectors_config={
                "dense": models.VectorParams(
                    size=vector_size, distance=models.Distance.COSINE
                )
            },
            sparse_vectors_config={
                "bm25": models.SparseVectorParams(modifier=models.Modifier.IDF)
            },
        )
        if server:  # speeds up filtering by document; embedded mode has no indexes
            client.create_payload_index(
                collection, "doc", models.PayloadSchemaType.KEYWORD, wait=True
            )

    # --- writing -----------------------------------------------------------

    def replace_document(
        self, doc: str, version: str, chunks: list[Chunk], vectors: list[list[float]]
    ) -> None:
        """Write the new version first, then delete the old one. If we crash in
        between, the document is briefly duplicated instead of missing."""
        points = []
        for chunk, vector in zip(chunks, vectors, strict=True):
            ids, weights = sparse.encode_document(chunk.search_text)
            points.append(
                models.PointStruct(
                    id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"{doc}|{version}|{chunk.index}")),
                    vector={
                        "dense": vector,
                        "bm25": models.SparseVector(indices=ids, values=weights),
                    },
                    payload={
                        "doc": doc,
                        "version": version,
                        "index": chunk.index,
                        "text": chunk.text,
                        "heading": chunk.heading,
                        "page": chunk.page,
                    },
                )
            )
        for start in range(0, len(points), 100):
            with self._lock:
                self.client.upsert(self.name, points[start : start + 100], wait=True)
        self._delete(
            models.Filter(
                must=[_is_doc(doc)],
                must_not=[
                    models.FieldCondition(
                        key="version", match=models.MatchValue(value=version)
                    )
                ],
            )
        )

    def delete_document(self, doc: str) -> None:
        self._delete(models.Filter(must=[_is_doc(doc)]))

    def _delete(self, condition: models.Filter) -> None:
        with self._lock:
            self.client.delete(
                self.name, models.FilterSelector(filter=condition), wait=True
            )

    # --- reading -----------------------------------------------------------

    def documents(self) -> dict[str, dict]:
        """{doc: {"versions": {...}, "chunks": n}} for everything indexed."""
        found: dict[str, dict] = {}
        offset = None
        while True:
            with self._lock:
                points, offset = self.client.scroll(
                    self.name, limit=500, offset=offset, with_payload=["doc", "version"]
                )
            for point in points:
                entry = found.setdefault(
                    point.payload["doc"], {"versions": set(), "chunks": 0}
                )
                entry["versions"].add(point.payload["version"])
                entry["chunks"] += 1
            if offset is None:
                return found

    def search(
        self,
        mode: str,
        question: str,
        vector: list[float] | None,
        candidates: int,
        limit: int,
    ) -> list[tuple[Chunk, float]]:
        ids, weights = sparse.encode_query(question)
        keywords = models.SparseVector(indices=ids, values=weights)

        if mode == "dense":
            args = {"query": vector, "using": "dense"}
        elif mode == "bm25":
            args = {"query": keywords, "using": "bm25"}
        elif mode == "hybrid":
            # Both searches run, then Reciprocal Rank Fusion merges them by RANK.
            # Ranks are used because cosine and BM25 scores are not comparable.
            args = {
                "prefetch": [
                    models.Prefetch(query=vector, using="dense", limit=candidates),
                    models.Prefetch(query=keywords, using="bm25", limit=candidates),
                ],
                "query": models.FusionQuery(fusion=models.Fusion.RRF),
            }
        else:
            raise ValueError(f"Unknown mode: {mode}")

        with self._lock:
            result = self.client.query_points(
                self.name, limit=limit, with_payload=True, **args
            )
        return [
            (
                Chunk(
                    doc=p.payload["doc"],
                    index=p.payload["index"],
                    text=p.payload["text"],
                    heading=p.payload["heading"],
                    page=p.payload["page"],
                ),
                p.score,
            )
            for p in result.points
        ]
