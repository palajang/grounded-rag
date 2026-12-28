"""The retrieval funnel: dense + BM25 -> fuse -> rerank -> top_k."""

from dataclasses import dataclass

from app.chunking import Chunk
from app.config import Settings
from app.models import Embedder, Reranker
from app.store import Store

MODES = ("dense", "bm25", "hybrid", "hybrid+rerank")


@dataclass
class Hit:
    chunk: Chunk
    score: float


class Retriever:
    def __init__(
        self, settings: Settings, store: Store, embedder: Embedder, reranker: Reranker
    ):
        self.settings, self.store = settings, store
        self.embedder, self.reranker = embedder, reranker

    def search(
        self, question: str, mode: str = "hybrid+rerank", top_k: int | None = None
    ) -> list[Hit]:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        s = self.settings
        top_k = top_k or s.top_k
        rerank = mode == "hybrid+rerank"
        found = self.store.search(
            mode="hybrid" if rerank else mode,
            question=question,
            vector=None if mode == "bm25" else self.embedder.embed_query(question),
            candidates=s.candidates,
            limit=max(s.fused, top_k) if rerank else top_k,
        )
        hits = [Hit(chunk, score) for chunk, score in found]
        if rerank and hits:
            scores = self.reranker.score(question, [h.chunk.search_text for h in hits])
            hits = [Hit(h.chunk, score) for h, score in zip(hits, scores, strict=True)]
            hits.sort(key=lambda h: h.score, reverse=True)
        return hits[:top_k]
