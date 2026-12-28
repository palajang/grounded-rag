"""Builds the pieces once and wires them together."""

import threading

from app.answer import Answerer
from app.config import Settings
from app.ingest import sync
from app.llm import OllamaLLM
from app.models import Embedder, Reranker
from app.retrieval import Retriever
from app.store import Store, connect


class Services:
    def __init__(self, settings: Settings, embedder=None, reranker=None, llm=None):
        self.settings = settings
        self.embedder = embedder or Embedder(settings.embedding_model, settings.model_cache)
        self.client = connect(settings)
        self.store = Store(
            self.client,
            settings.collection,
            self.embedder.size,
            server=bool(settings.qdrant_url),
        )
        self.retriever = Retriever(
            settings,
            self.store,
            self.embedder,
            reranker or Reranker(settings.rerank_model, settings.model_cache),
        )
        self.answerer = Answerer(self.retriever, llm or OllamaLLM(settings))
        self._sync_lock = threading.Lock()

    def sync(self) -> dict:
        with self._sync_lock:  # two uploads at once must not index over each other
            return sync(self.settings, self.store, self.embedder)

    def warm_up(self) -> None:
        """Load the reranker now, so the first question is not the slow one."""
        self.retriever.reranker.score("warm up", ["warm up"])

    def close(self) -> None:
        self.client.close()
