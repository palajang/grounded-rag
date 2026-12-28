"""The two local neural models: an embedder and a reranker.

They download once (about 150 MB in total) and then run offline on CPU.
"""

from functools import cached_property
from pathlib import Path


class Embedder:
    """Turns text into a vector; texts with similar meaning get similar vectors."""

    def __init__(self, name: str, cache_dir: Path):
        self.name, self.cache_dir = name, cache_dir

    @cached_property
    def _model(self):
        from fastembed import TextEmbedding

        return TextEmbedding(self.name, cache_dir=str(self.cache_dir))

    @cached_property
    def size(self) -> int:
        return len(self.embed_query("size check"))

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [v.tolist() for v in self._model.embed(texts)]

    def embed_query(self, text: str) -> list[float]:
        return next(iter(self._model.query_embed(text))).tolist()


class Reranker:
    """Reads question and chunk together. Slower than search but more accurate."""

    def __init__(self, name: str, cache_dir: Path):
        self.name, self.cache_dir = name, cache_dir

    @cached_property
    def _model(self):
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        return TextCrossEncoder(self.name, cache_dir=str(self.cache_dir))

    def score(self, question: str, texts: list[str]) -> list[float]:
        return [float(s) for s in self._model.rerank(question, texts)]
