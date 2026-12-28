"""Tests use small stand-ins for the neural models, so they run offline in seconds.
Qdrant is the real library in embedded mode."""

import math
import shutil
import zlib
from pathlib import Path

import pytest

from app.config import Settings
from app.services import Services
from app.sparse import tokenize

DOCS = Path(__file__).parent.parent / "docs"


class FakeEmbedder:
    name, size = "fake", 256

    def embed_query(self, text):
        vector = [0.0] * self.size
        padded = f"  {text.lower()}  "
        for i in range(len(padded) - 2):
            vector[zlib.crc32(padded[i : i + 3].encode()) % self.size] += 1
        length = math.sqrt(sum(v * v for v in vector)) or 1
        return [v / length for v in vector]

    def embed_documents(self, texts):
        return [self.embed_query(t) for t in texts]


class FakeReranker:
    def score(self, question, texts):
        wanted = set(tokenize(question))
        return [len(wanted & set(tokenize(t))) / max(len(wanted), 1) for t in texts]


class FakeLLM:
    """Replies with the prepared answers, in order, and records what it was sent."""

    def __init__(self):
        self.replies, self.calls = [], []

    def chat(self, messages, schema):
        self.calls.append(list(messages))
        return schema.model_validate(self.replies.pop(0))


@pytest.fixture
def services(tmp_path):
    shutil.copytree(DOCS, tmp_path / "docs")
    settings = Settings(
        _env_file=None, docs_dir=tmp_path / "docs", qdrant_url="", qdrant_path=tmp_path / "db"
    )
    s = Services(settings, embedder=FakeEmbedder(), reranker=FakeReranker(), llm=FakeLLM())
    s.sync()
    yield s
    s.close()
